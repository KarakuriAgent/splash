"""PHOTON-inspired hierarchical context compression for Splash.

Compresses long archived prompt history into compact continuous latent streams
using Splash's frozen target weights via three native primitives:
  1. GPU token-embedding lookup + chunk summarization (PhotonChunkEmbedRequest)
  2. Coarse latent pass returning the final normalized hidden state (EXTRACT_HIDDEN)
  3. Top-down soft-prefix conditioning injected into a bounded Local decode pass
     that runs with full DFlash2 speculative decoding and multi-lane concurrency.

Supports both:
  - Training-free mode (no sidecar required): recency-weighted chunk pooling +
    RMS-matched multi-prefix conditioning.
  - Learned sidecar mode (--photon-sidecar): loads a GGUF hierarchy sidecar
    (or .photon v1 container holding hierarchy.gguf) with low-rank bottom-up
    and top-down projection weights.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_PHOTON_CHUNK = 64
DEFAULT_PHOTON_PREFIX = 8
DEFAULT_PHOTON_TAIL = 1024
DEFAULT_PHOTON_HEAD_LIMIT = 2048
DEFAULT_PHOTON_MIN_TOKENS = 4096
DEFAULT_PHOTON_LOCAL_CONTEXT = 32768


@dataclass(frozen=True, slots=True)
class PhotonConfig:
    enabled: bool = False
    sidecar_path: str | None = None
    chunk_size: int = DEFAULT_PHOTON_CHUNK
    prefix_tokens: int = DEFAULT_PHOTON_PREFIX
    tail_tokens: int = DEFAULT_PHOTON_TAIL
    head_tokens_limit: int = DEFAULT_PHOTON_HEAD_LIMIT
    min_prompt_tokens: int = DEFAULT_PHOTON_MIN_TOKENS
    local_context: int = DEFAULT_PHOTON_LOCAL_CONTEXT


@dataclass(frozen=True, slots=True)
class PromptPartition:
    head: tuple[int, ...]
    archive: tuple[int, ...]
    tail: tuple[int, ...]
    generation_prompt_tokens: int


def bf16_bytes_to_f32(data: bytes) -> np.ndarray:
    """Convert little-endian uint16 bf16 bytes to float32 numpy array."""
    u16 = np.frombuffer(data, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def f32_to_bf16_bytes(values: np.ndarray) -> bytes:
    """Round float32 numpy array to little-endian bf16 bytes (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def _rms_norm(x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    rms = np.sqrt(np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True))
    return x * (np.float32(scale) / np.maximum(rms, np.float32(1.0e-6)))


# -- Minimal pure-Python GGUF / .photon sidecar reader -------------------------

_GGUF_MAGIC = b"GGUF"
_PHOTON_MAGIC = b"PHOTON1\n"
_GGUF_TYPE_F32 = 0

_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _read_gguf_string(stream) -> str:
    (length,) = struct.unpack("<Q", stream.read(8))
    return stream.read(length).decode("utf-8", errors="replace")


def _read_gguf_value(stream, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _read_gguf_string(stream)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", stream.read(12))
        if elem_type in _GGUF_SCALAR_SIZES:
            stream.seek(count * _GGUF_SCALAR_SIZES[elem_type], 1)
            return None
        for _ in range(count):
            _read_gguf_value(stream, elem_type)
        return None
    if vtype == 4:
        return struct.unpack("<I", stream.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", stream.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", stream.read(4))[0]
    if vtype == 10:
        return struct.unpack("<Q", stream.read(8))[0]
    if vtype in _GGUF_SCALAR_SIZES:
        stream.seek(_GGUF_SCALAR_SIZES[vtype], 1)
        return None
    raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def _load_gguf_f32_tensors(
    path: Path, base_offset: int = 0
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata: dict[str, Any] = {}
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        f.seek(base_offset)
        magic = f.read(4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file at offset {base_offset}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version < 2:
            raise ValueError(f"unsupported GGUF version {version}")
        for _ in range(kv_count):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_gguf_value(f, vtype)
            if val is not None:
                metadata[key] = val
        alignment = int(metadata.get("general.alignment", 32))
        infos = []
        for _ in range(tensor_count):
            name = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ggml_type, offset))
        pos = f.tell() - base_offset
        data_offset = base_offset + ((pos + alignment - 1) // alignment) * alignment
        for name, dims, ggml_type, offset in infos:
            if ggml_type != _GGUF_TYPE_F32:
                continue
            count = 1
            for d in dims:
                count *= d
            f.seek(data_offset + offset)
            raw = f.read(count * 4)
            arr = np.frombuffer(raw, dtype="<f4").copy()
            # GGUF stores dimensions in reverse (ne[0] = cols, ne[1] = rows).
            shape = tuple(reversed(dims)) if len(dims) > 1 else (dims[0],)
            tensors[name] = arr.reshape(shape)
    return metadata, tensors


def _resolve_sidecar_offset(path: Path) -> int:
    with path.open("rb") as f:
        head = f.read(8)
        if head != _PHOTON_MAGIC:
            return 0
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        data_start = ((16 + meta_len + 4095) // 4096) * 4096
        for entry in meta.get("entries", ()):
            if entry.get("name") == "hierarchy.gguf":
                return data_start + int(entry["offset"])
        raise ValueError(f"{path} does not contain a hierarchy.gguf entry")


class PhotonHierarchy:
    """Learned or training-free PHOTON bottom-up / top-down hierarchy."""

    def __init__(self, config: PhotonConfig):
        self.config = config
        self.learned = False
        self.sidecar_id = "training-free"
        self.chunk_size = config.chunk_size
        self.prefix_tokens = config.prefix_tokens
        self.chunk_weights: tuple[float, ...] = ()
        self.salience: tuple[float, ...] = ()
        self._chunk_down: np.ndarray | None = None
        self._chunk_up: np.ndarray | None = None
        self._converter_down: np.ndarray | None = None
        self._converter_up: np.ndarray | None = None
        self._converter_gate: np.ndarray | None = None
        self._converter_bias: np.ndarray | None = None
        self._embedding_rms: float | None = None

        if config.sidecar_path:
            self._load_sidecar(Path(config.sidecar_path).expanduser())

        self._cache_lock = threading.Lock()
        self._coarse_cache: collections.OrderedDict[
            bytes, tuple[bytes, int, float]
        ] = collections.OrderedDict()
        self._cache_limit = 128

    def _load_sidecar(self, path: Path) -> None:
        offset = _resolve_sidecar_offset(path)
        meta, tensors = _load_gguf_f32_tensors(path, offset)
        required = (
            "photon.chunk_weights",
            "photon.chunk_down",
            "photon.chunk_up",
            "photon.converter_down",
            "photon.converter_up",
            "photon.converter_gate",
            "photon.converter_bias",
            "photon.embedding_rms",
        )
        missing = [k for k in required if k not in tensors]
        if missing:
            raise ValueError(f"PHOTON sidecar {path} missing tensors: {missing}")
        self.chunk_size = int(meta.get("photon.chunk_size", len(tensors["photon.chunk_weights"])))
        self.prefix_tokens = int(
            meta.get("photon.prefix_tokens", tensors["photon.converter_gate"].shape[0])
        )
        self.chunk_weights = tuple(float(v) for v in tensors["photon.chunk_weights"].ravel())
        if "photon.salience" in tensors:
            self.salience = tuple(float(v) for v in tensors["photon.salience"].ravel())
        self._chunk_down = tensors["photon.chunk_down"]
        self._chunk_up = tensors["photon.chunk_up"]
        self._converter_down = tensors["photon.converter_down"]
        self._converter_up = tensors["photon.converter_up"]
        self._converter_gate = tensors["photon.converter_gate"]
        self._converter_bias = tensors["photon.converter_bias"]
        self._embedding_rms = float(tensors["photon.embedding_rms"].ravel()[0])
        self.learned = True
        self.sidecar_id = hashlib.sha256(
            f"{path.resolve()}:{path.stat().st_size}:{self.chunk_size}:{self.prefix_tokens}".encode()
        ).hexdigest()[:16]

    @property
    def embed_mode(self) -> int:
        return 1 if self.learned else 0

    def cache_key(self, archive: tuple[int, ...]) -> bytes:
        h = hashlib.sha256()
        h.update(f"{self.sidecar_id}:{self.chunk_size}:{len(archive)}:".encode())
        h.update(np.asarray(archive, dtype="<u4").tobytes())
        return h.digest()

    def cache_get(self, key: bytes) -> tuple[bytes, int, float] | None:
        with self._cache_lock:
            hit = self._coarse_cache.get(key)
            if hit is not None:
                self._coarse_cache.move_to_end(key)
            return hit

    def cache_put(
        self, key: bytes, parent_bf16: bytes, hidden_size: int, embedding_rms: float
    ) -> None:
        with self._cache_lock:
            self._coarse_cache[key] = (parent_bf16, hidden_size, embedding_rms)
            self._coarse_cache.move_to_end(key)
            while len(self._coarse_cache) > self._cache_limit:
                self._coarse_cache.popitem(last=False)

    def summarize(
        self,
        data: bytes,
        hidden_size: int,
        num_chunks: int,
        embedding_rms: float,
    ) -> bytes:
        """Produce bf16[num_chunks, hidden_size] coarse latent inputs."""
        if not self.learned:
            return data
        arr = bf16_bytes_to_f32(data)
        mean_elems = num_chunks * hidden_size
        mean = arr[:mean_elems].reshape(num_chunks, hidden_size)
        pooled = arr[mean_elems:].reshape(num_chunks, 4 * hidden_size)
        assert self._chunk_down is not None and self._chunk_up is not None
        delta = (pooled @ self._chunk_down.T) @ self._chunk_up.T
        scale = self._embedding_rms if self._embedding_rms is not None else embedding_rms
        summary = _rms_norm(mean + delta, scale)
        return f32_to_bf16_bytes(summary)

    def condition(
        self,
        parent_bf16: bytes,
        hidden_size: int,
        embedding_rms: float,
    ) -> bytes:
        """Expand coarse hidden state [hidden_size] into [prefix_tokens, hidden_size] bf16."""
        parent = bf16_bytes_to_f32(parent_bf16).reshape(hidden_size)
        unit = _rms_norm(parent, 1.0)
        if self.learned:
            assert (
                self._converter_down is not None
                and self._converter_up is not None
                and self._converter_gate is not None
                and self._converter_bias is not None
            )
            scale = self._embedding_rms if self._embedding_rms is not None else embedding_rms
            expanded = ((unit @ self._converter_down.T) @ self._converter_up.T).reshape(
                self.prefix_tokens, hidden_size
            )
            rows = scale * (
                unit[None, :] * self._converter_gate + expanded + self._converter_bias
            )
            return f32_to_bf16_bytes(rows)

        # Training-free top-down conditioning: build prefix_tokens soft tokens
        # anchored on the RMS-normalized coarse summary with gentle deterministic
        # orthogonal-phase diversity so attention heads can attend distinctly
        # across the prefix slots while staying strictly on the embedding manifold.
        p = self.prefix_tokens
        if p == 1:
            return f32_to_bf16_bytes((unit * np.float32(embedding_rms))[None, :])
        rows = np.empty((p, hidden_size), dtype=np.float32)
        half = hidden_size // 2
        even = unit[0 : 2 * half : 2]
        odd = unit[1 : 2 * half : 2]
        for i in range(p):
            # Small phase angle in [-0.18, +0.18] rad keeps >98% cosine alignment
            # with the coarse parent while differentiating prefix positions.
            theta = 0.18 * (2.0 * i / (p - 1) - 1.0)
            c = np.float32(math.cos(theta))
            s = np.float32(math.sin(theta))
            row = unit.copy()
            row[0 : 2 * half : 2] = even * c - odd * s
            row[1 : 2 * half : 2] = even * s + odd * c
            rows[i] = _rms_norm(row, embedding_rms)
        return f32_to_bf16_bytes(rows)


def partition_prompt(
    prompt_tokens: tuple[int, ...],
    head_tokens: int,
    generation_prompt_tokens: int,
    config: PhotonConfig,
    native_max_context: int,
    max_output_tokens: int,
    *,
    chunk_size: int | None = None,
    prefix_tokens: int | None = None,
) -> PromptPartition | None:
    """Split a long prompt into (protected head, compressed archive, protected tail).

    Returns None when compression should not be applied (prompt is already short
    enough to run natively without compression, or archive is too small).
    """
    n = len(prompt_tokens)
    chunk = chunk_size or config.chunk_size
    prefix = prefix_tokens or config.prefix_tokens
    # Compress if prompt exceeds min_prompt_tokens OR would overflow native KV window.
    must_compress = n + max_output_tokens > native_max_context
    if not must_compress and n <= config.min_prompt_tokens:
        return None

    # Local budget available for head + prefix + tail.
    local_budget = max(prefix + 64, native_max_context - max_output_tokens)
    head_keep = min(max(0, head_tokens), config.head_tokens_limit, local_budget // 3)
    min_tail = max(1, generation_prompt_tokens + 1)
    tail_target = max(config.tail_tokens, min_tail)
    tail_keep = min(tail_target, max(min_tail, local_budget - head_keep - prefix))
    if head_keep + tail_keep >= n:
        return None

    raw_archive_len = n - head_keep - tail_keep
    min_archive = 1 if must_compress else chunk * 2
    if raw_archive_len < min_archive:
        return None

    # Snap archive length down to a forward stride boundary (preferring a
    # multi-chunk stride up to min(tail_keep, 512), falling back to chunk size)
    # so appending follow-up questions or multi-turn replies keeps the archive
    # identical across turns. That gives both 0 ms PHOTON coarse cache hits and
    # native KV prefix cache hits on (head + soft_prefix + unchanged tail).
    snap_candidates: list[int] = []
    stride = chunk * max(1, min(tail_keep, 512) // chunk)
    if stride > chunk:
        snap_candidates.append(stride)
    if chunk > 1:
        snap_candidates.append(chunk)

    archive_len = raw_archive_len
    for snap in snap_candidates:
        snapped = (raw_archive_len // snap) * snap
        if snapped < min_archive:
            continue
        new_tail_keep = n - head_keep - snapped
        if head_keep + prefix + new_tail_keep <= local_budget:
            archive_len = snapped
            tail_keep = new_tail_keep
            break

    # Ensure coarse pass itself fits within native_max_context.
    num_chunks = (archive_len + chunk - 1) // chunk
    if num_chunks > native_max_context:
        return None

    head = prompt_tokens[:head_keep]
    archive = prompt_tokens[head_keep : head_keep + archive_len]
    tail = prompt_tokens[head_keep + archive_len :]
    gen_prompt = min(generation_prompt_tokens, len(tail) - 1) if len(tail) > 1 else 0
    return PromptPartition(
        head=head,
        archive=archive,
        tail=tail,
        generation_prompt_tokens=gen_prompt,
    )


def mix_cache_salt(base_salt: int, soft_embeds: bytes) -> int:
    """Fold a 128-bit digest of soft_embeds into cache_salt to isolate KV cache."""
    digest = hashlib.sha256(soft_embeds).digest()
    lo, hi = struct.unpack("<QQ", digest[:16])
    return base_salt ^ (lo | (hi << 64))
