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
DEFAULT_PHOTON_RETRIEVE = 2048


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
    retrieve_tokens: int = DEFAULT_PHOTON_RETRIEVE
    opt_in: bool = False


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
        self._embed_cache: collections.OrderedDict[
            bytes, tuple[np.ndarray, int, float]
        ] = collections.OrderedDict()
        self._embed_cache_limit = 16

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

    def embed_cache_get(
        self, key: bytes
    ) -> tuple[np.ndarray, int, float] | None:
        with self._cache_lock:
            hit = self._embed_cache.get(key)
            if hit is not None:
                self._embed_cache.move_to_end(key)
            return hit

    def embed_cache_put(
        self,
        key: bytes,
        chunk_embeds: np.ndarray,
        hidden_size: int,
        embedding_rms: float,
    ) -> None:
        with self._cache_lock:
            self._embed_cache[key] = (chunk_embeds, hidden_size, embedding_rms)
            self._embed_cache.move_to_end(key)
            while len(self._embed_cache) > self._embed_cache_limit:
                self._embed_cache.popitem(last=False)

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


def extract_query_tokens(
    tail: tuple[int, ...],
    generation_prompt_tokens: int,
    max_query_tokens: int = 64,
) -> tuple[int, ...]:
    """Return the most recent user-facing tokens from `tail` for chunk retrieval.

    Keeping the query tightly focused on the final question/instruction avoids
    polluting lexical IDF and embedding similarity with boilerplate log lines
    that happen to sit earlier inside `tail`.
    """
    end = len(tail) - max(0, generation_prompt_tokens)
    if end <= 0:
        end = len(tail)
    start = max(0, end - max(16, max_query_tokens))
    return tail[start:end]


def select_archive_chunks(
    archive: tuple[int, ...],
    query_tokens: tuple[int, ...],
    chunk_size: int,
    max_retrieve_tokens: int,
    *,
    archive_embeds: np.ndarray | None = None,
    query_embed: np.ndarray | None = None,
    neighbor_radius: int = 1,
) -> tuple[int, ...]:
    """Select the highest-relevance raw token chunks from `archive` in original order.

    Combines:
      1. Token-level BM25 + bigram IDF matching (exact identifiers, numbers, code)
      2. Centered + raw GPU chunk embedding cosine similarity (semantic & cross-lingual)
      3. Embedding salience (deviation from archive mean, highlighting rare records)

    Selected chunks are expanded by `neighbor_radius` on each side to avoid cutting
    sentences or code blocks across chunk boundaries, merged, and returned in their
    original chronological order.
    """
    n = len(archive)
    if n == 0 or max_retrieve_tokens <= 0:
        return ()
    if n <= max_retrieve_tokens:
        return archive

    chunk = max(1, chunk_size)
    num_chunks = (n + chunk - 1) // chunk
    max_chunks = max(1, max_retrieve_tokens // chunk)
    if num_chunks <= max_chunks:
        return archive

    # 1. Lexical BM25 + bigram IDF over query tokens (O(len(archive))).
    q_uni = set(query_tokens)
    q_bi = (
        {(query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)}
        if len(query_tokens) >= 2
        else set()
    )
    s_lex = np.zeros(num_chunks, dtype=np.float32)
    if q_uni:
        df_uni: dict[int, int] = {}
        df_bi: dict[tuple[int, int], int] = {}
        chunk_uni: list[dict[int, int]] = []
        chunk_bi: list[dict[tuple[int, int], int]] = []
        for c in range(num_chunks):
            span = archive[c * chunk : min(n, (c + 1) * chunk)]
            u_counts: dict[int, int] = {}
            for tok in span:
                if tok in q_uni:
                    u_counts[tok] = u_counts.get(tok, 0) + 1
            for tok in u_counts:
                df_uni[tok] = df_uni.get(tok, 0) + 1
            chunk_uni.append(u_counts)

            b_counts: dict[tuple[int, int], int] = {}
            if q_bi and len(span) >= 2:
                prev = span[0]
                for tok in span[1:]:
                    pair = (prev, tok)
                    if pair in q_bi:
                        b_counts[pair] = b_counts.get(pair, 0) + 1
                    prev = tok
                for pair in b_counts:
                    df_bi[pair] = df_bi.get(pair, 0) + 1
            chunk_bi.append(b_counts)

        # BM25-style IDF: common boilerplate tokens appearing in most chunks get ~0 weight.
        idf_uni = {
            tok: math.log((num_chunks - df + 0.5) / (df + 0.5) + 1.0)
            for tok, df in df_uni.items()
        }
        idf_bi = {
            pair: math.log((num_chunks - df + 0.5) / (df + 0.5) + 1.0)
            for pair, df in df_bi.items()
        }
        for c in range(num_chunks):
            score = 0.0
            for tok, tf in chunk_uni[c].items():
                score += idf_uni[tok] * (tf / (tf + 1.2))
            for pair, tf in chunk_bi[c].items():
                score += 2.0 * idf_bi[pair] * (tf / (tf + 1.2))
            s_lex[c] = score

    # 2. GPU embedding similarity (centered + raw cosine) + salience.
    has_emb = (
        archive_embeds is not None
        and query_embed is not None
        and archive_embeds.shape[0] == num_chunks
        and archive_embeds.ndim == 2
        and archive_embeds.shape[1] == query_embed.size
    )
    if has_emb:
        assert archive_embeds is not None and query_embed is not None
        q_vec = query_embed.reshape(-1).astype(np.float32, copy=False)
        mean_vec = archive_embeds.mean(axis=0, keepdims=True)
        centered_arch = archive_embeds - mean_vec
        centered_q = q_vec - mean_vec.reshape(-1)

        c_arch_norm = np.linalg.norm(centered_arch, axis=-1)
        c_q_norm = float(np.linalg.norm(centered_q))
        cos_centered = (centered_arch @ centered_q) / (
            np.maximum(c_arch_norm, 1.0e-6) * max(c_q_norm, 1.0e-6)
        )

        r_arch_norm = np.linalg.norm(archive_embeds, axis=-1)
        r_q_norm = float(np.linalg.norm(q_vec))
        cos_raw = (archive_embeds @ q_vec) / (
            np.maximum(r_arch_norm, 1.0e-6) * max(r_q_norm, 1.0e-6)
        )

        emb_raw = 0.5 * cos_centered + 0.5 * cos_raw
        e_min = float(emb_raw.min())
        e_span = float(emb_raw.max()) - e_min
        s_emb = (emb_raw - e_min) / e_span if e_span > 1.0e-6 else np.zeros(num_chunks, dtype=np.float32)

        sal_min = float(c_arch_norm.min())
        sal_span = float(c_arch_norm.max()) - sal_min
        s_sal = (
            (c_arch_norm - sal_min) / sal_span
            if sal_span > 1.0e-6
            else np.zeros(num_chunks, dtype=np.float32)
        )
    else:
        s_emb = np.zeros(num_chunks, dtype=np.float32)
        s_sal = np.zeros(num_chunks, dtype=np.float32)

    max_lex = float(s_lex.max())
    if max_lex > 0.0:
        s_lex_norm = s_lex / max_lex
        if has_emb:
            combined = 0.65 * s_lex_norm + 0.25 * s_emb + 0.10 * s_sal
        else:
            combined = s_lex_norm
    elif has_emb:
        combined = 0.70 * s_emb + 0.30 * s_sal
    else:
        # Degenerate fallback: keep the most recent archive chunks.
        start_chunk = max(0, num_chunks - max_chunks)
        return archive[start_chunk * chunk :]

    # 3. Greedy top-K selection with neighbor window expansion.
    # Reserve up to 25% of chunk slots for top-salience (high-surprise / outlier)
    # archive chunks when embeddings are available so rare critical records
    # (errors, secrets, definitions) survive even cross-lingual or abstract queries.
    salience_quota = (max_chunks // 4) if (has_emb and max_chunks >= 4) else 0
    query_quota = max_chunks - salience_quota

    chosen: set[int] = set()

    def _fill_from(order: np.ndarray, limit: int) -> None:
        for idx_np in order:
            if len(chosen) >= limit:
                break
            idx = int(idx_np)
            if idx not in chosen:
                chosen.add(idx)
            for delta in range(1, neighbor_radius + 1):
                if len(chosen) >= limit:
                    break
                if idx - delta >= 0 and (idx - delta) not in chosen:
                    chosen.add(idx - delta)
                if len(chosen) >= limit:
                    break
                if idx + delta < num_chunks and (idx + delta) not in chosen:
                    chosen.add(idx + delta)

    _fill_from(np.argsort(-combined, kind="stable"), query_quota)
    if salience_quota > 0 and len(chosen) < max_chunks:
        _fill_from(np.argsort(-s_sal, kind="stable"), max_chunks)
    if len(chosen) < max_chunks:
        _fill_from(np.argsort(-combined, kind="stable"), max_chunks)

    # 4. Assemble selected chunks in original chronological order.
    out: list[int] = []
    for c in sorted(chosen):
        out.extend(archive[c * chunk : min(n, (c + 1) * chunk)])
    return tuple(out)
