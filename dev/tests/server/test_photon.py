"""Unit tests for Splash PHOTON hierarchical context compression."""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from server import backend as backend_mod
from server import photon, protocol as wire, runtime as runtime_mod, serve_options


def _write_test_sidecar_gguf(path: Path, width: int, chunk: int, prefix: int, rank: int) -> None:
    """Write a minimal valid PHOTON-Rebuilt compatible sidecar GGUF."""
    rng = np.random.default_rng(42)
    tensors = {
        "photon.chunk_weights": np.linspace(-0.5, 0.5, chunk, dtype=np.float32),
        "photon.salience": rng.normal(0.0, 0.05, size=(width,)).astype(np.float32),
        "photon.chunk_down": rng.normal(0.0, 0.02, size=(rank, 4 * width)).astype(np.float32),
        "photon.chunk_up": rng.normal(0.0, 0.02, size=(width, rank)).astype(np.float32),
        "photon.converter_down": rng.normal(0.0, 0.02, size=(rank, width)).astype(np.float32),
        "photon.converter_up": rng.normal(0.0, 0.02, size=(prefix * width, rank)).astype(np.float32),
        "photon.converter_gate": np.ones((prefix, width), dtype=np.float32),
        "photon.converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "photon.embedding_rms": np.array([0.04], dtype=np.float32),
    }
    kv = {
        "general.architecture": ("str", "photon_hiergen"),
        "photon.chunk_size": ("u32", chunk),
        "photon.prefix_tokens": ("u32", prefix),
        "photon.rank": ("u32", rank),
    }

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, (kind, val) in kv.items():
        buf += pack_str(key)
        if kind == "str":
            buf += struct.pack("<I", 8) + pack_str(val)
        else:
            buf += struct.pack("<II", 4, val)

    # Tensor infos
    data = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        # Align each tensor to 32 bytes inside data section.
        pad = (-len(data)) % 32
        data += b"\x00" * pad
        offset = len(data)
        data += raw
        dims = tuple(reversed(arr.shape))
        buf += pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", 0, offset)  # GGML_TYPE_F32 = 0

    pad = (-len(buf)) % 32
    buf += b"\x00" * pad
    buf += data
    path.write_bytes(bytes(buf))


class PhotonTests(unittest.TestCase):
    def test_bf16_roundtrip(self):
        vals = np.array([-1.5, -0.03125, 0.0, 0.04, 1.0, 3.25], dtype=np.float32)
        raw = photon.f32_to_bf16_bytes(vals)
        self.assertEqual(len(raw), vals.size * 2)
        back = photon.bf16_bytes_to_f32(raw)
        np.testing.assert_allclose(back, vals, rtol=1e-2, atol=1e-3)

    def test_partition_prompt_protects_head_and_tail(self):
        cfg = photon.PhotonConfig(
            enabled=True,
            chunk_size=64,
            prefix_tokens=8,
            tail_tokens=512,
            head_tokens_limit=256,
            min_prompt_tokens=1024,
            local_context=4096,
        )
        # Short prompt is not compressed.
        short = tuple(range(500))
        self.assertIsNone(photon.partition_prompt(short, 100, 4, cfg, 4096, 256))

        # Long prompt splits into head, snapped archive, and tail (>= tail_tokens).
        long_prompt = tuple(range(6000))
        part = photon.partition_prompt(long_prompt, 300, 5, cfg, 4096, 512)
        self.assertIsNotNone(part)
        assert part is not None
        self.assertEqual(len(part.head), 256)
        self.assertGreaterEqual(len(part.tail), 512)
        self.assertEqual(len(part.archive) % 512, 0)
        self.assertEqual(part.head + part.archive + part.tail, long_prompt)
        self.assertEqual(part.generation_prompt_tokens, 5)

        # Follow-up prompt with a slightly different/longer question keeps the
        # exact same archive prefix so both coarse cache and local KV cache hit.
        followup = long_prompt[:-20] + tuple(range(100000, 100035))
        part2 = photon.partition_prompt(followup, 300, 5, cfg, 4096, 512)
        self.assertIsNotNone(part2)
        assert part2 is not None
        self.assertEqual(part2.head, part.head)
        self.assertEqual(part2.archive, part.archive)
        self.assertEqual(part2.tail[: len(part.tail) - 20], part.tail[:-20])

    def test_training_free_condition_matches_rms(self):
        cfg = photon.PhotonConfig(enabled=True, chunk_size=64, prefix_tokens=8)
        h = photon.PhotonHierarchy(cfg)
        self.assertFalse(h.learned)
        width = 128
        rng = np.random.default_rng(7)
        parent = rng.normal(0.0, 1.0, size=(width,)).astype(np.float32)
        prefix_bytes = h.condition(photon.f32_to_bf16_bytes(parent), width, 0.05)
        rows = photon.bf16_bytes_to_f32(prefix_bytes).reshape(8, width)
        rms = np.sqrt(np.mean(rows**2, axis=-1))
        np.testing.assert_allclose(rms, 0.05, rtol=2e-2)
        # Prefix rows should be distinct yet highly aligned.
        self.assertFalse(np.allclose(rows[0], rows[-1]))

    def test_learned_sidecar_gguf_summarize_and_condition(self):
        width, chunk, prefix, rank = 64, 16, 4, 8
        with tempfile.TemporaryDirectory() as td:
            sidecar_path = Path(td) / "hierarchy.gguf"
            _write_test_sidecar_gguf(sidecar_path, width, chunk, prefix, rank)
            cfg = photon.PhotonConfig(enabled=True, sidecar_path=str(sidecar_path))
            h = photon.PhotonHierarchy(cfg)
            self.assertTrue(h.learned)
            self.assertEqual(h.chunk_size, chunk)
            self.assertEqual(h.prefix_tokens, prefix)
            self.assertEqual(h.embed_mode, 1)

            num_chunks = 3
            rng = np.random.default_rng(1)
            mean = rng.normal(0.0, 0.04, size=(num_chunks, width)).astype(np.float32)
            pooled = rng.normal(0.0, 0.04, size=(num_chunks, 4 * width)).astype(np.float32)
            payload = photon.f32_to_bf16_bytes(np.concatenate([mean.ravel(), pooled.ravel()]))
            summary_bytes = h.summarize(payload, width, num_chunks, 0.04)
            summary = photon.bf16_bytes_to_f32(summary_bytes).reshape(num_chunks, width)
            np.testing.assert_allclose(
                np.sqrt(np.mean(summary**2, axis=-1)), 0.04, rtol=2e-2
            )

            cond_bytes = h.condition(photon.f32_to_bf16_bytes(summary[-1]), width, 0.04)
            cond = photon.bf16_bytes_to_f32(cond_bytes).reshape(prefix, width)
            self.assertTrue(np.all(np.isfinite(cond)))

    def test_protocol_photon_frames_serialize_and_decode(self):
        # Photon chunk embed request frame.
        req = wire.PhotonChunkEmbedRequestFrame(
            correlation_id=7,
            chunk_size=64,
            mode=0,
            tokens=(1, 2, 3, 4),
        )
        raw = wire.serialize_message(req)
        self.assertEqual(raw[:4], b"SPLH")
        frame_type = struct.unpack_from("<H", raw, 6)[0]
        self.assertEqual(frame_type, int(wire.FrameType.PHOTON_CHUNK_EMBED_REQUEST))

        # Photon request with soft embeds + EXTRACT_HIDDEN.
        soft = photon.f32_to_bf16_bytes(np.ones((2, 16), dtype=np.float32))
        preq = wire.RequestFrame(
            request_id=9,
            priority=wire.RequestPriority.NORMAL,
            absolute_deadline_unix_micros=1000,
            remaining_deadline_micros=1000,
            logical_max_output_tokens=0,
            prompt_tokens=(10, 10),
            sampling=wire.SamplingParameters(),
            seed=0,
            constraint=wire.ConstraintMode.NONE,
            image_spans=(),
            image_pixels=b"",
            score_tokens=(),
            generation_prompt_tokens=0,
            flags=wire.RequestFlag.EXTRACT_HIDDEN,
            cache_salt=12345,
            soft_embed_offset=0,
            soft_embed_tokens=2,
            soft_embeds=soft,
        )
        praw = wire.serialize_message(preq)
        pframe_type = struct.unpack_from("<H", praw, 6)[0]
        self.assertEqual(pframe_type, int(wire.FrameType.PHOTON_REQUEST))

        # Decode HiddenStateEvent & PhotonChunkEmbedResponseEvent via FrameParser.
        parser = wire.FrameParser()
        hdata = photon.f32_to_bf16_bytes(np.arange(16, dtype=np.float32))
        hpayload = struct.pack("<QI", 9, 16) + hdata
        hwire = struct.pack("<4sHHQ", b"SPLH", wire.PROTOCOL_VERSION, int(wire.FrameType.HIDDEN_STATE), len(hpayload)) + hpayload
        step = parser.consume(hwire)
        self.assertIsNotNone(step.frame)
        event = wire.decode_frame(step.frame)
        self.assertIsInstance(event, wire.HiddenStateEvent)
        self.assertEqual(event.request_id, 9)
        self.assertEqual(event.hidden_size, 16)
        self.assertEqual(event.data, hdata)

    def test_serve_options_photon_bounds_native_context(self):
        parser = argparse.ArgumentParser()
        serve_options.add_serve_arguments(parser)
        # Default (PHOTON off) keeps auto context.
        args_off = parser.parse_args([])
        serve_options.check_serve_arguments(parser, args_off)
        self.assertEqual(serve_options.engine_argv(args_off)[0], "auto")

        # PHOTON on bounds native KV context to photon_local_context (32K default).
        args_on = parser.parse_args(["--photon"])
        serve_options.check_serve_arguments(parser, args_on)
        self.assertEqual(serve_options.engine_argv(args_on)[0], "32768")

    def test_parallel_two_pass_end_to_end_over_wire(self):
        """End-to-end test of 4 concurrent long requests over MultiplexedRuntime + NativeBackend."""
        # Pipe-backed fake native engine speaking the exact binary protocol.
        c2e_r, c2e_w = os.pipe()
        e2c_r, e2c_w = os.pipe()

        class FakeProcess:
            pid = 12345

            def __init__(self):
                self.stdin = os.fdopen(c2e_w, "wb", buffering=0)
                self.stdout = os.fdopen(e2c_r, "rb", buffering=0)
                self.stderr = os.fdopen(os.open(os.devnull, os.O_RDONLY), "rb", buffering=0)
                self._rc = None

            def poll(self):
                return self._rc

            def terminate(self):
                self._rc = 0
                for stream in (self.stdin, self.stdout, self.stderr):
                    try:
                        stream.close()
                    except OSError:
                        pass

            def kill(self):
                self.terminate()

            def wait(self, timeout=None):
                self._rc = 0
                return 0

        embed_calls = []
        coarse_calls = []
        local_calls = []

        def fake_engine_loop():
            r = os.fdopen(c2e_r, "rb", buffering=0)
            w = os.fdopen(e2c_w, "wb", buffering=0)

            def send_raw(ftype: wire.FrameType, payload: bytes):
                w.write(
                    struct.pack("<4sHHQ", b"SPLH", wire.PROTOCOL_VERSION, int(ftype), len(payload))
                    + payload
                )

            # Send ReadyEvent (max_concurrent=4, max_context=4096, vision=0, vocab=1000, mask_rows=33, stops=[2])
            ready_payload = struct.pack("<IIBIIII", 4, 4096, 0, 1000, 33, 1, 2)
            send_raw(wire.FrameType.READY, ready_payload)

            hidden = 32
            try:
                while True:
                    hdr = r.read(16)
                    if not hdr or len(hdr) < 16:
                        break
                    _magic, _ver, raw_type, plen = struct.unpack("<4sHHQ", hdr)
                    payload = b""
                    while len(payload) < plen:
                        chunk = r.read(plen - len(payload))
                        if not chunk:
                            break
                        payload += chunk
                    ftype = wire.FrameType(raw_type)
                    if ftype is wire.FrameType.PHOTON_CHUNK_EMBED_REQUEST:
                        cid, chunk_size, mode, tok_count, _wc, _sc = struct.unpack_from(
                            "<QIBIII", payload
                        )
                        embed_calls.append((cid, chunk_size, tok_count))
                        num_chunks = (tok_count + chunk_size - 1) // chunk_size
                        data = photon.f32_to_bf16_bytes(
                            np.full((num_chunks, hidden), 0.05, dtype=np.float32)
                        )
                        resp = struct.pack(
                            "<QIIfBI", cid, hidden, num_chunks, 0.05, mode, num_chunks * hidden
                        ) + data
                        send_raw(wire.FrameType.PHOTON_CHUNK_EMBED_RESPONSE, resp)
                    elif ftype is wire.FrameType.PHOTON_REQUEST:
                        unpacked = wire._REQUEST.unpack_from(payload, 0)
                        req_id = unpacked[0]
                        max_out = unpacked[5]
                        prompt_len = unpacked[6]
                        flags = unpacked[18]
                        # StartEvent
                        send_raw(
                            wire.FrameType.START,
                            struct.pack("<QIIIBBBI", req_id, 0, 0, 0, 0, 0, 0, 0),
                        )
                        if flags & int(wire.RequestFlag.EXTRACT_HIDDEN):
                            coarse_calls.append((req_id, prompt_len))
                            hdata = photon.f32_to_bf16_bytes(
                                np.linspace(-0.05, 0.05, hidden, dtype=np.float32)
                            )
                            send_raw(
                                wire.FrameType.HIDDEN_STATE,
                                struct.pack("<QI", req_id, hidden) + hdata,
                            )
                            send_raw(
                                wire.FrameType.DONE,
                                struct.pack(
                                    "<QBBIIQQQIIIII",
                                    req_id,
                                    int(wire.FinishReason.STOP),
                                    0,
                                    prompt_len,
                                    0,
                                    1000,
                                    0,
                                    1000,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ),
                            )
                        else:
                            local_calls.append((req_id, prompt_len, max_out))
                            send_raw(
                                wire.FrameType.TOKENS,
                                struct.pack("<QIII", req_id, 0, 1, 42),
                            )
                            send_raw(
                                wire.FrameType.DONE,
                                struct.pack(
                                    "<QBBIIQQQIIIII",
                                    req_id,
                                    int(wire.FinishReason.STOP),
                                    0,
                                    prompt_len,
                                    1,
                                    2000,
                                    1000,
                                    3000,
                                    0,
                                    4,
                                    1,
                                    1,
                                    0,
                                ),
                            )
            except OSError:
                pass
            finally:
                for stream in (r, w):
                    try:
                        stream.close()
                    except OSError:
                        pass

        engine_thread = threading.Thread(target=fake_engine_loop, daemon=True)
        engine_thread.start()

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        vocab = {f"w{i}": i for i in range(100)}
        vocab["<eos>"] = 2
        tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="w0"))

        class FakeTokenizer:
            eos_token_id = 2
            backend_tokenizer = tok_backend

            def decode(self, ids, **_kwargs):
                return "".join(f"w{i}" for i in ids)

        rt = runtime_mod.MultiplexedRuntime(process_factory=FakeProcess, eager_start=True)
        self.assertTrue(rt.wait_ready(timeout=5.0))
        cfg = photon.PhotonConfig(
            enabled=True,
            chunk_size=64,
            prefix_tokens=8,
            tail_tokens=256,
            head_tokens_limit=128,
            min_prompt_tokens=1024,
            local_context=4096,
            retrieve_tokens=0,
        )
        be = backend_mod.NativeBackend(
            rt, FakeTokenizer(), request_logger=lambda *_a, **_k: None, photon_config=cfg
        )
        try:
            self.assertGreater(be.logical_max_context(), 4096)
            # Submit 4 long prompts (6000 tokens each > native 4096 context!) in parallel.
            jobs = []
            for idx in range(4):
                # Prompts 0 and 1 share archive; 2 and 3 have distinct archives.
                base = 10 if idx < 2 else 20 + idx
                prompt = [base + (i % 50) for i in range(6000)]
                job = backend_mod.Job(
                    request_id=idx + 1,
                    prompt_tokens=prompt,
                    max_new_tokens=64,
                    seed=0,
                    sampling=wire.SamplingParameters(),
                    deadline=float("inf"),
                    head_tokens=100,
                    generation_prompt_tokens=4,
                )
                be.submit(job)
                jobs.append(job)

            for job in jobs:
                events = []
                while True:
                    ev = job.events.get(timeout=5.0)
                    events.append(ev)
                    if ev[0] in ("done", "error"):
                        break
                self.assertEqual(events[-1][0], "done", f"unexpected events: {events}")
                result = events[-1][1]
                self.assertEqual(result.prompt_tokens, 6000)
                self.assertEqual(result.completion_tokens, 1)

            self.assertEqual(len(local_calls), 4)
            # Archive snaps to 256-token stride: head(100) + prefix(8) + tail(268) = 376 tokens.
            for _rid, plen, _mout in local_calls:
                self.assertEqual(plen, 376)
            coarse_before = len(coarse_calls)
            self.assertGreaterEqual(coarse_before, 3)
            self.assertLessEqual(coarse_before, 4)

            # Follow-up on worker 0's prompt with a slightly longer question reuses
            # the cached coarse summary (0 extra coarse calls).
            prompt0_followup = list(jobs[0].prompt_tokens[:-12]) + list(range(9000, 9025))
            followup_job = backend_mod.Job(
                request_id=99,
                prompt_tokens=prompt0_followup,
                max_new_tokens=64,
                seed=0,
                sampling=wire.SamplingParameters(),
                deadline=float("inf"),
                head_tokens=100,
                generation_prompt_tokens=4,
            )
            be.submit(followup_job)
            while True:
                ev = followup_job.events.get(timeout=5.0)
                if ev[0] in ("done", "error"):
                    self.assertEqual(ev[0], "done")
                    break
            self.assertEqual(len(coarse_calls), coarse_before)
            self.assertEqual(len(local_calls), 5)
        finally:
            be.close()
            engine_thread.join(timeout=2.0)

    def test_hybrid_retrieval_finds_lexical_and_embedding_needles(self):
        # 20 chunks of 32 tokens = 640 archive tokens; needle A at chunk 5 (lexical),
        # needle B at chunk 14 (embedding similarity only).
        chunk = 32
        num_chunks = 20
        archive = [10 + (i % 8) for i in range(chunk * num_chunks)]
        # Plant rare lexical needle in chunk 5
        needle_a = (9001, 9002, 9003, 9004)
        archive[5 * chunk + 4 : 5 * chunk + 8] = needle_a
        # Plant semantic-only needle in chunk 14
        needle_b = (8001, 8002, 8003, 8004)
        archive[14 * chunk + 4 : 14 * chunk + 8] = needle_b
        archive_t = tuple(archive)

        rng = np.random.default_rng(42)
        base_vec = rng.normal(0.0, 0.2, size=(1, 32)).astype(np.float32)
        embeds = base_vec + rng.normal(0.0, 0.01, size=(num_chunks, 32)).astype(np.float32)
        semantic_dir = rng.normal(0.0, 1.0, size=(32,)).astype(np.float32)
        embeds[14] = base_vec[0] + semantic_dir

        # Lexical query hits needle A cleanly and expands neighbors.
        got_lex = photon.select_archive_chunks(
            archive_t,
            (9001, 9002, 9003),
            chunk,
            chunk * 3,
            archive_embeds=embeds,
            query_embed=base_vec[0],
        )
        self.assertEqual(len(got_lex), chunk * 3)
        for tok in needle_a:
            self.assertIn(tok, got_lex)

        # Pure semantic query (no lexical overlap) hits needle B via GPU embedding cosine.
        got_sem = photon.select_archive_chunks(
            archive_t,
            (77777, 77778),
            chunk,
            chunk * 3,
            archive_embeds=embeds,
            query_embed=base_vec[0] + semantic_dir,
        )
        self.assertEqual(len(got_sem), chunk * 3)
        for tok in needle_b:
            self.assertIn(tok, got_sem)

    def test_opt_in_preserves_native_context_and_respects_per_request_override(self):
        parser = argparse.ArgumentParser()
        serve_options.add_serve_arguments(parser)
        args = parser.parse_args(
            ["--photon", "--photon-opt-in", "--max-context=131072"]
        )
        serve_options.check_serve_arguments(parser, args)
        eng = serve_options.engine_argv(args)
        # In opt-in mode, native MAX_CONTEXT is NOT forcibly clamped to 32K.
        self.assertEqual(eng[0], "131072")

        # Verify NativeBackend.photon_active_for under opt_in=True vs opt_in=False.
        cfg_opt = photon.PhotonConfig(enabled=True, opt_in=True)
        dummy = object.__new__(backend_mod.NativeBackend)
        dummy.photon = photon.PhotonHierarchy(cfg_opt)
        dummy.photon_config = cfg_opt
        self.assertFalse(dummy.photon_active_for(None))
        self.assertFalse(dummy.photon_active_for(False))
        self.assertTrue(dummy.photon_active_for(True))

        cfg_all = photon.PhotonConfig(enabled=True, opt_in=False)
        dummy.photon_config = cfg_all
        self.assertTrue(dummy.photon_active_for(None))
        self.assertFalse(dummy.photon_active_for(False))
        self.assertTrue(dummy.photon_active_for(True))


if __name__ == "__main__":
    unittest.main()
