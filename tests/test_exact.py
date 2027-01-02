#!/usr/bin/env python3
"""Compare raw GPU buffers against a frozen pre-optimization CUDA library.

Run on a Spark with the same weights layout, no model load required. The engine
uses linear causal caches rather than a wrapping KV ring. Test the selection
boundary, causal tails, repeated keys, invalid slots and non-monotone gathers.
"""
import argparse
import ctypes as C
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from test_kernels import lib, f32_to_bf16_u16, gpu_download, gpu_upload, GATE_PATH


MATRIX = (1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31, 32, 64, 65, 127, 128, 257, 512, 1024, 1025)
rng = np.random.default_rng(5551)


def bfloat(shape):
    return f32_to_bf16_u16(rng.standard_normal(shape).astype(np.float32))


class Check:
    def __init__(self, path, timing):
        self.ref = C.CDLL(str(path.resolve()))
        self.ref.bc_init.argtypes = [C.c_int32]
        self.ref.bc_sync.argtypes = []
        assert self.ref.bc_init(0) == lib.bc_init(0) == 0
        self.timing = timing
        self.results = []
        self.allocs = []
        self.gated = set()

    def put(self, a):
        ptr = gpu_upload(a)
        self.allocs.append(ptr)
        return ptr

    def release(self):
        for p in self.allocs:
            assert lib.bc_free(p) == 0
        self.allocs.clear()

    def call(self, impl, name, *args):
        fn = getattr(impl, name)
        fn.argtypes = getattr(lib, name).argtypes
        assert fn(*args) == 0, name

    def gate(self, group, dtype, reference, candidate):
        key = (group, dtype)
        if key in self.gated:
            return
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / f"{i}.raw" for i in range(2)]
            for file, buf in zip(files, (reference, candidate)):
                file.write_bytes(buf[:65536])
            subprocess.run([sys.executable, GATE_PATH, "compare", "--ref-bin", str(files[0]),
                            "--cand-bin", str(files[1]), "--dtype", dtype, "--bit-exact"],
                           check=True)
        self.gated.add(key)

    def compare(self, label, run, outputs, reps=0):
        """outputs is a list of (device address, shape, type) in write order."""
        result = []
        timings = []
        for impl in (self.ref, lib):
            assert impl.bc_sync() == 0
            for ptr, shape, dtype in outputs:
                assert lib.bc_zero(ptr, int(np.prod(shape)) * np.dtype(dtype).itemsize) == 0
            assert lib.bc_sync() == 0
            run(impl)
            assert impl.bc_sync() == 0, label
            tensors = [gpu_download(*desc) for desc in outputs]
            result.append(b"".join(x.tobytes() for x in tensors))
            if self.timing and reps:
                for _ in range(3):
                    run(impl)
                assert impl.bc_sync() == 0
                t0 = time.perf_counter_ns()
                for _ in range(reps):
                    run(impl)
                assert impl.bc_sync() == 0
                timings.append(round((time.perf_counter_ns() - t0) * 1e-3 / reps, 2))
        if result[0] != result[1]:
            a = np.frombuffer(result[0], np.uint8)
            b = np.frombuffer(result[1], np.uint8)
            diffs = np.flatnonzero(a != b)
            raise AssertionError(f"{label} {len(diffs)} mismatching bytes, first at {diffs[0]}")
        # The independent negative control flips one bit per operation
        # and result type. BF16 uses the gate's raw 16-bit comparison.
        off = 0
        for _, shape, dtype in outputs:
            t = np.dtype(dtype)
            size = int(np.prod(shape)) * t.itemsize
            gate = {"float32": "f32", "int32": "i32", "uint16": "f16"}.get(t.name)
            if gate:
                end = off + min(size, 65536)
                self.gate(label.split()[0], gate, result[0][off:end], result[1][off:end])
            off += size
        self.results.append(label)
        if timings:
            print(label, "ref/candidate us", *timings, flush=True)


def shortcut(c):
    # Check both packed strides and both result types. Each rank has
    # different weights, with the same layout and FP8 row scales.
    lib.bc_project_side.argtypes = [C.c_uint64]*5 + [C.c_int32] + [C.c_uint64]*3 + [C.c_int32]
    k = 5632
    for m in range(1, 9):
        x = c.put(bfloat((m, k)))
        gate = c.put(bfloat((128, k)))
        down = c.put(rng.integers(0, 256, (384, k), dtype=np.uint8) & 0xfe)
        scale = c.put(rng.random(384, dtype=np.float32))
        size = m * (128*4 + 384*2)
        guard = np.full(128, 0xa5, dtype=np.uint8)
        src = c.put(bfloat((m, k)))
        for n in (40, 136):
            w = c.put(bfloat((n, k)))
            aux = c.put(np.full(m * n * 2 + guard.size * 2, 0xa5, np.uint8)) + guard.size
            # The registered shortcut buffer is only guaranteed 4-byte alignment.
            for offset in (0, 4, 8, 12):
                out = c.put(np.full(offset + size + guard.size * 2, 0xa5, np.uint8)) + guard.size + offset
                latent = out + m * 128 * 4

                def run(impl):
                    if impl is lib:
                        c.call(impl, "bc_project_side", x, gate, down, scale, out, m, src, w, aux, n)
                    else:
                        c.call(impl, "bc_linear_f32", x, gate, 0, out, m, 128, k)
                        c.call(impl, "bc_linear", x, down, scale, latent, m, 384, k)
                        c.call(impl, "bc_linear", src, w, 0, aux, m, n, k)

                c.compare(f"shortcut-{n} m={m} offset={offset}", run,
                          [(out, (m, 128), np.float32), (latent, (m, 384), np.uint16),
                           (aux, (m, n), np.uint16)], 100 if not offset else 0)
                for addr in (out - guard.size, out + size, aux - guard.size, aux + m * n * 2):
                    assert np.array_equal(guard, gpu_download(addr, guard.shape, guard.dtype))
            for invalid in (0, n - 1, n + 1, 512):
                assert lib.bc_project_side(x, gate, down, scale, out, m, src, w, aux, invalid) != 0
            for invalid in (0, 9):
                assert lib.bc_project_side(x, gate, down, scale, out, invalid, src, w, aux, n) != 0
        c.release()


def decode_send(c):
    # The decode receiver sums a complete matrix. Exercise all four
    # source strides with guards bracketing the BF16 send payload.
    lib.bc_project_decode.argtypes = [C.c_uint64]*4 + [C.c_int32]*2
    local = np.random.default_rng(42)
    n = 5632
    guard = np.full(64, 0xc3, dtype=np.uint8)
    for k in (640, 2048, 1792, 5632):
        data = f32_to_bf16_u16(local.standard_normal((8, k)).astype(np.float32))
        data[-1, :8] = HAZARDS
        x = c.put(data)
        w = c.put(local.integers(0, 256, (n, k), dtype=np.uint8) & 0xfe)
        scale = c.put(local.uniform(0.0001, 0.1, n).astype(np.float32))
        base = c.put(np.full(2*8*n + 2*guard.size, 0xc3, dtype=np.uint8))
        dst = base + guard.size
        for m in range(1, 9):
            def run(impl):
                if impl is lib:
                    c.call(impl, "bc_project_decode", x, w, scale, dst, m, k)
                else:
                    c.call(impl, "bc_linear", x, w, scale, dst, m, n, k)

            c.compare(f"decode-send m={m} k={k}", run, [(dst, (m, n), np.uint16)])
            for addr in (base, dst + 2*m*n):
                assert np.array_equal(guard, gpu_download(addr, guard.shape, guard.dtype))
        for y, count, stride in ((dst+2, 1, k), (dst, 0, k), (dst, 9, k), (dst, 1, k-1)):
            assert lib.bc_project_decode(x, w, scale, y, count, stride) != 0
        c.release()


def planar_attention(c, full):
    """Each of four query planes has its own projection and eight heads."""
    u, i = C.c_uint64, C.c_int32
    lib.bc_mqa_planes.argtypes = [u] * 5 + [i]
    assert lib.bc_mqa_planes(0, 0, 0, 0, 0, 0) != 0
    lengths = [0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 63, 65, 127, 128,
               255, 256, 1023, 1024, 1025, 2047, 2048]
    for m in (5, 7, 16, 32, 63, 64, 65, 127, 128, 129, 257) + ((511, 1024, 1025, 4096) if full else ()):
        heads, k, top = 8, 256, 2048
        # Hashing the generated IDs alone would miss errors on the other 31 heads.
        query = bfloat((4, m, heads * k))
        for r in range(4):
            query[r, r + 1, :8] = HAZARDS
        seq = 4099
        keys = rng.integers(0, 255, (seq, 528), dtype=np.uint8)
        keys[:, :512] &= 0xfe
        keys[:, 512:].view(np.float32)[:] = rng.choice([2**-12, 2**-7, 2**-1], (seq, 4))
        counts = np.resize(np.array(lengths, dtype=np.int32), m)
        ids = rng.integers(0, seq, (m, top), dtype=np.int32)
        # Invalid slots, duplicates, empty final rows and untouched padding.
        ids[::2, 2:17:4] = -1
        ids[1::2, 2:17:4] = seq - 1
        counts[-1] = 0
        ids[np.arange(top) >= counts[:, None]] = -1
        q, kv, index, valid = map(c.put, (query, keys, ids, counts))
        guard = np.full(query.size + 32, 0xa55a, np.uint16)
        out = c.put(guard)
        y = out + 32
        plane = query[0].nbytes

        def run(impl):
            if impl is lib:
                c.call(impl, "bc_mqa_planes", q, kv, index, valid, y, m)
            else:
                for r in range(4):
                    c.call(impl, "bc_sparse_mqa_fp8_fwd", q + r*plane, kv, index, valid, 0, 0,
                           y + r*plane, m, heads, heads*k, top, top)

        c.compare(f"mqa-planes m={m}", run, [(y, query.shape, np.uint16)])
        view = gpu_download(out, guard.shape, np.uint16)
        assert np.all(view[:16] == 0xa55a) and np.all(view[-16:] == 0xa55a)
        c.release()


def latent_planes(c):
    """Check each normalized row against a separately rounded four-rank reduction."""
    u, i, f = C.c_uint64, C.c_int32, C.c_float
    lib.bc_latent_norm4.argtypes = [u, u, f, u, i, i]
    lib.bc_rmsnorm.argtypes = [u, u, u, f, i, i, u]
    h = 1536
    for m in (*range(1, 9), 9, 13, 16, 17, 31, 32):
        stride = m * h + 32
        planes = np.full((4, stride), 0x7fff, dtype=np.uint16)
        rows = planes[:, :m*h].reshape(4, m, h)
        rows[:] = bfloat(rows.shape)
        if m > 1:
            for rank in range(4):
                rows[rank, -1, 8*rank:8*rank+8] = HAZARDS
        # A nearly cancelling triple followed by half a BF16 step.
        rows[:, 0, :8] = np.array([0x4c80, 0x3f80, 0xcc80, 0x3b80], np.uint16)[:, None]
        v = (rows.astype(np.uint32) << 16).view(np.float32)
        with np.errstate(invalid="ignore", over="ignore"):
            acc = ((v[0] + v[1]) + v[2]) + v[3]
        rounded = f32_to_bf16_u16(acc)
        rounded[np.isnan(acc)] = 0x7fff
        weight, x, total = map(c.put, [bfloat((h,)), planes, rounded])
        result = np.full(16 + m*h, 0x6afe, np.uint16)
        region = c.put(result)
        out = region + 16

        def run(impl):
            if impl is lib:
                c.call(impl, 'bc_latent_norm4', x, weight, 1e-5, out, m, stride)
            else:
                c.call(impl, 'bc_rmsnorm', total, 0, weight, 1e-5, m, h, out)

        assert lib.bc_latent_norm4(x, weight, 1e-5, out, m, m*h - 1) != 0
        assert lib.bc_latent_norm4(x, weight, 1e-5, out, 33, stride) != 0
        c.compare(f"latent planes m={m}", run, [(out, (m, h), np.uint16)])
        observed = gpu_download(region, result.shape, result.dtype)
        for part in (slice(8), slice(-8, None)):
            assert np.array_equal(observed[part], result[part])
        assert np.array_equal(gpu_download(x, planes.shape, planes.dtype), planes)
        c.release()


def fold_planes(c, full):
    """Compare the folded update with separate rank-ordered sum and write/read."""
    u, i, f = C.c_uint64, C.c_int32, C.c_float
    lib.bc_transition_rows.argtypes = [u]*5 + [f] + [u]*6 + [f, i, i, i]
    lib.bc_copy_d2d.argtypes = [u]*3
    h = 5632
    for m in (*range(1, 9), 9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 257) + ((1025, 4096) if full else ()):
        streams = bfloat((m, 3, h))
        planes = bfloat((4, m, h))
        planes[0, -1, :8] = HAZARDS
        planes[1, -1, 8:16] = HAZARDS
        planes[2, -1, 16:24] = HAZARDS
        planes[3, -1, 24:32] = HAZARDS
        s, start, parts = c.put(streams), c.put(streams), c.put(planes)
        # Each rank writes a separate plane on a fixed pitch. Leave a
        # nonfinite gap after each one to detect a stray contiguous read.
        stride = m*h + 64 if m <= 32 else 1
        if stride > 1:
            padded = np.full((4, stride), 0x7fff, np.uint16)
            padded[:, :m*h] = planes.reshape(4, m*h)
            spaced = c.put(padded)
        # Match the rank-ordered FP32 sum and CUDA's canonical BF16 NaN.
        values = (planes.astype(np.uint32) << 16).view(np.float32)
        with np.errstate(invalid="ignore", over="ignore"):
            reduced = ((values[0] + values[1]) + values[2]) + values[3]
        rounded = f32_to_bf16_u16(reduced)
        rounded[np.isnan(reduced)] = 0x7fff
        total = c.put(rounded)

        def logits():
            return c.put(rng.standard_normal(3).astype(np.float32))
        write, ret = logits(), logits()
        read0, read1 = logits(), logits()
        norm0, norm1 = c.put(bfloat((h,))), c.put(bfloat((h,)))
        update, out0, out1 = (c.put(bfloat((m, h))) for _ in range(3))
        for bad in (-1, m*h - 4, m*h + 1, 1 << 29):
            assert lib.bc_transition_rows(s, parts, 0, write, ret, 0.1, read0, norm0, out0,
                                          0, 0, 0, 1e-5, m, h, bad) != 0
        layouts = [(parts, m*h)]
        if stride > 1:
            layouts.append((spaced, stride))
        for src, pitch in layouts:
            for add in (False, True):
                for o in (0, out1):
                    def run(impl):
                        c.call(impl, "bc_copy_d2d", s, start, streams.nbytes)
                        if impl is lib:
                            c.call(impl, "bc_transition_rows", s, update if add else src, src if add else 0,
                                   write, ret, 0.1, read0, norm0, out0, read1, norm1, o, 1e-5, m, h, pitch)
                        else:
                            c.call(impl, "bc_wide_write", s, update if add else total, total if add else 0,
                                   write, ret, 0.1, m, h)
                            c.call(impl, "bc_wide_read_rmsnorm", s, read0, norm0, 1e-5, m, h, out0)
                            if o:
                                c.call(impl, "bc_wide_read_rmsnorm", s, read1, norm1, 1e-5, m, h, out1)

                    observed = [(s, streams.shape, np.uint16), (out0, (m, h), np.uint16)]
                    if o:
                        observed.append((o, (m, h), np.uint16))
                    c.compare(f"fold m={m} pitch={pitch} extra={add} shortcut={bool(o)}", run, observed)
        c.release()


def attention(c, full):
    for m, length in ([(m, n) for m in (1, 2, 3, 4) for n in
                       (0, 1, 3, 7, 16, 63, 127, 257, 512, 1023, 1024, 1025, 2047, 2048)] +
                      [(m, 33) for m in MATRIX if m > 4] +
                      [(m, n) for m in (5, 9, 17, 32) for n in (0, 1, 7, 15, 16, 17, 32, 63, 2048)] +
                      ([(m, n) for m in (32, 256, 1024) for n in (512, 2048)] if full else [])):
        heads, topk = 8, 2048
        seq = max(1, length)
        kv = rng.integers(0, 255, (seq, 528), dtype=np.uint8)
        kv[:, :512] &= 0xfe
        kv[:, 512:].view(np.float32)[:] = rng.choice([2**-8, 2**-7, 2**-5], (seq, 4))
        q = bfloat((m, heads*256 + 512))
        q[0, :8] = [0, 0x8000, 1, 0x8001, 0x7f7f, 0x7f80, 0xff80, 0x7fc1]
        ids = np.full((m, topk), -1, np.int32)
        counts = np.array([max(0, length - i) for i in range(m)], dtype=np.int32)
        for i, n in enumerate(counts):
            ids[i, :n] = rng.permutation(seq)[:n]
        if length > 8:
            ids[0, 2] = -1
        mid = c.put(np.zeros((min(4, m), heads, 8, 256), np.float32))
        lse = c.put(np.zeros((min(4, m), heads, 8), np.float32))
        y = np.zeros((m, heads, 256), np.uint16)
        args = (c.put(q), c.put(kv), c.put(ids), c.put(counts), mid, lse, c.put(y),
                m, heads, q.shape[1], topk, length)
        outputs = [(args[6], y.shape, y.dtype)]
        if m <= 4 and length > 1024:
            outputs.extend([(mid, (m, heads, 8, 256), np.float32), (lse, (m, heads, 8), np.float32)])
        c.compare(f"mqa m={m} len={length}", lambda impl: c.call(impl, "bc_sparse_mqa_fp8_fwd", *args),
                  outputs, 80 if m in (1, 4) and length in (63, 257, 512, 1024, 2048)
                  else (10 if m in (32, 256, 1024) and length in (512, 2048) else 0))
        c.release()

    # Exercise partial groups of heads, negative indices in the middle
    # of a tile and empty rows. Guard both ends of the packed output.
    for m in (7, 32, 33, 1024, 1025):
        for heads, topk in ((1, 7), (3, 17), (7, 33), (8, 65)):
            live = 2*topk + 1
            kv = rng.integers(0, 256, (live, 528), dtype=np.uint8)
            kv[:, :512] &= 0xfe
            kv[:, 512:].view(np.float32)[:] = rng.choice([2**-8, 2**-7, 2**-5], (live, 4))
            q = bfloat((m, heads*256 + 512))
            q[1, :8] = HAZARDS
            q[2, (heads-1)*256:(heads-1)*256+8] = HAZARDS
            ids = rng.integers(-2, live, (m, topk), dtype=np.int32)
            counts = rng.integers(0, topk+1, m, dtype=np.int32)
            counts[:5] = [0, 1, topk, topk-1, topk]
            ids[1, 0] = ids[2, 0] = 0
            ids[2, :] = np.arange(topk)
            ids[3, :] = -1
            ids[4, 7::8] = -1
            pad = np.full(m*heads*256 + 128, 0xba51, dtype=np.uint16)
            base = c.put(pad)
            dst = base + 128
            args = (c.put(q), c.put(kv), c.put(ids), c.put(counts), 0, 0, dst,
                    m, heads, q.shape[1], topk, topk)
            label = f"mqa m={m} heads={heads} topk={topk}"
            c.compare(label, lambda impl: c.call(impl, "bc_sparse_mqa_fp8_fwd", *args),
                      [(dst, (m, heads, 256), pad.dtype)])
            out = gpu_download(base, pad.shape, pad.dtype)
            assert (out[:64] == pad[:64]).all() and (out[-64:] == pad[-64:]).all(), label
            c.release()


TAILS = [1, 3, 15, 31, 33, 63, 127, 129, 255, 513]
HAZARDS = [0, 0x8000, 1, 0x8001, 0x7f7f, 0x7f80, 0xff80, 0x7fc1]


def dense(c, full):
    shapes = [(m, 40, 5632) for m in (1, 2, 3, 4, 7, 8, 9, 13, 16, 32)]
    shapes += [(m, n, 5632) for n in (40, 136) for m in (9, 17, 33, 127, 255, 256,
                                                           257, 511, 512, 1023, 1024, 1025)]
    shapes += [(m, TAILS[i % len(TAILS)], 256) for i, m in enumerate(MATRIX)]
    shapes += [(17, n, k) for n, k in zip(TAILS, reversed(TAILS))]
    shapes += [(m, 128, 256) for m in (9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128,
                                         129, 191, 192, 193, 255, 256, 511, 1023, 1024, 1025,
                                         2049, 4095, 4096, 8191, 8192, 16383, 16384)]
    # Two and four channels per warp, including partial blocks.
    shapes += [(m, n, 256) for m in range(1, 10) for n in (1022, 1024, 1025, 1026, 1028, 1032, 1048)]
    # Same accumulator bits when the last tile is repacked for the ring.
    shapes += [(m, 5632, 256) for m in (255, 256, 257, 383, 384, 385)]
    if full:
        shapes += [(257, 5632, 5632), (2051, 5632, 2048), (16384, 5632, 640)]
        # Large tiles use dynamic shared memory. Check both sides of the
        # cutoff, partial row strips, packed ring output and fused activation.
        shapes += [(m, 1536, 1536) for m in (4095, 4096, 4097)]
        shapes += [(4097, 5632, 1792), (6145, 5632, 2048), (8192, 1792, 5632),
                   (12291, 7680, 5632), (16384, 5632, 1792)]
        shapes += [(m, n, k) for m in (4, 32, 1024) for n, k in
                   [(7680, 5632), (5632, 640), (1536, 5632), (5632, 1792), (136, 5632)]]
        # Tensor-map dispatch and a final partial tile on each axis.
        # Odd multiples of 64 also exercise the last barrier phase.
        shapes += [(m, 2048, 4160) for m in (511, 512, 513)]
        shapes += [(m, 1536, 1600) for m in (1023, 1024, 1025)]
        shapes += [(m, 5632, 704) for m in (2047, 2048, 2049)]
        shapes += [(m, 1792, 1600) for m in (2047, 2048, 2049)]
        shapes += [(6841, 5632, 1792), (1711, 7680, 5632)]
    for m, n, k in shapes:
        x = bfloat((m, k))
        if k in (256, 704, 1600, 4160):
            x[0, :8] = HAZARDS
        for fp8 in (False, True):
            if fp8:
                w = rng.integers(0, 256, (n, k), dtype=np.uint8) & 0xfe
                sc = c.put(rng.random(n, dtype=np.float32))
            else:
                w = bfloat((n, k))
                sc = 0
            dx, dw = c.put(x), c.put(w)
            functions = ["bc_linear"]
            if n*k <= 1000000 and k != 5632:
                functions += ["bc_linear_f32", "bc_linear_clamped_relu2"]
            elif fp8 and ((m, n, k) in ((4097, 1536, 1536), (8192, 1792, 5632))
                          or (n, k) == (1792, 1600)):
                functions.append("bc_linear_clamped_relu2")
            for fn in functions:
                out = np.zeros((m, n), np.float32 if "f32" in fn else np.uint16)
                dy = c.put(out)
                args = [dx, dw, sc, dy, m, n, k] + ([16.] if "relu" in fn else [])
                reps = 120 if n == 40 and m in (1, 4, 8) else (12 if n*k > 1000000 else 0)
                c.compare(f"{fn} m={m} n={n} k={k} fp8={int(fp8)}",
                          lambda impl: c.call(impl, fn, *args), [(dy, out.shape, out.dtype)], reps)
            c.release()


def short_projections(c, full):
    """Every resumed row must match the corresponding row in cold prefill."""
    lib.bc_prefill_wide.argtypes = [C.c_int32]
    widths = [*range(1, 10), 13, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65,
              95, 96, 97, 127, 128, 129, 159, 160, 161, 191, 192, 193,
              223, 255, 256, 257, 319, 351, 352, 353, 383, 384, 385, 447, 479, 480, 481, 511, 512, 513, 575, 607, 608, 609,
              639, 640, 641, 671, 703, 704, 705, 767, 768, 769, 895, 896, 897]
    # Include a minimum tile, both kinds of 64-column tail and K with
    # an odd number of 128-element stripes. The latter checks buffer parity.
    shapes = [(128, 128), (192, 256), (256, 192), (256, 384)]
    if full:
        shapes += [(7680, 5632), (5632, 640), (1792, 5632), (5632, 1792),
                   (5632, 1536), (2560, 5632), (5632, 2048), (384, 5632), (5632, 5632)]
    gen = np.random.default_rng(373)
    guard = np.full(64, 0xa5, np.uint8)
    for n, k in shapes:
        x = f32_to_bf16_u16(gen.standard_normal((max(widths), k)).astype(np.float32))
        if k <= 384:
            x[0, :8] = HAZARDS
        dx = c.put(x)
        w = gen.integers(0, 256, (n, k), dtype=np.uint8)
        w[(w & 127) == 127] -= 1
        dw = c.put(w)
        scale = c.put(gen.random(n, dtype=np.float32))
        for m in widths:
            size = max(9, m) * n * 2
            buf = c.put(np.full(size + guard.size * 2, 0xa5, np.uint8))
            y = buf + guard.size
            # The candidate must not touch any of the reference-only rows.
            tail = y + m * n * 2

            for act in (False, True):
                name = "bc_linear_clamped_relu2" if act else "bc_linear"

                def run(impl):
                    # A 1..8 row warm suffix can come from the middle of
                    # a wider prompt. Use the cold kernel on the reference.
                    if impl is lib and m < 9:
                        assert lib.bc_zero(tail, size - m * n * 2) == 0
                    wide = impl is lib and m <= 8
                    if wide:
                        c.call(impl, "bc_prefill_wide", 1)
                    try:
                        rows = m if impl is lib else max(m, 9)
                        c.call(impl, name, dx, dw, scale, y, rows, n, k, *([16.] if act else []))
                    finally:
                        if wide:
                            c.call(impl, "bc_prefill_wide", 0)

                c.compare(f"short-{name} m={m} n={n} k={k}", run, [(y, (m, n), np.uint16)])
                if m < 9:
                    assert not gpu_download(tail, (9 - m, n), np.uint16).any()
                for addr in (buf, y + size):
                    assert np.array_equal(guard, gpu_download(addr, guard.shape, guard.dtype))
        c.release()


def packed_down(c, w, sf):
    """Check every in-memory expert word and scale in the four-way layout."""
    words = gpu_download(w, (512 * 1536 // 32, 32, 1792 // 4), np.uint16)
    scales = gpu_download(sf, (512 * 1536 // 32, 32, 1792 // 32), np.uint8)
    wp, sp = c.put(words), c.put(scales)
    lib.bc_prepare_expert_down.argtypes = [C.c_uint64] * 4
    assert lib.bc_prepare_expert_down(wp, sp, words.nbytes - 2, scales.nbytes) != 0
    assert lib.bc_prepare_expert_down(wp, sp, words.nbytes, scales.nbytes - 1) != 0
    c.call(lib, "bc_prepare_expert_down", wp, sp, words.nbytes, scales.nbytes)
    assert lib.bc_sync() == 0
    for name, src, dst in (("weights", words, wp), ("scales", scales, sp)):
        if name == "weights":
            # A packed uint16 groups the same input from channels
            # lane, lane + 32, lane + 64 and lane + 96 in a panel.
            panels = src.reshape(-1, 4, 32, 1792 // 4)
            expected = np.zeros((len(panels), 1792, 32), dtype=np.uint16)
            for r in range(4):
                for i in range(4):
                    nibble = (panels[:, r].swapaxes(1, 2) >> (4 * i)) & 15
                    expected[:, i::4] |= nibble << (4 * r)
        else:
            expected = src.swapaxes(1, 2)
        obtained = gpu_download(dst, expected.shape, expected.dtype)
        assert np.array_equal(obtained, expected), name
        c.gate("transpose-" + name, "i32", expected[0].tobytes(), obtained[0].tobytes())
    return wp, sp


def check_grouped_rows(ids, raw, actual):
    # Atomics can reorder routes within each expert. Compare complete,
    # sorted BF16 rows, preserving duplicate routes and signed zeros.
    m, n = len(ids), raw.shape[1]
    routes = ids.reshape(-1)
    order = np.argsort(routes, kind="stable")
    row_type = np.dtype((np.void, n * raw.itemsize))
    start = 0
    for count in np.bincount(routes):
        end = start + count
        if end > start:
            ref_rows = raw[order[start:end]].view(row_type).ravel()
            got_rows = actual[start:end].view(row_type).ravel()
            assert np.array_equal(np.sort(ref_rows), np.sort(got_rows)), (m, start)
        start = end
    assert start == len(raw)


def expert_rows(c):
    """A zero column may change private W1 scratch, never the slots or result."""
    lib.bc_expert_rows.argtypes = [C.c_uint64] * 8
    lib.bc_moe_target_begin.argtypes = (
        [C.c_uint64] * 2 + [C.c_int32] + [C.c_uint64] * 5 + [C.c_int32] * 4 + [C.c_float]
    )
    lib.bc_moe_prefill_columns.argtypes = [C.c_int32] + [C.c_uint64] * 6 + [C.c_int32] * 6
    lib.bc_prepare_expert_down.argtypes = [C.c_uint64] * 4
    lib.bc_moe_model_forward.argtypes = [C.c_int32] + [C.c_uint64] * 10 + [C.c_int32] * 4 + [C.c_float]
    lib.bc_moe_target.argtypes = [C.c_uint64] + lib.bc_moe_model_forward.argtypes
    lib.bc_prefill_wide.argtypes = [C.c_int32]
    g = np.random.default_rng(1291)
    ne, n, k, top = 512, 1792, 1536, 10
    w1 = c.put(g.integers(0, 256, (ne, n, k//2), np.uint8))
    sf = g.integers(118, 124, (ne, n, k//32), np.uint8)
    sf[1, :4, -1] = [159, 160, 254, 255]
    s1 = c.put(sf)
    raw = g.integers(0, 256, (ne, k, n//2), np.uint8)
    mask = g.choice(np.array([0x88, 0x8f, 0xf8, 0xff], np.uint8), size=(ne, n//2))
    mask[:4] = 0x88
    raw &= mask[:, None, :]
    raw[2, -1, ::2] |= 0x10
    raw[2, 0, 1::2] |= 0x04
    raw[-1, :, :] |= 0x11
    es = g.integers(118, 124, (ne, k, n//32), np.uint8)
    es[3, -1, :3] = [250, 251, 255]
    # Use a separate copy per implementation. Packed W2 layouts can differ.
    w2, s2, rw, rs = (c.put(a) for a in (raw, es, raw, es))
    used = np.bitwise_or.reduce(raw, axis=1)
    omit = np.stack((used & 7, used & 0x70), axis=2).reshape(ne, n) == 0
    omit &= np.max(sf, axis=2) <= 159
    omit &= (np.max(es, axis=1) <= 250).repeat(32, axis=1)
    assert omit[3].sum() == n - 64
    assert omit[0].all() and not omit[-1].any() and omit[1].sum() == n - 3
    expected = np.arange(n, dtype=np.uint16)[None, :] | (omit.astype(np.uint16) << 15)
    expected.sort(axis=1)
    size = expected.nbytes + 4
    sentinel = np.full(size//2 + 16, 0xbaad, np.uint16)
    ptr = c.put(sentinel)
    rows = ptr + 16
    args = [w2, s1, s2, rows, raw.nbytes, sf.nbytes, es.nbytes, size]
    for j in range(len(args)):
        invalid = args.copy()
        invalid[j] = 0 if j < 4 else invalid[j] - 1
        assert lib.bc_expert_rows(*invalid) < 0
    count = int(omit.sum())
    assert lib.bc_expert_rows(*args) == count
    table = gpu_download(ptr, sentinel.shape, sentinel.dtype)
    assert np.all(table[:8] == 0xbaad) and np.all(table[-8:] == 0xbaad)
    assert table[-10:-8].view(np.uint32)[0] == count
    actual = table[8:-10].reshape(ne, n)
    assert np.array_equal(actual, expected)
    c.gate("expert-rows", "i32", expected.tobytes(), actual.tobytes())
    for impl, w, s in ((lib, w2, s2), (c.ref, rw, rs)):
        c.call(impl, "bc_prepare_expert_down", w, s, raw.nbytes, es.nbytes)
        assert impl.bc_sync() == 0

    def run(m, edge=None, scale=16., wide=False, mapped=True):
        keep = len(c.allocs)
        ids = g.integers(0, ne, size=(m, top), dtype=np.int32)
        ids[:, :5] = [0, 1, 2, 511, 2]
        x = f32_to_bf16_u16(g.standard_normal((m, k)).astype(np.float32))
        if edge is not None:
            x[-1, -1] = edge
        inputs = (c.put(x), c.put(ids), c.put(g.random(ids.shape, dtype=np.float32)), w1, s1)
        a = np.empty((m, top, n), np.uint16)
        slots = np.empty((m, top, k), np.uint32)
        y = np.empty((m, k), np.uint16)
        outputs = (a, slots, y)
        result = []
        # The original library has no wide-suffix mode. Use the full
        # current projection for that fallback case only.
        ref = lib if wide else c.ref
        c.call(lib, "bc_prefill_wide", int(wide))
        try:
            for side, impl in enumerate((ref, lib)):
                for buf in outputs:
                    buf.fill(0xdead if side else 0xbeef)
                da, ds, dy = map(c.put, outputs)
                down = (w2, s2) if impl is lib else (rw, rs)
                call = (4, ds, *inputs, *down, da, dy, m, top, n, k, scale)
                if side and m >= 255:
                    c.call(lib, "bc_moe_target_begin", rows if mapped else 0, ds, 4, inputs[0], inputs[1],
                           w1, s1, da, m, top, n, k, scale)
                    for lo, hi in ((0, 64), (64, 768), (768, k)):
                        c.call(lib, "bc_moe_prefill_columns", 4, ds, da, inputs[2], w2, s2,
                               dy, m, top, n, k, lo, hi)
                elif side:
                    c.call(lib, "bc_moe_target", rows if mapped else 0, *call)
                else:
                    c.call(impl, "bc_moe_model_forward", *call)
                assert impl.bc_sync() == 0
                result.append([gpu_download(p, t.shape, t.dtype) for p, t in zip((da, ds, dy), outputs)])
        finally:
            c.call(lib, "bc_prefill_wide", 0)
        eligible = m <= 8 or 256 <= m < 3072
        chosen = mapped and not wide and eligible and scale == 16. and (edge is None or (edge & 0x7fff) <= 0x4f80)
        if chosen:
            assert np.any(result[0][0][omit[ids]] != 0)
            result[0][0][omit[ids]] = 0
        label = f"expert-rows m={m} edge={edge} clamp={scale} wide={wide} mapped={mapped}"
        for name, fmt, want, got in zip(("up", "slots", "out"), ("f16", "f32", "f16"), *result):
            if name == "up" and m >= 1024:
                check_grouped_rows(ids, want.reshape(-1, n), got.reshape(-1, n))
                continue
            assert np.array_equal(want, got), (label, name, np.count_nonzero(want != got))
            c.gate("expert-rows-" + name, fmt, want.tobytes(), got.tobytes())
        c.results.append(label)
        while len(c.allocs) > keep:
            assert lib.bc_free(c.allocs.pop()) == 0

    for m in (255, 256, 257, 1023, 1024, 1025, 3071, 3072):
        run(m)
    for m in (256, 1024):
        run(m, edge=0xcf81)
        run(m, edge=0x7fc1)
        run(m, scale=8.)
        run(m, mapped=False)
    for m in range(1, 10):
        run(m)
    for m in (1, 8):
        for edge in (0x4f80, 0xcf80, 0x4f81, 0xcf81, 0x7f80, 0xff80, 0x7fc1):
            run(m, edge)
        run(m, scale=8.)
        run(m, mapped=False)
        run(m, wide=True)
    c.release()


def experts(c, full, verify=False):
    lib.bc_moe_mxfp4_forward.argtypes = [C.c_uint64] * 9 + [C.c_int32] * 4 + [C.c_float]
    lib.bc_moe_begin.argtypes = [C.c_uint64] * 5 + [C.c_int32] * 4 + [C.c_float]
    lib.bc_moe_columns.argtypes = [C.c_uint64] * 5 + [C.c_int32] * 6
    lib.bc_moe_forward_into.argtypes = [C.c_uint64] + lib.bc_moe_mxfp4_forward.argtypes
    lib.bc_moe_columns_into.argtypes = [C.c_uint64] + lib.bc_moe_columns.argtypes
    lib.bc_moe_model_forward.argtypes = [C.c_int32] + lib.bc_moe_forward_into.argtypes
    lib.bc_moe_model_begin.argtypes = [C.c_int32] + lib.bc_moe_begin.argtypes
    lib.bc_moe_model_columns.argtypes = [C.c_int32] + lib.bc_moe_columns_into.argtypes
    lib.bc_moe_prefill_begin.argtypes = lib.bc_moe_model_begin.argtypes
    lib.bc_moe_prefill_columns.argtypes = lib.bc_moe_model_columns.argtypes
    lib.bc_prefill_wide.argtypes = [C.c_int32]
    for size in (['test', 'model'] if full else ['test']):
        large = size == 'model'
        ne, n, k = (512, 1792, 1536) if large else (23, 96, 160)
        topk = 10

        def weights(n, k):
            w = rng.integers(0, 256, (ne, n, k//2), dtype=np.uint8)
            sf = rng.integers(118, 124, (ne, n, k//32), dtype=np.uint8)
            if not large:
                # Exercise the full UE8M0 range, including slow-path extremes.
                sf.ravel()[:256] = np.arange(256, dtype=np.uint8)
            return c.put(w), c.put(sf)

        w1, s1 = weights(n, k)
        w2, s2 = weights(k, n)
        if large:
            wp, sp = packed_down(c, w2, s2)
        # Include both edges of the 16-row tiles and check the return
        # to 32-row expert groups when the extension exceeds 32 tokens.
        rows = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256, 257, 511, 512,
                513, 1023, 1024, 1025, 2048,
                3071, 3072, 3073, 4096, 6554, 8191, 8192, 8193, 16384) if large else MATRIX
        if verify:
            rows = ((9, 12, 16, 23, 24, 25, 31, 32, 33, 48, 63, 64) if large
                    else (9, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 47, 49, 55, 63, 64))
        for m in rows:
            x = bfloat((m, k))
            if not large or m in (5, 33):
                x[0, :8] = HAZARDS
            ids = rng.integers(0, ne, (m, topk), dtype=np.int32)
            if large and 2 <= m <= 8:
                # Run each group size and multiple full groups followed
                # by a tail. Check equal experts in distinct token slots.
                ids[:, 0] = 0
                ids[:, 1] = 0
                ids[1:, 2] = 1
            if verify:
                ids[:, :2] = 0  # Long run, including repeated slots in one row.
                if large and m >= 24:
                    for tail in range(1, 6):
                        ids[:5 + tail, tail + 1] = tail
            if m > 64:
                ids[::2, 0] = 0  # Skew, duplicate assignments and long lists.
            if large and m in (3071, 3072, 3073, 8193):
                # Force groups on both sides of the 64-row dispatch and
                # 128-row segmentation boundaries. Include a second tile
                # with exactly 64 and 65 remaining assignments.
                counts = (31, 32, 33, 63, 64, 65, 127, 128, 129, 192, 193, 256)
                for j, count in enumerate(counts):
                    expert = ne - 1 - j
                    ids[ids == expert] = 0
                    ids[sum(counts[:j]):sum(counts[:j+1]), 1] = expert
                    assert np.count_nonzero(ids == expert) == count
            wt = rng.random((m, topk), dtype=np.float32)
            act = np.zeros((m * topk, n), np.uint16)
            y = np.zeros((m, k), np.uint16)
            dx, di, dw, da, dy = map(c.put, (x, ids, wt, act, y))

            def both(impl):
                if impl is lib:
                    c.call(impl, 'bc_moe_mxfp4_forward', dx, di, dw, w1, s1, w2, s2,
                           da, dy, m, topk, n, k, 16.)
                else:
                    # The frozen engine prefilled at most 1024 rows per call.
                    # Evenly sized subtiles avoid a spurious GEMV tail for m=1025.
                    parts = m if verify else (m + 1023) // 1024
                    for j in range(parts):
                        start, end = m*j//parts, m*(j+1)//parts
                        rows = end - start
                        act_ptr = da + start * topk * n * 2
                        off = start * topk * 4
                        c.call(impl, 'bc_moe_mxfp4_up', dx + start*k*2, di + off, w1, s1, act_ptr,
                               rows, topk, n, k, 16.)
                        c.call(impl, 'bc_moe_mxfp4_down_accum', act_ptr, di + off, dw + off, w2, s2,
                               dy + start*k*2, rows, topk, k, n)
            reps = (50 if m <= 8 else 8) if large else 0
            label = "verify-experts" if verify else "experts"
            c.compare(f"{label} m={m} n={n} k={k}", both,
                      [(da, act.shape, act.dtype), (dy, y.shape, y.dtype)], reps)
            if large:
                def model(impl, slots=0, count=m):
                    if impl is lib:
                        c.call(impl, "bc_moe_model_forward", 4, slots, dx, di, dw, w1, s1,
                               wp, sp, da, dy, count, topk, n, k, 16.)
                    else:
                        both(impl)

                outputs = [(da, act.shape, act.dtype), (dy, y.shape, y.dtype)]
                c.compare(f"packed-{label} m={m}", model, outputs)
                if not verify and m == 16:
                    # A short extension of a longer prompt must still use
                    # the tensor-core path of the original cold prompt.
                    for width in range(1, 9):
                        def suffix(impl):
                            if impl is not lib:
                                return both(impl)
                            c.call(lib, "bc_prefill_wide", 1)
                            try:
                                model(impl, count=width)
                            finally:
                                c.call(lib, "bc_prefill_wide", 0)
                        c.compare(f"packed-suffix m={width}", suffix,
                                  [(da, (width * topk, n), act.dtype), (dy, (width, k), y.dtype)])

            if large and not verify and m >= 256:
                def interleaved(impl, cuts=(0, k // 2, k), slots=0):
                    if impl is not lib:
                        both(impl)
                        return
                    c.call(impl, 'bc_moe_begin', dx, di, w1, s1, da, m, topk, n, k, 16.)
                    for lo, hi in zip(cuts, cuts[1:]):
                        args = (da, dw, w2, s2, dy, m, topk, n, k, lo, hi)
                        if slots:
                            c.call(impl, 'bc_moe_columns_into', slots, *args)
                        else:
                            c.call(impl, 'bc_moe_columns', *args)

                buffers = [(da, act.shape, act.dtype), (dy, y.shape, y.dtype)]
                c.compare(f"columns m={m} n={n} k={k}", interleaved, buffers)
                if m in (3072, 4096, 8193, 16384):
                    # The registered down path allows 64-column slices even
                    # when the corresponding up projection uses 128-row tiles.
                    c.compare(f"columns64 m={m} n={n} k={k}",
                              lambda impl: interleaved(impl, (0, 64, 192, k)), buffers)
            if m in (2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 256, 1024, 4096, 8193, 16384):
                # Require the real caller-owned slot extent and intact guards.
                # Every pair contributes one FP32 row in the original order.
                size_bytes = m * topk * k * 4
                guard = np.full(256, 0xA5, np.uint8)
                arena = c.put(np.full(size_bytes + 2 * guard.size, guard[0], np.uint8))
                slots = arena + guard.size

                def owned(impl):
                    if impl is not lib:
                        both(impl)
                    elif large and not verify and m >= 256:
                        interleaved(impl, slots=slots)
                    else:
                        c.call(impl, 'bc_moe_forward_into', slots, dx, di, dw, w1, s1,
                               w2, s2, da, dy, m, topk, n, k, 16.)

                c.compare(f"owned-{label} m={m} n={n} k={k}", owned,
                          [(da, act.shape, act.dtype), (dy, y.shape, y.dtype)])
                for address in (arena, slots + size_bytes):
                    assert np.array_equal(gpu_download(address, guard.shape, guard.dtype), guard)
                for address in (slots, slots + size_bytes - guard.size):
                    assert not np.array_equal(gpu_download(address, guard.shape, guard.dtype), guard)
                if large:
                    # Compare all FP32 partials before their weighted sum.
                    # The raw single-token kernel has no partial buffer.
                    def routed(impl):
                        if impl is not lib:
                            c.call(lib, "bc_moe_forward_into", slots, dx, di, dw, w1, s1,
                                   w2, s2, da, dy, m, topk, n, k, 16.)
                        elif verify or m < 256:
                            model(impl, slots)
                        else:
                            c.call(lib, "bc_moe_model_begin", 4, dx, di, w1, s1, da, m, topk, n, k, 16.)
                            for lo, hi in ((0, 64), (64, 192), (192, k)):
                                c.call(lib, "bc_moe_model_columns", 4, slots, da, dw, wp, sp,
                                       dy, m, topk, n, k, lo, hi)
                    c.compare(f"packed-slots-{label} m={m}", routed,
                              [(slots, (m * topk, k), np.float32), (dy, y.shape, y.dtype)])
                    if not verify and m >= 256:
                        # A split call uses a private activation layout. Check
                        # the full rows within each expert, then all the FP32
                        # partials and the final ordered reduction. CUDA atomics
                        # can assign a different order within an expert.
                        raw = gpu_download(da, act.shape, act.dtype).reshape(-1, n)

                        def grouped(impl, cuts=(0, 768, k)):
                            if impl is not lib:
                                routed(impl)
                                return
                            c.call(lib, "bc_moe_prefill_begin", 4, dx, di, w1, s1, da, m, topk, n, k, 16.)
                            for lo, hi in zip(cuts, cuts[1:]):
                                c.call(lib, "bc_moe_prefill_columns", 4, slots, da, dw, wp, sp,
                                       dy, m, topk, n, k, lo, hi)

                        c.compare(f"expert-order-{label} m={m}", grouped,
                                  [(slots, (m * topk, k), np.float32), (dy, y.shape, y.dtype)])
                        if m in (256, 511, 512, 513, 1023, 1024, 3071, 3072, 3073, 8193):
                            # Mix a 64-column tail with 128-column tiles
                            # starting at a nonzero weight and output offset.
                            c.compare(f"expert-slices-{label} m={m}",
                                      lambda impl: grouped(impl, (0, 64, 192, 704, 768, k)),
                                      [(slots, (m * topk, k), np.float32), (dy, y.shape, y.dtype)])
                        actual = gpu_download(da, act.shape, act.dtype).reshape(-1, n)
                        if m < 1024:
                            assert np.array_equal(raw, actual)
                        else:
                            check_grouped_rows(ids, raw, actual)
                        del raw, actual
                    for address in (arena, slots + size_bytes):
                        assert np.array_equal(gpu_download(address, guard.shape, guard.dtype), guard)
                assert lib.bc_free(c.allocs.pop()) == 0
            for _ in range(5):
                assert lib.bc_free(c.allocs.pop()) == 0
        c.release()


def sibling_indices(c, full):
    """Select the two final keys independently using a single-step reference."""
    lib.bc_sibling_indices.argtypes = lib.bc_indexer_topk.argtypes + [C.c_uint64] * 2
    for m in (1, 3, 4):
        lengths = [16384, 16385, 32768, 65537, 131072] if m == 1 else [
            31, 1024, 1024 + m, 2048, 2049, 2050, 2051, 2052, 3079, 16383]
        if full:
            lengths += [19001, 32769, 131071] if m == 1 else [4096, 8193, 16384, 65537]
        for length in lengths:
            # The one-row case represents the partition containing only
            # the alternate. In both layouts it skips the preceding key.
            for kind in ("random", "ties", "last"):
                keys = rng.integers(0, 256, (length, 132), dtype=np.uint8) & 0xfe
                keys[:, 128:].view(np.float32)[:] = 2**-7
                q = bfloat((m, 1024))
                kw = bfloat((m, 136))
                if kind == "ties":
                    keys[:] = keys[np.arange(length) % 5]
                elif kind == "last":
                    # A high final score forces the selected output to
                    # contain the remapped key even with 131,072 rows.
                    keys[:, :128] = 0
                    keys[-1, :128] = 0x38
                    q.fill(0x3f80)
                    kw.fill(0x3e00)

                dq, dw, dk = c.put(q), c.put(kw), c.put(keys)
                keys[-2] = keys[-1]
                last = c.put(keys)
                q8 = c.put(np.zeros((m, 1024), np.uint8))
                weights = c.put(np.zeros((m, 8), np.float32))
                scores = c.put(np.zeros((m, length), np.float32))
                out = c.put(np.full((m, 2048), -1, np.int32))
                cnt = c.put(np.zeros(m, np.int32))
                avail = m * 65536 * 4
                scratch = c.put(np.zeros(avail, np.uint8))
                c.call(lib, "bc_sibling_indices", dq, dw, dk, q8, weights, scores, out, cnt,
                       m, length - m, 136, 2048, scratch, avail)
                assert lib.bc_sync() == 0
                observed = gpu_download(out, (m, 2048), np.int32)
                counts = gpu_download(cnt, (m,), np.int32)
                for row in range(m):
                    alternate = row == m - 1
                    size = length - m + row + 1 - int(alternate)
                    n = min(size, 2048)
                    assert counts[row] == n
                    # Erase the result before reusing storage on the
                    # frozen library's independent stream.
                    assert lib.bc_zero(out, 2048 * 4) == lib.bc_sync() == 0
                    c.call(c.ref, "bc_indexer_topk", dq + row * 2048, dw + row * 272,
                           last if alternate else dk, q8, weights, scores, out, cnt,
                           1, size - 1, 136, 2048)
                    assert c.ref.bc_sync() == 0
                    assert gpu_download(cnt, (1,), np.int32)[0] == n
                    expected = gpu_download(out, (n,), np.int32)
                    if alternate:
                        expected[expected == size - 1] += 1
                        if kind == "last":
                            assert length - 1 in expected and length - 2 not in expected
                    actual = observed[row, :n]
                    np.testing.assert_array_equal(expected, actual)
                    c.gate("sibling-index", "i32", expected.tobytes(), actual.tobytes())
                c.results.append(f"sibling-index m={m} length={length} {kind}")
                c.release()


def indexer(c, full):
    sibling_indices(c, full)
    lib.bc_indexer_workspace.argtypes = lib.bc_indexer_topk.argtypes + [C.c_uint64]*2
    lib.bc_indexer_routes.argtypes = lib.bc_indexer_workspace.argtypes
    # The reference fills scores for the full rectangle including future keys.
    shapes = [(m, 2049, "random") for m in MATRIX]
    shapes += [(m, length, kind)
               for m in (1, 4) for length in (1, 2047, 2048, 2049, 4095, 8193, 32769, 131072)
               if m <= length for kind in ("ties", "random", "zeros")]
    if full:
        shapes += [(m, l, "random") for m, l in [(32, 8192), (1024, 8192), (257, 32768), (128, 131072)]]
        # Cross the long-prefill dispatch boundary. The constructed
        # cases leave just under, exactly and just over the capacity of
        # the compact row. Include a tie at index 2048 and verify the
        # selected IDs, their order, the scores and every causal count.
        shapes += [(m, length, kind) for m in (127, 128, 129)
                   for length in (6655, 6656, 6657, 16383, 16384, 16385)
                   for kind in ("ties", "random", "zeros", "cut")]
        shapes += [(257, 65537, "cut"), (129, 131071, "ties")]
        shapes += [(m, l, t) for m in (2, 3, 7, 8, 9) for l in (16383, 16384, 65537, 131071)
                   for t in ("ties", "random", "zeros")]
        shapes += [(129, 16385, t) for t in
                   ("one_more", "half", "one_less", "extreme", "nonfinite", "invalid_scale", "tail")]
    for m, length, kind in shapes:
        q = bfloat((m, 8, 128))
        kw = bfloat((m, 136))
        k = rng.integers(0, 255, (length, 132), dtype=np.uint8) & 0xfe
        k[:, 128:].view(np.float32)[:] = 2**-6
        if kind == "zeros":
            k[:, :128] = 0
        if kind == "ties":
            k[:] = k[np.arange(length) % 7]
        if kind == "nonfinite":
            k[::503, 5] = 0x7f
            k[1::587, 51] = 0xff
            kw[::4, 129] = 0x7f80
            q[::7, 3, 33] = 0x7fc1
        if kind == "invalid_scale":
            scale = k[:, 128:].view(np.float32)
            scale[::7] *= -1
            scale[1::51] = np.inf
            scale[2::51] = np.nan
            scale[3::51] = 0
        if kind == "extreme":
            k[:, :128] = np.resize(np.array([1, 2, 126, 254, 129, 130, 4, 5], np.uint8), (length, 128))
            k[:, 128:].view(np.float32)[::8] = 2**80
            kw[::5, 128:] = 0x7f7f  # maximum finite BF16
        if kind == "tail":
            k[:-2049, :128] = 0
        if kind in ("cut", "one_more", "half", "one_less"):
            # Constant queries. Row i sees (3200 - m//2 + i) high
            # keys, including the trailing causal keys, and zeroes.
            k[:, :128] = 0
            k[:, 128:].view(np.float32)[:] = 2**-7
            q[:] = f32_to_bf16_u16(np.ones(q.shape, np.float32))
            kw[:] = f32_to_bf16_u16(np.ones(kw.shape, np.float32) * (1/8))
            fixed = 3200 - m//2 - 1
            if kind != "cut":
                # Tight bounds for strong keys versus a zero background.
                # Cross the exact ID storage limit in the last causal row.
                delta = {"one_less": -1, "half": 0, "one_more": 1}[kind]
                fixed = length // 2 - m + delta
            k[:fixed, :128] = 0x38  # E4M3(1)
            k[-m:, :128] = 0x38

        outputs = []
        for shape, dtype in [((m, 1024), np.uint8), ((m, 8), np.float32),
                             ((m, length), np.float32), ((m, 2048), np.int32), ((m,), np.int32)]:
            arr = np.zeros(shape, dtype)
            outputs.append((c.put(arr), shape, arr.dtype))
        args = (c.put(q), c.put(kw), c.put(k), *(p for p, _, _ in outputs),
                m, length - m, 136, 2048)
        reps = 0
        if kind == "random" and length in (8192, 8193, 16384, 32768, 32769, 65537, 131072):
            reps = 8 if m > 4 else 60
        avail = min(m, 8) * 65536 * 4
        workspace = c.put(np.empty(avail, np.uint8))

        def run(impl):
            if impl is lib:
                c.call(impl, "bc_indexer_workspace", *args, workspace, avail)
            else:
                c.call(impl, "bc_indexer_topk", *args)

        c.compare(f"indexer m={m} len={length} {kind}", run, outputs, reps)
        if m >= 127 and length >= 6655:
            # The engine consumes prepared Q, effective weights, ordered
            # IDs and causal counts. Its scores are private transient data.
            # Keep the full rectangle comparison above for the public API.
            need = (((m + 15) // 16) * 2048 + ((length + 7) // 8) * 128 + m * 8 + length) * 16
            guard = 64
            arena = c.put(np.full(need + 2 * guard, 0xa5, np.uint8))
            variants = [(0, need)]
            if (m, length, kind) == (129, 16385, "random"):
                variants += [(0, need - 1), (1, need), (0, 0)]
            for skew, available in variants:
                def routes(impl):
                    if impl is lib:
                        c.call(impl, "bc_indexer_routes", *args, arena + guard + skew, available)
                    else:
                        c.call(impl, "bc_indexer_topk", *args)

                slow = m < 128 or length < 6656 or skew or available < need
                checked = outputs if slow else outputs[:2] + outputs[3:]
                c.compare(f"routes m={m} len={length} {kind} skew={skew} bytes={available}",
                          routes, checked, reps)
                for ptr in (arena, arena + need + guard):
                    assert (gpu_download(ptr, (guard,), np.uint8) == 0xa5).all()
        c.release()


def retry_blocks(c):
    """Exhaust the BF16 bit patterns, including signed zero, subnormals and NaNs."""
    lib.bc_retry_size.argtypes = [C.c_uint64]
    lib.bc_retry_size.restype = C.c_uint64
    assert all(lib.bc_retry_size(n) == 0 for n in (0, 1, 2**32))
    lib.bc_retry_code.argtypes = [C.c_uint64]*4 + [C.c_int32]
    bits = np.arange(65536, dtype=np.uint16)
    cases = [(bits, True)]
    # A block spanning two groups of projection channels. A band ending
    # four above the mean needs 70 literals here. The block must fit.
    channels = np.repeat([116, 118, 120, 121, 122, 123, 124, 125, 126, 127, 128, 131, 132],
                         [1, 1, 3, 3, 10, 17, 28, 42, 49, 27, 6, 63, 6]).astype(np.uint16)
    assert channels.size == 256
    cases.append(((channels << 7) | (bits[:256] & 127), True))
    cases.extend((bfloat((length,)), True) for length in (1, 3, 31, 32, 64, 127, 255, 257, 513, 1025))
    for n in (1, 46, 47, 48, 100):
        # A very distant pair of exponent values can put both outside
        # the selected band. Balance the literals around its center.
        exps = np.full(256, 127, np.uint16)
        exps[:n:2] = 1
        exps[1:n:2] = 253
        cases.append(((exps << 7) | (bits[:256] & 127), n <= 47))
    cases.append((bfloat(((5632 + 40*7080)*15,)), True))
    for index, (words, fits) in enumerate(cases):
        n = words.nbytes
        size = lib.bc_retry_size(n)
        assert size == ((n + 511) // 512) * 432
        src = c.put(words)
        storage = np.full(size + 32, 91, np.uint8)
        flag = np.full(6, 133, np.int32)
        packed, status = c.put(storage), c.put(flag)
        dest = np.full(len(words) + 16, 0xBAD0, np.uint16)
        out = c.put(dest)

        def check_status(success):
            assert lib.bc_sync() == 0
            v = gpu_download(status, flag.shape, flag.dtype)
            assert v.tolist() == [133, 133, 0 if success else 0x3f80, 0, 133, 133], (index, v)

        assert lib.bc_retry_code(src, packed + 1, n, status + 8, 0) != 0
        assert lib.bc_retry_code(src, packed + 16, n - 1, status + 8, 0) != 0
        c.call(lib, 'bc_retry_code', src, packed + 16, n, status + 8, 0)
        check_status(fits)
        saved = gpu_download(packed, storage.shape, storage.dtype)
        assert (saved[:16] == 91).all() and (saved[-16:] == 91).all()
        if fits:
            c.call(lib, 'bc_retry_code', out + 16, packed + 16, n, status + 8, 1)
            check_status(True)
            live = gpu_download(out, dest.shape, dest.dtype)
            assert (live[:8] == 0xBAD0).all() and (live[-8:] == 0xBAD0).all()
            assert np.array_equal(words, live[8:-8]), index
            c.gate('retry pack', 'f16', words.tobytes(), live[8:-8].tobytes())
        if index == 0:
            saved[16 + 256:16 + 384] = 255
            invalid = c.put(saved)
            c.call(lib, 'bc_retry_code', out + 16, invalid + 16, n, status + 8, 1)
            check_status(False)
        c.release()
    print("PASS", len(cases), "lossless retry records, 65536 BF16 encodings and invalid blocks")


def short_retries(c):
    """Rebuild a prompt and its opening marker, including both convolution histories."""
    lib.bc_tail_inputs.argtypes = [C.c_uint64] * 3 + [C.c_int32] * 4
    lib.bc_copy_d2d.argtypes = [C.c_uint64] * 3
    limit, dim, stride, heads = 14, 7040, 7680, 10
    gates = 40
    pitch = 2 * (dim + gates + 16)
    layer = (limit + 1) * pitch // 2
    for n in range(1, limit + 1):
        # Restore every possible interior cut and a separate marker.
        # The input includes signed zeros, subnormals and nonfinite rows.
        rows = bfloat((limit + 1, stride))
        db = bfloat((limit + 1, gates))
        rows[:, :8] = HAZARDS
        conv = bfloat((3, dim))
        state = rng.standard_normal((heads, 64, 128), dtype=np.float32)
        init, s0, w = map(c.put, (conv, state, bfloat((dim, 4))))
        a = c.put(rng.standard_normal(heads, dtype=np.float32))
        b = c.put(rng.standard_normal(heads, dtype=np.float32))
        q, d = map(c.put, (rows, db))
        tmp, dt = map(c.put, (np.zeros_like(rows), np.zeros_like(db)))
        out = c.put(np.zeros((limit, 640), np.uint16))
        h, s, mh, ms = map(c.put, (conv, state, conv, state))
        # Neighbors above and below the half-slot are live.
        buf = np.full(layer + 64, 0xBAD0, np.uint16)
        storage = c.put(buf)
        addr = storage + 64
        assert lib.bc_tail_inputs(addr, q, d, 0, stride, pitch, 0) != 0
        assert lib.bc_tail_inputs(addr, q, d, n, dim-2, pitch, 0) != 0
        assert lib.bc_tail_inputs(addr, q, d, n, stride, pitch - 64, 0) != 0
        for start, count in ((0, n), (n, limit + 1 - n)):
            c.call(lib, 'bc_tail_inputs', addr + start*pitch, q + start*stride*2, d + start*gates*2,
                   count, stride, pitch, 0)
        assert lib.bc_sync() == 0
        live = gpu_download(storage, buf.shape, buf.dtype)
        expected = buf.copy()
        data = expected[32:-32].reshape(limit + 1, -1)
        data[:, :dim] = rows[:, :dim]
        data[:, dim:dim+gates] = db
        assert np.array_equal(live, expected)

        def run(impl):
            c.call(impl, 'bc_copy_d2d', h, init, conv.nbytes)
            c.call(impl, 'bc_copy_d2d', s, s0, state.nbytes)
            for start, count, marker in ((0, n, 0), (n, 1, 1)):
                if impl is lib:
                    width = dim
                    c.call(impl, 'bc_tail_inputs', addr + start*pitch, tmp, dt, count, dim, pitch, 1)
                else:
                    width = stride
                    c.call(impl, 'bc_copy_d2d', tmp, q + start*stride*2, count*stride*2)
                    c.call(impl, 'bc_copy_d2d', dt, d + start*gates*2, count*gates*2)
                dh, ds = (mh, ms) if marker else (h, s)
                if marker:
                    c.call(impl, 'bc_copy_d2d', mh, h, conv.nbytes)
                    c.call(impl, 'bc_copy_d2d', ms, s, state.nbytes)
                c.call(impl, 'bc_gdp_conv1d_silu', tmp, w, dh, count, dim, width)
                c.call(impl, 'bc_gdp_delta_rule', tmp, dt, a, b, ds, out, count, heads,
                       width, gates, -20.0)

        c.compare(f"retry rows={n}", run,
                  [(p, v.shape, v.dtype) for p, v in ((h, conv), (s, state), (mh, conv), (ms, state))])
        c.release()


def recurrence(c, full):
    lib.bc_gdp_prefill.argtypes = [C.c_uint64] * 10 + [C.c_int32] * 3 + [C.c_float]
    lib.bc_gdp_prefill_cuts.argtypes = lib.bc_gdp_prefill.argtypes + [C.c_uint64, C.c_int32, C.c_int32]
    lib.bc_copy_d2d.argtypes = [C.c_uint64] * 3
    tile = 256
    # Exercise both buffers, including a partial write on either side.
    tails = [i*tile + d for i in (1, 2, 3) for d in (-2, -1, 0, 1, 2)]
    shapes = sorted(set(MATRIX).union(tails))
    for m, heads, weird in ([(m, 2, False) for m in shapes if m >= 3] +
                            [(m, 3, True) for m in (3, 32, 257)] +
                            ([(m, 10, False) for m in (8, 16, 32, 64, 128, 256, 1024, 4096, 16384)] if full else [])):
        dim, stride = heads * 704, heads * 768
        qkv = bfloat((m, stride))
        weights = bfloat((dim, 4))
        db = bfloat((m, heads * 4))
        conv = bfloat((3, dim))
        ssm = rng.normal(size=(heads, 64, 128)).astype(np.float32)
        a = rng.normal(size=heads).astype(np.float32)
        bias = rng.normal(size=heads).astype(np.float32)
        out = np.zeros((m, heads * 64), np.uint16)
        if weird:
            qkv[-1, :8] = HAZARDS
            qkv[1, 128:136] = HAZARDS
            db[0, -8:] = HAZARDS
            conv[0, -8:] = HAZARDS
        q, w, d, h, s, da, b = map(c.put, (qkv, weights, db, conv, ssm, a, bias))
        dq, dh, ds, dy = map(c.put, (qkv, conv, ssm, out))
        # BcDeltaInput is 128 Q, 384 K, 192 V and four gate floats.
        size = m * heads * 708 * 4
        tmp = c.put(np.zeros(size, dtype=np.uint8))

        def run(impl):
            # Reset all mutable inputs before each run, including timings.
            for dst, src, src_bytes in ((dq, q, qkv.nbytes), (dh, h, conv.nbytes), (ds, s, ssm.nbytes)):
                c.call(impl, 'bc_copy_d2d', dst, src, src_bytes)
            if impl is lib:
                c.call(impl, 'bc_gdp_prefill', dq, w, dh, d, da, b, ds, dy, tmp, size,
                       m, heads, stride, -20.0)
            else:
                c.call(impl, 'bc_gdp_conv1d_silu', dq, w, dh, m, dim, stride)
                c.call(impl, 'bc_gdp_delta_rule', dq, d, da, b, ds, dy, m, heads,
                       stride, heads * 4, -20.0)

        c.compare(f"gdp m={m} h={heads} special={weird}", run,
                  [(dh, conv.shape, conv.dtype), (ds, ssm.shape, ssm.dtype), (dy, out.shape, out.dtype)],
                  25 if heads == 10 else 0)
        # A checkpoint must reproduce all state even at rows 1 and 2,
        # before there are three new inputs to the convolution. Use a
        # nonzero layer and reverse the physical slot order.
        ends = sorted({i for i in [1, 2, 3, m-8, m-1, *tails, *range(256, m, 256)] if 0 < i < m})
        layer = 1
        n = len(ends)
        snaps = []
        for buf in (conv, ssm):
            shape = (n, 2, *buf.shape)
            snaps.append((c.put(np.zeros(shape, buf.dtype)), shape, buf.dtype))
        dests = [(end, snaps[0][0] + 2*(n-1-i)*conv.nbytes, snaps[1][0] + 2*(n-1-i)*ssm.nbytes)
                 for i, end in enumerate(ends)]
        meta = c.put(np.array(dests, dtype=np.uint64))

        def capture(impl):
            for dst, src, size_bytes in ((dq, q, qkv.nbytes), (dh, h, conv.nbytes), (ds, s, ssm.nbytes)):
                c.call(impl, "bc_copy_d2d", dst, src, size_bytes)
            if impl is lib:
                c.call(impl, "bc_gdp_prefill_cuts", dq, w, dh, d, da, b, ds, dy, tmp, size,
                       m, heads, stride, -20.0, meta, n, layer)
                return
            start = 0
            for end, hp, sp in dests + [(m, 0, 0)]:
                q0 = dq + 2 * start * stride
                c.call(impl, "bc_gdp_conv1d_silu", q0, w, dh, end-start, dim, stride)
                c.call(impl, "bc_gdp_delta_rule", q0, d + start*heads*8, da, b, ds,
                       dy + start*heads*128, end-start, heads, stride, heads*4, -20.0)
                if hp:
                    c.call(impl, "bc_copy_d2d", hp + layer*conv.nbytes, dh, conv.nbytes)
                    c.call(impl, "bc_copy_d2d", sp + layer*ssm.nbytes, ds, ssm.nbytes)
                start = end

        c.compare(f"gdp-cuts m={m} h={heads} special={weird}", capture,
                  [(dh, conv.shape, conv.dtype), (ds, ssm.shape, ssm.dtype), (dy, out.shape, out.dtype),
                   *snaps], 5 if heads == 10 else 0)
        c.release()


def selection(c, full):
    lib.bc_stream_handle.restype = C.c_uint64
    lib.bc_logit_scratch_bytes.restype = C.c_uint64
    lib.bc_fabric_greedy.argtypes = [C.c_uint64] * 2 + [C.c_int32] * 3 + [C.c_void_p] * 2 + [C.c_uint64]
    lib.bc_fabric_top_two.argtypes = lib.bc_fabric_greedy.argtypes[:-1] + [C.c_void_p, C.c_uint64]
    # Include ties within and across warps, negative zero, NaN, Inf and all invalid.
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 13, 32, 64):
        for n in [*TAILS, 1024, 8193, 65536]:
            offset = 65536
            logits = rng.normal(size=(m, n)).astype(np.float32)
            if n >= 3:
                logits[0, [n-2, n-1]] = 10
                logits[0, 0] = np.nan
            if m >= 3:
                logits[1] = np.nan
                logits[2] = -np.inf
            if m >= 5:
                logits[3, -1] = np.inf
                logits[4] = 0
            if m >= 7 and n >= 513:
                logits[5, [2, 51, 512]] = 10
                logits[6, 511] = -0.0
            dx = c.put(logits)
            val, dest = c.put(np.zeros(m, np.float32)), c.put(np.zeros(m, np.int32))
            # Upload and reference use different non-blocking streams.
            # Fence the candidate's zero-fill before the reference writes.
            assert lib.bc_sync() == 0
            c.call(c.ref, 'bc_argmax_local_f32', dx, m, n, offset, val, dest)
            assert c.ref.bc_sync() == 0
            expected = gpu_download(dest, (m,), np.int32)
            ids, gaps = np.empty(m, np.int32), np.empty(m, np.float32)
            tmp = c.put(np.zeros(lib.bc_logit_scratch_bytes(m), np.uint8))
            c.call(lib, 'bc_fabric_greedy', dx, tmp, m, n, offset, ids.ctypes.data,
                   gaps.ctypes.data, lib.bc_stream_handle())
            np.testing.assert_array_equal(ids, expected)
            c.gate("greedy", "i32", expected.tobytes(), ids.tobytes())
            values = np.where(np.isnan(logits), -np.inf, logits)
            np.testing.assert_array_equal(ids, offset + np.argmax(values, axis=1))
            scores = np.partition(values, -2, axis=1)[:, -2:] if n >= 2 else np.column_stack(
                (np.full(m, -np.inf, np.float32), values))
            with np.errstate(invalid="ignore"):
                np.testing.assert_array_equal(gaps, scores[:, 1] - scores[:, 0])
            others = np.empty(m, np.int32)
            top, margins = np.empty_like(ids), np.empty_like(gaps)
            c.call(lib, "bc_fabric_top_two", dx, tmp, m, n, offset, top.ctypes.data,
                   margins.ctypes.data, others.ctypes.data, lib.bc_stream_handle())
            np.testing.assert_array_equal(top, ids)
            np.testing.assert_array_equal(margins, gaps)
            values[np.arange(m), ids - offset] = -np.inf
            runner = np.argmax(values, axis=1)
            target = np.where(np.isfinite(values[np.arange(m), runner]), offset + runner, -1)
            np.testing.assert_array_equal(others, target)
            c.gate("runner", "i32", target.astype(np.int32).tobytes(), others.tobytes())
            c.results.append(f"greedy m={m} vocab={n}")
            c.release()


def verification(c, full):
    # A long speculative window must use the one-token decode math, even
    # when its shape alone would previously have selected prefill attention.
    lib.bc_sparse_mqa_fp8_target.argtypes = lib.bc_sparse_mqa_fp8_fwd.argtypes + [C.c_int32]
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 24, 31, 32, 33, 47, 56, 63, 64):
        for length in (1, 17, 999, 1024, 1032, 2048):
            heads, limit, stride = 8, 2048, 2560
            kv = rng.integers(0, 255, (length, 528), dtype=np.uint8) & 0xfe
            kv[:, 512:].view(np.float32)[:] = 0.03125
            q = c.put(bfloat((m, stride)))
            keys = c.put(kv)
            top = c.put(np.tile(np.arange(limit, dtype=np.int32), (m, 1)))
            valid = c.put(np.maximum(1, np.arange(length-m+1, length+1, dtype=np.int32)))
            shapes = [((m, heads, 8, 256), np.float32), ((m, heads, 8), np.float32),
                      ((m, heads, 256), np.uint16)]
            out = [(c.put(np.zeros(sh, ty)), sh, ty) for sh, ty in shapes]
            mid, lse, y = [a[0] for a in out]

            def run(impl):
                if impl is lib:
                    c.call(impl, "bc_sparse_mqa_fp8_target", q, keys, top, valid, mid, lse, y,
                           m, heads, stride, limit, length, 1)
                else:
                    for i in range(m):
                        c.call(impl, "bc_sparse_mqa_fp8_fwd", q + 2*i*stride, keys, top + i*limit*4,
                               valid + i*4, mid + i*heads*8*256*4, lse + i*heads*8*4, y + i*heads*256*2,
                               1, heads, stride, limit, length)
            c.compare(f"verify m={m} len={length}", run, out)
            c.release()


def verify_batches(c, full):
    # Compare every element to independent single-token evaluation. In
    # particular, m > 8 may *not* use a prefill MMA just because it fits.
    lib.bc_verify_rows.argtypes = [C.c_int32]
    c.call(lib, "bc_verify_rows", 1)
    try:
        experts(c, full, verify=True)
        shapes = [(m, n, 256) for m in range(9, 65) for n in (40, 65, 128)]
        shapes += [(m, 136, 257) for m in (9, 16, 23, 32, 33, 63, 64)]
        # Every possible tail, including a final partial four-channel block.
        shapes += [(m, n, 272) for m in range(9, 25) for n in (1026, 1028)]
        shapes += [(m, n, k) for m in (16, 24, 31, 48, 64)
                   for n, k in ((1022, 272), (1024, 256), (1025, 272), (1024, 257))]
        if full:
            shapes += [(m, n, k) for m in (9, 16, 23, 32, 33, 63, 64)
                       for n, k in ((7680, 5632), (5632, 640), (128, 5632))]
        for m, n, k in shapes:
            x = bfloat((m, k))
            x[8, :8] = HAZARDS
            for fp8 in (False, True):
                if fp8:
                    w = rng.integers(0, 256, (n, k), dtype=np.uint8) & 0xfe
                    sc = c.put(rng.random(n, dtype=np.float32))
                else:
                    w, sc = bfloat((n, k)), 0
                dx, dw = c.put(x), c.put(w)
                # As in tails(), only the old aligned-load reference needs
                # zeros to complete the last vector. Test the real stride on lib.
                vector = 16 if fp8 else 8
                width = (k + vector - 1) // vector * vector
                px, pw = dx, dw
                if width != k:
                    pad = [(0, 0), (0, width-k)]
                    px, pw = c.put(np.pad(x, pad)), c.put(np.pad(w, pad))
                names = ["bc_linear", "bc_linear_f32", "bc_linear_clamped_relu2"]
                for fn in names[:1] if n * k > 1000000 else names:
                    out = np.zeros((m, n), np.float32 if "f32" in fn else np.uint16)
                    dy = c.put(out)
                    extra = [16.] if "relu" in fn else []

                    def run(impl):
                        if impl is lib:
                            c.call(impl, fn, dx, dw, sc, dy, m, n, k, *extra)
                        else:
                            for i in range(m):
                                c.call(impl, fn, px + 2*i*width, pw, sc, dy + i*n*out.itemsize,
                                       1, n, width, *extra)

                    c.compare(f"verify-{fn} m={m} n={n} k={k} fp8={int(fp8)}", run,
                              [(dy, out.shape, out.dtype)])
                c.release()
    finally:
        c.call(lib, "bc_verify_rows", 0)


def verify_snapshots(c, siblings=False):
    # Every proposed row can be the last accepted one. A match at the end
    # of a batch would miss a bad rollback to a partially accepted prefix.
    lib.bc_copy_d2d.argtypes = [C.c_uint64] * 3
    lib.bc_gdp_conv1d_silu_snap.argtypes = [C.c_uint64]*4 + [C.c_int32]*3
    lib.bc_gdp_delta_rule_snap.argtypes = [C.c_uint64]*7 + [C.c_int32]*4 + [C.c_float]
    lib.bc_gdp_siblings.argtypes = [C.c_uint64] * 10 + [C.c_int32] * 3 + [C.c_float]
    cases = ((2, 2), (7, 2), (9, 3), (16, 10), (24, 10), (32, 10), (41, 10), (63, 10), (64, 10))
    if siblings:
        cases = [(m, h) for m in (3, 4) for h in (1, 2, 10)]
    for m, heads in cases:
        dim, stride = heads * 704, heads * 768
        qkv, weights = bfloat((m, stride)), bfloat((dim, 4))
        decay, conv = bfloat((m, heads * 4)), bfloat((3, dim))
        ssm = rng.normal(size=(heads, 64, 128)).astype(np.float32)
        a, bias = rng.normal(size=(2, heads)).astype(np.float32)
        q, w, d, h, s, da, b = map(c.put, (qkv, weights, decay, conv, ssm, a, bias))
        dq, dh, ds = map(c.put, (qkv, conv, ssm))
        shapes = [((m, *conv.shape), np.uint16), ((m, *ssm.shape), np.float32),
                  ((m, heads * 64), np.uint16), (conv.shape, np.uint16), (ssm.shape, np.float32)]
        out = [(c.put(np.zeros(sh, ty)), sh, ty) for sh, ty in shapes[:3]]
        dc, dr, dy = [x[0] for x in out]
        out += [(dh, *shapes[3]), (ds, *shapes[4])]

        def run(impl):
            for dst, src, size in ((dq, q, qkv.nbytes), (dh, h, conv.nbytes), (ds, s, ssm.nbytes)):
                c.call(impl, "bc_copy_d2d", dst, src, size)
            if impl is lib and siblings:
                c.call(impl, "bc_gdp_siblings", dq, w, dh, dc, d, da, b, ds, dr, dy, m, heads, stride, -20.)
            elif impl is lib:
                c.call(impl, "bc_gdp_conv1d_silu_snap", dq, w, dh, dc, m, dim, stride)
                c.call(impl, "bc_gdp_delta_rule_snap", dq, d, da, b, ds, dr, dy,
                       m, heads, stride, heads*4, -20.)
            else:
                for i in range(m):
                    if siblings and i == m - 1:
                        # Restore the shared parent before the alternate.
                        c.call(impl, "bc_copy_d2d", dh, dc + (i - 2) * conv.nbytes, conv.nbytes)
                        c.call(impl, "bc_copy_d2d", ds, dr + (i - 2) * ssm.nbytes, ssm.nbytes)
                    row = dq + i*stride*2
                    c.call(impl, "bc_gdp_conv1d_silu", row, w, dh, 1, dim, stride)
                    c.call(impl, "bc_gdp_delta_rule", row, d + i*heads*8, da, b, ds,
                           dy + i*heads*128, 1, heads, stride, heads*4, -20.)
                    c.call(impl, "bc_copy_d2d", dc + i*conv.nbytes, dh, conv.nbytes)
                    c.call(impl, "bc_copy_d2d", dr + i*ssm.nbytes, ds, ssm.nbytes)

        label = "sibling-rollback" if siblings else "verify-rollback"
        c.compare(f"{label} m={m} heads={heads}", run, out)
        c.release()


def residual(c, full):
    u, i, f = C.c_uint64, C.c_int32, C.c_float
    lib.bc_wide_transition.argtypes = [u]*5 + [f] + [u]*6 + [f, i, i]
    lib.bc_copy_d2d.argtypes = [u]*3
    h = 5632
    for m in [1, 3, 8, 32, 128] + ([1024] if full else []):
        streams = bfloat((m, 3, h))
        streams[0, 1, :8] = HAZARDS
        init = c.put(streams)
        def logits():
            return c.put(rng.standard_normal(3).astype(np.float32))
        update, extra = c.put(bfloat((m, h))), c.put(bfloat((m, h)))
        write, ret = logits(), logits()
        s = c.put(np.empty_like(streams))
        read0, norm0, out0 = logits(), c.put(bfloat((h,))), c.put(np.zeros((m, h), np.uint16))
        read1, norm1, out1 = logits(), c.put(bfloat((h,))), c.put(np.zeros((m, h), np.uint16))
        for e in (0, extra):
            for o in (0, out1):
                def run(impl):
                    c.call(impl, "bc_copy_d2d", s, init, streams.nbytes)
                    if impl is lib:
                        c.call(impl, "bc_wide_transition", s, update, e, write, ret, 0.1,
                               read0, norm0, out0, read1, norm1, o, 1e-5, m, h)
                    else:
                        c.call(impl, "bc_wide_write", s, update, e, write, ret, 0.1, m, h)
                        c.call(impl, "bc_wide_read_rmsnorm", s, read0, norm0, 1e-5, m, h, out0)
                        if o:
                            c.call(impl, "bc_wide_read_rmsnorm", s, read1, norm1, 1e-5, m, h, out1)
                out = [(s, streams.shape, np.uint16), (out0, (m, h), np.uint16)]
                if o:
                    out.append((out1, (m, h), np.uint16))
                c.compare(f"wide m={m} extra={bool(e)} shortcut={bool(o)}", run, out, 20 if m >= 32 else 120)
        c.release()


def suffixes(c):
    """A cached partial batch must equal the same rows in a full cold prefill."""
    lib.bc_prefill_wide.argtypes = [C.c_int32]
    lib.bc_moe_mxfp4_forward.argtypes = [C.c_uint64] * 9 + [C.c_int32] * 4 + [C.c_float]
    size, ne, n, k, topk = 17, 23, 96, 160, 10
    x, w = c.put(bfloat((size, 256))), c.put(bfloat((128, 256)))
    y = c.put(np.zeros((size, 128), np.uint16))
    mqa = c.put(np.zeros((size, 8, 256), np.uint16))
    q = c.put(bfloat((size, 2560)))
    kv = rng.integers(0, 255, (2048, 528), dtype=np.uint8) & 0xfe
    kv[:, 512:].view(np.float32)[:] = 0.03125
    keys = c.put(kv)
    order = c.put(np.tile(np.arange(2048, dtype=np.int32), (size, 1)))
    counts = c.put(np.arange(2048-size+1, 2049, dtype=np.int32))
    latent = c.put(bfloat((size, k)))
    ids = c.put(rng.integers(0, ne, (size, topk), dtype=np.int32))
    wt = c.put(rng.random((size, topk), dtype=np.float32))
    act = c.put(np.zeros((size*topk, n), np.uint16))
    out = c.put(np.zeros((size, k), np.uint16))
    w1, w2 = [c.put(rng.integers(0, 256, sh, dtype=np.uint8))
              for sh in ((ne, n, k//2), (ne, k, n//2))]
    s1, s2 = [c.put(rng.integers(118, 124, sh, dtype=np.uint8))
              for sh in ((ne, n, k//32), (ne, k, n//32))]
    for m in range(1, 9):
        def run(impl):
            rows = m if impl is lib else size
            if impl is lib:
                c.call(impl, "bc_prefill_wide", 1)
            try:
                c.call(impl, "bc_linear", x, w, 0, y, rows, 128, 256)
                c.call(impl, "bc_sparse_mqa_fp8_fwd", q, keys, order, counts, 0, 0, mqa,
                       rows, 8, 2560, 2048, 2048)
                if impl is lib:
                    c.call(impl, "bc_moe_mxfp4_forward", latent, ids, wt, w1, s1, w2, s2, act,
                           out, rows, topk, n, k, 16.)
                else:
                    c.call(impl, "bc_moe_mxfp4_up", latent, ids, w1, s1, act, rows, topk, n, k, 16.)
                    c.call(impl, "bc_moe_mxfp4_down_accum", act, ids, wt, w2, s2, out,
                           rows, topk, k, n)
            finally:
                if impl is lib:
                    c.call(impl, "bc_prefill_wide", 0)
        c.compare(f"suffix m={m}", run, [(y, (m, 128), np.uint16), (mqa, (m, 8, 256), np.uint16),
                                         (act, (m*topk, n), np.uint16), (out, (m, k), np.uint16)])
    c.release()


def tails(c):
    # The reference performs aligned vector loads. Pad its rows to a whole
    # vector, leaving every valid multiply on the very same reduction lane.
    for m in (1, 2, 4, 7, 8):
        for k in TAILS:
            n = 33
            for fp8 in (False, True):
                v = 16 if fp8 else 8
                width = (k + v - 1) // v * v
                x = bfloat((m, k))
                if fp8:
                    w = rng.integers(0, 256, (n, k), dtype=np.uint8) & 0xfe
                    scale = c.put(rng.random(n, dtype=np.float32))
                else:
                    w = bfloat((n, k))
                    scale = 0
                dx, dw = c.put(x), c.put(w)
                pad = [(0, 0), (0, width-k)]
                px, pw = c.put(np.pad(x, pad)), c.put(np.pad(w, pad))
                for fn in ("bc_linear", "bc_linear_f32", "bc_linear_clamped_relu2"):
                    out = np.zeros((m, n), np.float32 if "f32" in fn else np.uint16)
                    dy = c.put(out)
                    def run(impl):
                        a, b, d = (dx, dw, k) if impl is lib else (px, pw, width)
                        c.call(impl, fn, a, b, scale, dy, m, n, d, *([16.] if "relu" in fn else []))
                    c.compare(f"tail-{fn} m={m} k={k} fp8={fp8}", run, [(dy, out.shape, out.dtype)])
                c.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--full", action="store_true", help="also use model-sized projection weights")
    parser.add_argument("--only", choices=["expert-rows", "planes", "dense", "shortcut", "experts", "attention", "indexer", "gdp", "greedy", "verify", "wide", "suffix", "tails"])
    args = parser.parse_args()
    check = Check(args.reference, args.time)
    if args.only in (None, "shortcut"):
        shortcut(check)
        decode_send(check)
    if args.only in (None, "attention"):
        attention(check, args.full)
    if args.only in (None, "planes"):
        planar_attention(check, args.full)
        fold_planes(check, args.full)
        latent_planes(check)
    if args.only in (None, "dense"):
        dense(check, args.full)
        short_projections(check, args.full)
    if args.only in (None, "experts"):
        experts(check, args.full)
    if args.only == "expert-rows" or (args.full and args.only in (None, "experts")):
        expert_rows(check)
    if args.only in (None, "indexer"):
        indexer(check, args.full)
    if args.only in (None, "gdp"):
        recurrence(check, args.full)
        retry_blocks(check)
        short_retries(check)
    if args.only in (None, "greedy"):
        selection(check, args.full)
    if args.only in (None, "verify"):
        verification(check, args.full)
        verify_batches(check, args.full)
        verify_snapshots(check)
        verify_snapshots(check, siblings=True)
    if args.only in (None, "wide"):
        residual(check, args.full)
    if args.only in (None, "suffix"):
        suffixes(check)
    if args.only in (None, "tails"):
        tails(check)
    print(f"PASS {len(check.results)} exact fixtures")
