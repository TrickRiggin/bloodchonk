#!/usr/bin/env python3
"""Four-process RDMA differential test. Run one rank per Spark, no NumPy required."""
import argparse
import ctypes as C
import math
from pathlib import Path
import random
import struct


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", (bits + 0x7fff + ((bits >> 16) & 1)) >> 16)


def pattern(seed, rank):
    rng = random.Random(seed)
    data = bytearray()
    gold = bytearray()
    # A prime period makes swapped quarters, stale halves and bad offsets visible.
    for i in range(4093):
        vals = [rng.randrange(-255, 256) * 2.0 ** rng.randrange(-12, 12) for _ in range(4)]
        if i % 11 == 0:
            # Rounding must be ((a+b)+c)+d. Pairwise or BF16 sums lose different terms.
            vals = [2.0**30, 1.0, -(2.0**30), 3.0]
        data += bf16(vals[rank])
        total = 0.0
        for x in vals:
            total = f32(total + x)
        gold += bf16(total)
    return bytes(data), bytes(gold)


def repeat(tile, n):
    k, rem = divmod(2*n, len(tile))
    return tile*k + tile[:rem]


def check_top_two(lib, ok, st, rank, m, errors):
    i = C.c_int32
    # Force rank ties, equal alternatives at different positions, and
    # invalid shards. IDs are global and the smaller ID wins a tie.
    vocab = 65536
    trials = [
        [(2, 9, 14), (1, 8192, 14), (0, 31, 13)],
        [(3, 82, 9), (3, 8192 + 82, 9), (3, 16384 + 82, 9)],
        [(1, 127, 9), (2, 31, 6), (0, 255, 6)],
        [(2, 3, 0), (0, 5, -0.0), (1, 77, float("nan"))],
        [(3, 65535, -4), (0, 8192, -6), (0, 0, float("nan"))],
        [(0, 1, 8), (0, 2, float("nan"))],
        [(3, 989, float("inf")), (3, 65, 3), (1, 78, 3)],
        [],
    ]
    # Use different winners even when successive rows share the same
    # distribution. A stale slot or row mix-up must be observable.
    trials = [[(source, (col + 7919 * row) % vocab, value)
               for source, col, value in trials[row % len(trials)]]
              for row in range(m)]
    scores = (C.c_float * (m * vocab))()
    for row, trial in enumerate(trials):
        values = bytearray(struct.pack("<f", float("-inf")) * vocab)
        for source, col, value in trial:
            if source == rank:
                struct.pack_into("<f", values, 4 * col, value)
        C.memmove(C.addressof(scores) + row * 4 * vocab, bytes(values), len(values))
    d = lib.bc_alloc(C.sizeof(scores))
    work = lib.bc_alloc(lib.bc_logit_scratch_bytes(m))
    assert d and work
    ok(lib.bc_upload_u8, d, scores, C.sizeof(scores))
    first, second, gaps = (i * m)(), (i * m)(), (C.c_float * m)()
    ok(lib.bc_fabric_top_two, d, work, m, vocab, rank * vocab, first, gaps, second, st)
    for row, trial in enumerate(trials):
        picks = sorted((-v, r * vocab + j) for r, j, v in trial if not math.isnan(v))
        winner = picks[0][1] if picks else 0
        runner = picks[1][1] if len(picks) > 1 else -1
        margin = (picks[1][0] - picks[0][0] if len(picks) > 1
                  else math.inf if picks else math.nan)
        if first[row] != winner or second[row] != runner or not (
                gaps[row] == margin or (math.isnan(gaps[row]) and math.isnan(margin))):
            errors.append(("top two", m, row, first[row], second[row], gaps[row]))
    ok(lib.bc_free, d)
    ok(lib.bc_free, work)


def run(rank, master, port):
    lib = C.CDLL(str(Path(__file__).resolve().parents[1] / "cuda/build/libbloodchonk_cuda.so"))
    u, i, p = C.c_uint64, C.c_int32, C.c_void_p
    for name, args in {
        "logit_scratch_bytes": [i], "fabric_top_two": [u, u, i, i, i, p, p, p, u],
        "init": [i], "fabric_init": [i, i, C.c_char_p, i], "fabric_close": [],
        "alloc": [u], "free": [u], "upload_u8": [u, p, u], "download_u8": [p, u, u],
        "fabric_allreduce_bf16": [u, u, u], "fabric_allreduce2_bf16": [u, u, u, u, u],
        "fabric_plane_stride": [], "fabric_finish_planes": [i, i, u],
        "fabric_begin_bf16": [u, u, u], "fabric_finish_bf16": [], "stream_handle": [],
        "sync": [], "fabric_barrier": [], "fabric_prefix_bytes": [u, u, u, i, u],
        "fabric_prefix_batch": [p, p, p, i, u],
        "fabric_gather_indices": [u, u, i, i, i, u],
        "fabric_routed_slot": [u, i, u], "fabric_reduce_pair": [u, u, u, i, u],
        "fabric_decode_slot": [i, u], "fabric_begin_decode": [u, u, i, i, u],
        "fabric_projection_slot": [i], "fabric_begin_projection": [u, u, i, u],
        "fabric_stage_indices": [u, i, i, u], "fabric_collect_indices": [u, i],
        "fabric_shortcut_slot": [i], "fabric_begin_shortcut": [u, i, u],
        "fabric_finish_shortcut": [u, u, i], "fabric_reduce_rows": [u, i, i, u],
        "fabric_rows_slot": [i], "fabric_prepare_rows": [u, i, u],
        "fabric_neighbor_rows": [u, i, u], "fabric_gather_rows": [u, i, u],
    }.items():
        fn = getattr(lib, "bc_" + name)
        fn.argtypes = args
        fn.restype = u if name in ("logit_scratch_bytes", "alloc", "stream_handle", "fabric_decode_slot", "fabric_routed_slot", "fabric_projection_slot", "fabric_shortcut_slot", "fabric_rows_slot", "fabric_neighbor_rows", "fabric_gather_rows", "fabric_finish_planes") else i

    def ok(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} rank {rank} error {rc}")

    ok(lib.bc_init, 0)
    st = lib.bc_stream_handle()
    ok(lib.bc_fabric_init, rank, 4, master.encode(), port)
    cases = [(n, 0, False) for n in (1, 17, 4097, 5632, 524287, 524288, 524289,
                                    720896, 5632*1024, 5632*2048, 5632*4096, 5632*16384)]
    cases += [(n, 0, True) for n in (5632, 5632*1024, 5632*4096, 5632*16384)]
    cases += [(5632*m, 1536*m, False) for m in (1, 7, 64, 128, 512, 2048, 4096, 16384)]
    cases += [(17, 31, False), (524289, 257, False), (524288, 128, False)]
    errors = []
    top_widths = (1, 2, 3, 4, 5, 8, 15, 16, 17, 32, 64)
    for m in top_widths:
        check_top_two(lib, ok, st, rank, m, errors)
    # Poison nonlocal quarters. Both a local full-copy fallback and a
    # swapped peer would now yield the wrong bytes. Check unaligned storage,
    # exact sizes, the inline and dual-rail thresholds, and both row types.
    chunks = (1, 33, 132, 255, 256, 257, 4095, 4096, 4097, 33*6865, 132*131072)
    for part in chunks:
        size = 4 * part
        gold = random.Random(part).randbytes(size)
        src = bytearray(b"\x19" * size)
        start = rank * part
        src[start:start+part] = gold[start:start+part]
        live = lib.bc_alloc(size)
        packed = lib.bc_alloc(part + 2)
        assert live and packed
        ok(lib.bc_upload_u8, live, bytes(src), size)
        ok(lib.bc_upload_u8, packed, b"\x75" * (part+2), part+2)
        assert lib.bc_fabric_prefix_bytes(packed + 1, live, size - 1, 0, st) != 0
        ok(lib.bc_fabric_prefix_bytes, packed + 1, live, size, 0, st)
        tiny = C.create_string_buffer(part + 2)
        ok(lib.bc_download_u8, tiny, packed, part + 2)
        if tiny.raw != b"u" + gold[start:start+part] + b"u":
            errors.append(("packed quarter", part))
        ok(lib.bc_upload_u8, live, b"\xA5" * size, size)
        ok(lib.bc_fabric_prefix_bytes, packed + 1, live, size, 1, st)
        out = C.create_string_buffer(size)
        ok(lib.bc_download_u8, out, live, size)
        if out.raw != gold:
            errors.append(("gathered quarters", part))
        ok(lib.bc_free, live)
        ok(lib.bc_free, packed)
    # Both archive quarters (adjacent) and parked histories (disjoint)
    # can start at odd bytes. Poison gaps, including both outer guards.
    for count, mtp, gap in ((1, False, 0), (94, True, 7), (129, False, 0),
                            (1031, True, 0), (8221, False, 0), (16411, True, 3)):
        sizes = [x * count for _ in range(12) for x in (528, 132)]
        if mtp:
            sizes.extend(x * (count - 1) for x in (528, 132))
        n = len(sizes)
        live = lib.bc_alloc(sum(sizes) + n + 1)
        packed = lib.bc_alloc(sum(sizes) // 4 + n * gap + 2)
        assert live and packed

        def block(a, r):
            part = sizes[a] // 4
            # Offset-sensitive patterns for every array and rank.
            pattern = bytes((r + a * 7 + j * 13) % 251 for j in range(257))
            return (pattern * (part // len(pattern) + 1))[:part]

        src = (u * n)(*(packed + 1 + sum(sizes[:a]) // 4 + a * gap for a in range(n)))
        dst = (u * n)(*(live + 1 + sum(sizes[:a]) + a for a in range(n)))
        lens = (u * n)(*sizes)
        for a, size in enumerate(sizes):
            ok(lib.bc_upload_u8, src[a], block(a, rank), size // 4)
            ok(lib.bc_upload_u8, dst[a] - 1, b"!" * (size + 2), size + 2)
        lens[-1] -= 1
        assert lib.bc_fabric_prefix_batch(src, dst, lens, n, st) != 0
        lens[-1] += 1
        assert lib.bc_fabric_prefix_batch(src, dst, lens, n - 1, st) != 0
        ok(lib.bc_fabric_prefix_batch, src, dst, lens, n, st)
        for a, size in enumerate(sizes):
            out = C.create_string_buffer(size + 2)
            ok(lib.bc_download_u8, out, dst[a] - 1, size + 2)
            expected = b"!" + b"".join(block(a, r) for r in range(4)) + b"!"
            if out.raw != expected:
                errors.append(("prefix group", count, a))
        ok(lib.bc_free, live)
        ok(lib.bc_free, packed)
    # Decode may let a later operation read the rank planes directly.
    # Reject a different shape without consuming the pending exchange.
    stride = lib.bc_fabric_plane_stride()
    assert stride >= 32 * 5632
    plane_rows = (*range(1, 9), 9, 13, 16, 17, 31, 32)
    for case in range(4 * len(plane_rows)):
        m = plane_rows[(case // 2) % len(plane_rows)]
        h = 5632 if case % 2 else 1536
        n = m * h
        p = lib.bc_alloc(2*n)
        if not p:
            raise MemoryError(n)
        raw = repeat(pattern(271 + case, rank)[0], n)
        ok(lib.bc_upload_u8, p, raw, 2*n)
        ok(lib.bc_fabric_begin_bf16, p, n, st)
        assert not lib.bc_fabric_finish_planes(0, h, st)
        assert not lib.bc_fabric_finish_planes(m + 1, h, st)
        assert not lib.bc_fabric_finish_planes(m, h, st + 8)
        base = lib.bc_fabric_finish_planes(m, h, st)
        assert base and not lib.bc_fabric_finish_planes(m, h, st)
        for r in range(4):
            out = C.create_string_buffer(2*n)
            ok(lib.bc_download_u8, out, base + 2*stride*r, 2*n)
            if out.raw != repeat(pattern(271 + case, r)[0], n):
                errors.append(("borrowed rank plane", case, r))
        ok(lib.bc_free, p)
    for case, (na, nb, overlap) in enumerate(cases):
        buffers = []
        for k, n in enumerate((na, nb)):
            if not n:
                continue
            data, gold = pattern(case*2 + k, rank)
            ptr = lib.bc_alloc(2*n)
            if not ptr:
                raise MemoryError(n)
            ok(lib.bc_upload_u8, ptr, repeat(data, n), 2*n)
            buffers.append((ptr, n, gold))
        a = buffers[0][0]
        if overlap:
            ok(lib.bc_fabric_begin_bf16, a, na, st)
            ok(lib.bc_fabric_finish_bf16)
        elif nb:
            ok(lib.bc_fabric_allreduce2_bf16, a, na, buffers[1][0], nb, st)
        else:
            ok(lib.bc_fabric_allreduce_bf16, a, na, st)
        ok(lib.bc_sync)
        for k, (ptr, n, gold) in enumerate(buffers):
            out = C.create_string_buffer(2*n)
            ok(lib.bc_download_u8, out, ptr, 2*n)
            if out.raw != repeat(gold, n):
                errors.append((case, k, n))
            ok(lib.bc_free, ptr)
    # Each rank owns only its query slice. Verify the exchange on uneven
    # partitions, ranks with no rows, and a partly filled attention window.
    widths = [2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 31, 32, 33, 64, 257, 1024, 4096, 8191, 16384]
    topk = 2048
    for m in widths:
        begin, end = m * rank // 4, m * (rank + 1) // 4
        pos0 = 2045 if m > 32 else 131072 - m
        row = 4 * topk
        expected = b"".join(struct.pack("<I", 131 * k + 17) * topk for k in range(m))
        local = bytearray([255]) * len(expected)
        local[begin * row:end * row] = expected[begin * row:end * row]
        counts = b"".join(struct.pack("<I", min(topk, pos0 + k + 1)) for k in range(m))
        ids, valid = lib.bc_alloc(len(expected)), lib.bc_alloc(len(counts))
        if not ids or not valid:
            raise MemoryError(m)
        ok(lib.bc_upload_u8, ids, bytes(local), len(local))
        ok(lib.bc_upload_u8, valid, bytes(len(counts)), len(counts))
        if m >= 256:
            ok(lib.bc_fabric_stage_indices, ids, m, topk, st)
            ok(lib.bc_fabric_collect_indices, valid, pos0)
        else:
            ok(lib.bc_fabric_gather_indices, ids, valid, m, topk, pos0, st)
        for ptr, gold in ((ids, expected), (valid, counts)):
            out = C.create_string_buffer(len(gold))
            ok(lib.bc_download_u8, out, ptr, len(gold))
            if out.raw != gold:
                errors.append(("indices" if ptr == ids else "counts", m))
            ok(lib.bc_free, ptr)
    # Every quarter has different bytes. Verify the two output strides
    # and all row boundaries, including rapid reuse of both exchange slots.
    for m, by_rows in [(m, 0) for m in widths] + [(m, 1) for m in (4, 252, 512, 2052, 4096, 16384)]:
        rows = []
        inputs = []
        dest = []
        for seed, n in enumerate((512, 768)):
            pattern_bytes = random.Random(811 + seed).randbytes(4093)
            whole = repeat(pattern_bytes, m * 4 * n // 2)
            rows.append(whole)
            if by_rows:
                inputs.append(whole[rank*m*n:(rank+1)*m*n])
            else:
                inputs.append(b"".join(whole[t:t+n] for t in range(rank*n, len(whole), 4*n)))
            ptr = lib.bc_alloc(len(whole))
            if not ptr:
                raise MemoryError(m)
            dest.append(ptr)
        raw = b"".join(inputs)
        slot = lib.bc_fabric_shortcut_slot(m)
        assert slot
        ok(lib.bc_upload_u8, slot, raw, len(raw))
        ok(lib.bc_fabric_begin_shortcut, slot, m, st)
        ok(lib.bc_fabric_finish_shortcut, *dest, by_rows)
        for ptr, whole in zip(dest, rows):
            out = C.create_string_buffer(len(whole))
            ok(lib.bc_download_u8, out, ptr, len(whole))
            if out.raw != whole:
                errors.append(("shortcut", m))
            ok(lib.bc_free, ptr)
    # Keep only this rank's rows. Read back the quarter immediately, then
    # reassemble it directly in the fifth slot and verify every byte.
    data = [pattern(442+k, rank) for k in range(2)]
    row_cases = [(m, pair) for m in (4, 12, 252, 512, 516, 776, 1024, 2048, 2052, 4096, 16384)
                 for pair in (False, True)]
    assert not lib.bc_fabric_rows_slot(513)
    for m, pair in row_cases:
        ptrs = []
        gold = []
        for k, cols in enumerate((5632, 1536) if pair else (5632,)):
            n = m * cols
            ptr = lib.bc_alloc(n*2)
            if not ptr:
                raise MemoryError(n)
            ptrs.append(ptr)
            gold.append(repeat(data[k][1], n))
            ok(lib.bc_upload_u8, ptr, repeat(data[k][0], n), n*2)
        for k in reversed(range(len(ptrs))):
            ptr, cols = ptrs[k], (5632, 1536)[k]
            ok(lib.bc_fabric_begin_bf16, ptr, m*cols, st)
            ok(lib.bc_fabric_reduce_rows, ptr, cols, m, st)
        ok(lib.bc_sync)
        for k, ptr in enumerate(ptrs):
            chunk = len(gold[k])//4
            out = C.create_string_buffer(chunk)
            ok(lib.bc_download_u8, out, ptr, chunk)
            if out.raw != gold[k][rank*chunk:(rank+1)*chunk]:
                errors.append(("reduced rows", m, pair, k))
            ok(lib.bc_free, ptr)
        chunk = len(gold[0])//4
        slot = lib.bc_fabric_rows_slot(m)
        assert slot
        ok(lib.bc_upload_u8, slot, gold[0][rank*chunk:(rank+1)*chunk], chunk)
        if pair:
            assert not lib.bc_fabric_neighbor_rows(slot, m, st)
            ok(lib.bc_fabric_prepare_rows, slot, m, st)
            assert lib.bc_fabric_prepare_rows(slot, m, st) != 0
            # Fill the *next* two projections before the first exchange
            # finishes. Neither exchange may overwrite the other.
            future = lib.bc_fabric_shortcut_slot(m)
            assert future and future != slot
            output = [repeat(random.Random(m+n).randbytes(4093), 2*m*n) for n in (512, 768)]
            raw = b"".join(v[rank*len(v)//4:(rank+1)*len(v)//4] for v in output)
            ok(lib.bc_upload_u8, future, raw, len(raw))
            # A wrong size must leave the right exchange intact, even
            # on rank zero where the row pointer is independent of m.
            assert not lib.bc_fabric_gather_rows(slot, m + 4, st)
            assert not lib.bc_fabric_neighbor_rows(slot, m + 4, st)
            neighbors = lib.bc_fabric_neighbor_rows(slot, m, st)
            assert neighbors and neighbors + rank * chunk == slot
            assert not lib.bc_fabric_neighbor_rows(slot, m, st)
            for peer in ((rank + 1) % 4, (rank - 1) % 4):
                stage = C.create_string_buffer(chunk)
                ok(lib.bc_download_u8, stage, neighbors + peer * chunk, chunk)
                if stage.raw != gold[0][peer * chunk:(peer + 1) * chunk]:
                    errors.append(("early neighbor", m, peer))
        combined = lib.bc_fabric_gather_rows(slot, m, st)
        assert combined and combined + rank*chunk == slot
        out = C.create_string_buffer(chunk*4)
        ok(lib.bc_download_u8, out, combined, chunk*4)
        if out.raw != gold[0]:
            errors.append(("gather rows", m, pair))
        if pair:
            assert lib.bc_fabric_shortcut_slot(m) == future
            dest = [lib.bc_alloc(len(whole)) for whole in output]
            assert all(dest)
            ok(lib.bc_fabric_begin_shortcut, future, m, st)
            ok(lib.bc_fabric_finish_shortcut, *dest, 1)
            for ptr, whole in zip(dest, output):
                out = C.create_string_buffer(len(whole))
                ok(lib.bc_download_u8, out, ptr, len(whole))
                if out.raw != whole:
                    errors.append(("overlapped shortcut", m))
                ok(lib.bc_free, ptr)
    # Pipeline the same three full-matrix reductions as a decode block.
    # The next input is ready before the previous output is consumed.
    slot_rows = (*range(1, 9), 9, 13, 16, 17, 31, 32)
    for m in slot_rows:
        stash = []
        prev = 0
        shortcut = lib.bc_fabric_shortcut_slot(m)
        outputs = [lib.bc_alloc(m * cols * 4) for cols in (512, 768)]
        assert shortcut and all(outputs)
        size = m * (128 * 4 + 384 * 2)
        ok(lib.bc_upload_u8, shortcut, bytes(size), size)
        ok(lib.bc_fabric_begin_shortcut, shortcut, m, st)
        for j, cols in enumerate((5632, 1536, 5632)):
            slot = lib.bc_fabric_decode_slot(m, st)
            assert slot and slot != (prev or shortcut)
            assert not lib.bc_fabric_decode_slot(m % 8 + 1, st)
            assert not lib.bc_fabric_decode_slot(m, st + 1)
            data, spec = pattern(1000 + 10*m + j, rank)
            dst = lib.bc_alloc(2*m*cols)
            assert dst
            stash.append((dst, repeat(spec, m*cols)))
            ok(lib.bc_upload_u8, slot, repeat(data, m*cols), 2*m*cols)
            assert lib.bc_fabric_begin_decode(slot, dst, m, cols, st) != 0
            if prev:
                ok(lib.bc_fabric_finish_bf16)
            else:
                ok(lib.bc_fabric_finish_shortcut, *outputs, 0)
            for origin, target, width in ((slot+16, dst, cols), (slot, slot, cols),
                                          (slot, slot+16, cols), (slot, dst, cols+1)):
                assert lib.bc_fabric_begin_decode(origin, target, m, width, st) != 0
            ok(lib.bc_fabric_begin_decode, slot, dst, m, cols, st)
            prev = slot
        ok(lib.bc_fabric_finish_bf16)
        for dst, answer in stash:
            out = C.create_string_buffer(len(answer))
            ok(lib.bc_download_u8, out, dst, len(answer))
            if out.raw != answer:
                errors.append(("decode reduction", m))
            ok(lib.bc_free, dst)
        for ptr in outputs:
            ok(lib.bc_free, ptr)
    for bad in (0, 33):
        assert not lib.bc_fabric_decode_slot(bad, st)
    # A projection can write to the next arena while a shortcut is
    # pending. Test both addresses and all residues of m modulo four.
    direct = [256, 257, 258, 259, 1024, 4093, 16383, 16384]
    data, spec = pattern(918, rank)
    for m in direct:
        elems = m * 5632
        padded = ((m + 3) // 4) * 4 * 5632 * 2
        padding = padded - 2 * elems
        size = padded // 4
        dst = lib.bc_alloc(size)
        shortcut = lib.bc_fabric_shortcut_slot(4)
        outputs = [lib.bc_alloc(4 * cols * 4) for cols in (512, 768)]
        assert dst and shortcut and all(outputs)
        ok(lib.bc_upload_u8, shortcut, bytes(4 * (128 * 4 + 384 * 2)), 4 * (128 * 4 + 384 * 2))
        ok(lib.bc_fabric_begin_shortcut, shortcut, 4, st)
        slot = lib.bc_fabric_projection_slot(m)
        assert slot and slot != shortcut
        packed = repeat(data, elems) + b"\xff" * padding
        assert len(packed) == padded
        ok(lib.bc_upload_u8, slot, packed, padded)
        assert lib.bc_fabric_begin_projection(slot, dst, m, st) != 0
        ok(lib.bc_fabric_finish_shortcut, *outputs, 1)
        assert lib.bc_fabric_begin_projection(shortcut, dst, m, st) != 0
        ok(lib.bc_fabric_begin_projection, slot, dst, m, st)
        assert not lib.bc_fabric_projection_slot(m)
        ok(lib.bc_fabric_reduce_rows, dst, 5632, (m + 3) // 4 * 4, st)
        out = C.create_string_buffer(size)
        ok(lib.bc_download_u8, out, dst, size)
        gold = repeat(spec, elems) + bytes(padding)
        assert len(gold) == padded
        if out.raw != gold[rank*size:(rank+1)*size]:
            errors.append(("direct row projection", m))
        for ptr in (dst, *outputs):
            ok(lib.bc_free, ptr)
    # Finish both matrices together. A stale latent arena, stale padding,
    # swapped rows or a change in FP32 summation order must be visible.
    routed_data, routed_spec = pattern(919, rank)
    for m in direct:
        padded = (m + 3) // 4 * 4
        a, b = (lib.bc_alloc(padded * cols // 2) for cols in (5632, 1536))
        assert a and b
        assert not lib.bc_fabric_routed_slot(a, m, st)
        shared = lib.bc_fabric_projection_slot(m)
        assert shared
        size = 2 * padded * 5632
        ok(lib.bc_upload_u8, shared, repeat(data, m * 5632) + b"\xff" * ((padded-m) * 11264), size)
        ok(lib.bc_fabric_begin_projection, shared, a, m, st)
        assert not lib.bc_fabric_routed_slot(b, m, st)
        assert not lib.bc_fabric_routed_slot(a, m - 1, st)
        assert not lib.bc_fabric_routed_slot(a, m, st + 1)
        routed = lib.bc_fabric_routed_slot(a, m, st)
        assert routed and routed != shared
        size = 2 * padded * 1536
        ok(lib.bc_upload_u8, routed, repeat(routed_data, m * 1536) + b"\xff" * ((padded-m) * 3072), size)
        for wrong in [(a, shared, b, m, st), (a, routed, a, m, st),
                      (b, routed, a, m, st), (a, routed, b, m - 1, st)]:
            assert lib.bc_fabric_reduce_pair(*wrong) != 0
        ok(lib.bc_fabric_reduce_pair, a, routed, b, m, st)
        assert lib.bc_fabric_reduce_pair(a, routed, b, m, st) != 0
        for ptr, cols, tile in ((a, 5632, spec), (b, 1536, routed_spec)):
            size = padded * cols // 2
            out = C.create_string_buffer(size)
            ok(lib.bc_download_u8, out, ptr, size)
            gold = repeat(tile, m * cols) + bytes(2 * (padded-m) * cols)
            if out.raw != gold[rank*size:(rank+1)*size]:
                errors.append(("paired row projection", m, cols))
            ok(lib.bc_free, ptr)
    ok(lib.bc_fabric_barrier)
    ok(lib.bc_fabric_close)
    if errors:
        raise AssertionError(f"rank {rank} collectives differ in {errors}")
    print(f"PASS rank {rank}, {sum(top_widths)} top-two rows, {len(cases)} exact reductions, {len(chunks)} compact histories, {len(widths)} index, {len(widths)+5+len(row_cases)//2} shortcut and {sum(1 + pair for _, pair in row_cases)} residual row reductions, {len(direct)} direct projections, {len(direct)} paired projections, {3*len(slot_rows)} pipelined reductions, {4*len(plane_rows)} borrowed rank planes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rank", type=int)
    cli.add_argument("master")
    cli.add_argument("port", type=int)
    run(**vars(cli.parse_args()))
