#!/usr/bin/env python3
"""Four-process RDMA differential test. Run one rank per Spark, no NumPy required."""
import argparse
import ctypes as C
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


def run(rank, master, port):
    lib = C.CDLL(str(Path(__file__).resolve().parents[1] / "cuda/build/libbloodchonk_cuda.so"))
    u, i, p = C.c_uint64, C.c_int32, C.c_void_p
    for name, args in {
        "init": [i], "fabric_init": [i, i, C.c_char_p, i], "fabric_close": [],
        "alloc": [u], "free": [u], "upload_u8": [u, p, u], "download_u8": [p, u, u],
        "fabric_allreduce_bf16": [u, u, u], "fabric_allreduce2_bf16": [u, u, u, u, u],
        "fabric_begin_bf16": [u, u, u], "fabric_finish_bf16": [], "stream_handle": [],
        "sync": [], "fabric_barrier": [],
        "fabric_gather_indices": [u, u, i, i, i, u],
        "fabric_shortcut_slot": [i], "fabric_begin_shortcut": [u, i, u],
        "fabric_finish_shortcut": [u, u],
    }.items():
        fn = getattr(lib, "bc_" + name)
        fn.argtypes = args
        fn.restype = u if name in ("alloc", "stream_handle", "fabric_shortcut_slot") else i

    def ok(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{fn.__name__} rank {rank} error {rc}")

    ok(lib.bc_init, 0)
    st = lib.bc_stream_handle()
    ok(lib.bc_fabric_init, rank, 4, master.encode(), port)
    cases = [(n, 0, False) for n in (1, 17, 4097, 5632, 524287, 524288, 524289,
                                    720896, 5632*1024, 5632*2048, 5632*4096)]
    cases += [(n, 0, True) for n in (5632, 5632*1024, 5632*4096)]
    cases += [(5632*m, 1536*m, False) for m in (1, 7, 64, 128, 512, 2048, 4096)]
    cases += [(17, 31, False), (524289, 257, False), (524288, 128, False)]
    errors = []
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
    widths = [2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 31, 32, 33, 64, 257, 1024, 4096]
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
        ok(lib.bc_fabric_gather_indices, ids, valid, m, topk, pos0, st)
        for ptr, gold in ((ids, expected), (valid, counts)):
            out = C.create_string_buffer(len(gold))
            ok(lib.bc_download_u8, out, ptr, len(gold))
            if out.raw != gold:
                errors.append(("indices" if ptr == ids else "counts", m))
            ok(lib.bc_free, ptr)
    # Every quarter has different bytes. Verify the two output strides
    # and all row boundaries, including rapid reuse of both exchange slots.
    for m in widths:
        rows = []
        inputs = []
        dest = []
        for seed, n in enumerate((512, 768)):
            pattern_bytes = random.Random(811 + seed).randbytes(4093)
            whole = repeat(pattern_bytes, m * 4 * n // 2)
            rows.append(whole)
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
        ok(lib.bc_fabric_finish_shortcut, *dest)
        for ptr, whole in zip(dest, rows):
            out = C.create_string_buffer(len(whole))
            ok(lib.bc_download_u8, out, ptr, len(whole))
            if out.raw != whole:
                errors.append(("shortcut", m))
            ok(lib.bc_free, ptr)
    ok(lib.bc_fabric_barrier)
    ok(lib.bc_fabric_close)
    if errors:
        raise AssertionError(f"rank {rank} collectives differ in {errors}")
    print(f"PASS rank {rank}, {len(cases)} exact reductions and {len(widths)} index and shortcut exchanges")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rank", type=int)
    cli.add_argument("master")
    cli.add_argument("port", type=int)
    run(**vars(cli.parse_args()))
