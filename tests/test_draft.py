#!/usr/bin/env python3
"""Independent integer draft-index reference plus exact comparison to the full FP8 head."""
import ctypes as C
import numpy as np

from test_kernels import bf16_u16_to_f32, f32_to_bf16_u16, gate_check, gpu_download, gpu_upload, lib

V, K, GROUPS, KEEP = 65536, 5632, 256, 4


def inputs():
    rng = np.random.default_rng(22352)
    yield np.zeros(K, np.float32)
    yield np.full(K, -0.0, np.float32)
    yield np.arange(K, dtype=np.float32) % 255 - 127
    for sparse in (1, 3, 31, 32, 511, 512, K):
        x = np.zeros(K, np.float32)
        x[rng.choice(K, sparse, replace=False)] = rng.normal(size=sparse)
        yield x
    # Last half warp, extreme dynamic ranges and an exact maximum tie.
    x = np.zeros(K, np.float32)
    x[-1], x[-513], x[0] = 2**80, -(2**80), 2**-80
    yield x
    yield np.full(K, np.float32(2.**-131))
    x = np.zeros(K, np.float32)
    x[[0, 1023, K-1]] = [np.nan, np.inf, -np.inf]
    yield x


def main():
    u, i = C.c_uint64, C.c_int32
    lib.bc_proposal_bytes.argtypes = [i, i]
    lib.bc_proposal_bytes.restype = u
    lib.bc_build_proposals.argtypes = [u, u, u]
    lib.bc_propose.argtypes = [u] * 6
    assert lib.bc_init(0) == 0
    assert lib.bc_proposal_bytes(V-1, K) == lib.bc_proposal_bytes(V, K+1) == 0
    size = lib.bc_proposal_bytes(V, K)
    assert size == V*(K//8 + 4)
    rng = np.random.default_rng(7758)
    # A prime-period matrix keeps the CPU oracle small while exercising
    # all group and word offsets, signs, subnormals and vocabulary rows.
    n = 2053
    w = rng.integers(0, 256, size=(n, K), dtype=np.uint8)
    w[(w & 127) == 127] = 0x7e
    w[0], w[1], w[2], w[3] = 0, 128, 126, 254
    rows = np.arange(V) % n
    scales = np.float32(rng.uniform(.0001, .1, size=V))
    ww, sc = gpu_upload(w[rows]), gpu_upload(scales)
    index, scratch, mask, full = (lib.bc_alloc(s) for s in (size, 15360, V*4, V*4))
    assert all((index, scratch, mask, full))
    assert lib.bc_build_proposals(ww, sc, index) == 0
    assert lib.bc_sync() == 0
    mag = w.astype(np.int32) & 127
    exp = mag >> 3
    units = np.where(exp == 0, mag, ((mag & 7) + 8) << np.maximum(exp-1, 0))
    l1 = units.sum(1)[rows].astype(np.float32)*scales
    pos = (w < 128) | (w == 128)
    signs = np.where(pos, 1, -1).astype(np.int32)
    packed = np.packbits(pos, axis=1, bitorder='little')
    raw = gpu_download(index, (V, K//8), np.uint8)
    assert np.array_equal(raw, packed[rows])
    got = gpu_download(index+raw.nbytes, V, np.float32)
    gate_check("Draft index L1 row factors", l1, got, 0, 0, bit_exact=True)

    for j, x in enumerate(inputs()):
        bits = f32_to_bf16_u16(x)
        h = gpu_upload(bits)
        x = bf16_u16_to_f32(bits)
        # Normalization only affects the integer search. The original
        # BF16 inputs go directly into the comparison below.
        with np.errstate(over="ignore", invalid="ignore"):
            peak = np.nanmax(abs(x))
            factor = np.float32(127) / peak if peak else np.float32(0)
            value = x*factor if np.isfinite(factor) else x/peak*np.float32(127)
            q = np.rint(np.where(np.isfinite(value), value, 0)).astype(np.int32)
        corr = (signs @ q)[rows].astype(np.float32)*l1
        order = np.argsort(-corr.reshape(-1, GROUPS).T, axis=1, kind='stable')
        ids = (order[:, :KEEP]*GROUPS + np.arange(GROUPS)[:, None]).ravel().astype(np.int32)
        assert lib.bc_propose(h, ww, sc, index, scratch, mask) == 0
        assert lib.bc_linear_f32(h, ww, sc, full, 1, V, K) == 0
        assert lib.bc_sync() == 0
        actual = gpu_download(scratch+K+4, len(ids), np.int32)
        np.testing.assert_array_equal(ids, actual)
        original = gpu_download(full, V, np.float32)
        candidate = gpu_download(mask, V, np.float32)
        kept = np.zeros(V, dtype=bool)
        kept[ids] = True
        assert np.all(np.isneginf(candidate[~kept]))
        assert candidate[kept].tobytes() == original[kept].tobytes()
        if j == 2:
            gate_check("Draft shortlist", ids, actual, 0, 0, bit_exact=True)
            gate_check("Draft FP8 rescore", original[kept], candidate[kept], 0, 0, bit_exact=True)
        assert lib.bc_free(h) == 0
    for ptr in (ww, sc, index, scratch, mask, full):
        assert lib.bc_free(ptr) == 0
    print(f"PASS {j+1} draft cases, {V} rows, {KEEP*GROUPS} exact rescored logits per case")


if __name__ == '__main__':
    main()
