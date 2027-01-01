// BloodChonk — Blackwell sm_121a Dense Linear (BF16 + FP8-row GEMV & MMA GEMM),
// ClampedReLU2(16.0), FP32 Router + sigmoid_bias_topk (512->10, scale=3.16), FP32 LM Head & Argmax.

#include "bc_common.cuh"
#include "bc_unpack.cuh"
#include <type_traits>
#include <float.h>
#include <cuda.h>
#include <cudaTypedefs.h>

extern "C" cudaStream_t bc_get_stream();

// ============================================================================
// 1. Decode/Small-Batch Vectorized GEMV (M = 1..8) — BF16 and FP8-row weights
//    1 warp per output row, 4 warps per block, uint4 128-bit coalesced loads.
//    Optional fused ClampedReLU2(clamp_scale) activation when apply_act == 1.
// ============================================================================

// (bc_fp8x2_to_f32x2 is in bc_common.cuh)

template<int M, bool IS_FP8, bool OUT_F32, bool APPLY_ACT, bool TILED = false>
__device__ __forceinline__ void bc_gemv_row(
    int32_t block,
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W,
    const float* __restrict__ W_scale,
    void* __restrict__ Y,
    int32_t N,
    int32_t K,
    float clamp_scale,
    float inv_clamp_scale
) {
    const int32_t row = (block * blockDim.x + threadIdx.x) >> 5;
    if constexpr (TILED) {
        X += (int64_t)blockIdx.x * M * K;
        Y = (uint8_t*)Y + (int64_t)blockIdx.x * M * N * (OUT_F32 ? sizeof(float) : sizeof(__nv_bfloat16));
    }
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;
    // Give very narrow matrices an independent grid per token.
    if constexpr (M == 1) {
        X += (int64_t)blockIdx.y * K;
        Y = (uint8_t*)Y + (int64_t)blockIdx.y * N * (OUT_F32 ? sizeof(float) : sizeof(__nv_bfloat16));
    }

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if constexpr (!IS_FP8) {
        const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(W) + (int64_t)row * K;
        int32_t k = lane * 8;
        for (; k + 7 < K; k += 256) {
            uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wrow + k));
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf0 = __bfloat1622float2(wp[0]);
            float2 wf1 = __bfloat1622float2(wp[1]);
            float2 wf2 = __bfloat1622float2(wp[2]);
            float2 wf3 = __bfloat1622float2(wp[3]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 xv = *reinterpret_cast<const uint4*>(X + (int64_t)m * K + k);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                float s = acc[m];
                s = fmaf(wf0.x, xf0.x, s); s = fmaf(wf0.y, xf0.y, s);
                s = fmaf(wf1.x, xf1.x, s); s = fmaf(wf1.y, xf1.y, s);
                s = fmaf(wf2.x, xf2.x, s); s = fmaf(wf2.y, xf2.y, s);
                s = fmaf(wf3.x, xf3.x, s); s = fmaf(wf3.y, xf3.y, s);
                acc[m] = s;
            }
        }
        for (int32_t j = k; j < K; ++j) {
            float wf = __bfloat162float(wrow[j]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(wf, __bfloat162float(X[(int64_t)m * K + j]), acc[m]);
            }
        }
    } else {
        const uint8_t* wrow = reinterpret_cast<const uint8_t*>(W) + (int64_t)row * K;
        int32_t k = lane * 16;
        for (; k + 15 < K; k += 512) {
            uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wrow + k));
            const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(&wv);
            float2 wf0 = bc_fp8x2_to_f32x2(wp16[0]);
            float2 wf1 = bc_fp8x2_to_f32x2(wp16[1]);
            float2 wf2 = bc_fp8x2_to_f32x2(wp16[2]);
            float2 wf3 = bc_fp8x2_to_f32x2(wp16[3]);
            float2 wf4 = bc_fp8x2_to_f32x2(wp16[4]);
            float2 wf5 = bc_fp8x2_to_f32x2(wp16[5]);
            float2 wf6 = bc_fp8x2_to_f32x2(wp16[6]);
            float2 wf7 = bc_fp8x2_to_f32x2(wp16[7]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16* xbase = X + (int64_t)m * K + k;
                uint4 xv0 = *reinterpret_cast<const uint4*>(xbase);
                uint4 xv1 = *reinterpret_cast<const uint4*>(xbase + 8);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float s = acc[m];
                float2 xf0 = __bfloat1622float2(xp0[0]);
                float2 xf1 = __bfloat1622float2(xp0[1]);
                float2 xf2 = __bfloat1622float2(xp0[2]);
                float2 xf3 = __bfloat1622float2(xp0[3]);
                s = fmaf(wf0.x, xf0.x, s); s = fmaf(wf0.y, xf0.y, s);
                s = fmaf(wf1.x, xf1.x, s); s = fmaf(wf1.y, xf1.y, s);
                s = fmaf(wf2.x, xf2.x, s); s = fmaf(wf2.y, xf2.y, s);
                s = fmaf(wf3.x, xf3.x, s); s = fmaf(wf3.y, xf3.y, s);
                float2 xf4 = __bfloat1622float2(xp1[0]);
                float2 xf5 = __bfloat1622float2(xp1[1]);
                float2 xf6 = __bfloat1622float2(xp1[2]);
                float2 xf7 = __bfloat1622float2(xp1[3]);
                s = fmaf(wf4.x, xf4.x, s); s = fmaf(wf4.y, xf4.y, s);
                s = fmaf(wf5.x, xf5.x, s); s = fmaf(wf5.y, xf5.y, s);
                s = fmaf(wf6.x, xf6.x, s); s = fmaf(wf6.y, xf6.y, s);
                s = fmaf(wf7.x, xf7.x, s); s = fmaf(wf7.y, xf7.y, s);
                acc[m] = s;
            }
        }
        for (int32_t j = k; j < K; ++j) {
            float wf = bc_fp8_e4m3_to_f32(wrow[j]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(wf, __bfloat162float(X[(int64_t)m * K + j]), acc[m]);
            }
        }
    }

    float scale = IS_FP8 ? W_scale[row] : 1.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = bc_warp_sum(acc[m]) * scale;
        if (lane == 0) {
            if constexpr (APPLY_ACT) {
                s = bc_clamped_relu2_f32(s, clamp_scale, inv_clamp_scale);
            }
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y)[(int64_t)m * N + row] = s;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[(int64_t)m * N + row] = __float2bfloat16_rn(s);
            }
        }
    }
}

template<int M, bool IS_FP8, bool OUT_F32, bool APPLY_ACT, bool TILED = false>
__global__ void bc_gemv_small_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W,
    const float* __restrict__ W_scale,
    void* __restrict__ Y,
    int32_t N,
    int32_t K,
    float clamp_scale,
    float inv_clamp_scale
) {
    bc_gemv_row<M, IS_FP8, OUT_F32, APPLY_ACT, TILED>(
        TILED ? blockIdx.y : blockIdx.x, X, W, W_scale, Y, N, K, clamp_scale, inv_clamp_scale);
}

// A warp shares each activation vector across adjacent output channels.
// Preserve the 16-wide accumulation order for each result. In a partial
// group the unused lanes read row zero of that group and never store.
template<int M, int Channels, bool Tail, bool F32, bool ACT>
__global__ void bc_gemv_channels(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ weights,
    const float* __restrict__ scale, void* __restrict__ y, int n, int k,
    float clamp, float inv, int batch
) {
    int lane = threadIdx.x & 31;
    int block = blockIdx.y;
    int first = ((block * blockDim.x + threadIdx.x) >> 5) * Channels;
    if (first >= n) return;
    const int left = batch - (int)blockIdx.x * M;
    x += (int64_t)blockIdx.x * M * k;
    y = (uint8_t*)y + (int64_t)blockIdx.x * M * n * (F32 ? 4 : 2);
    float sum[M][Channels] = {};
    #pragma unroll 1
    for (int col = lane * 16; col < k; col += 512) {
        float2 w[Channels][8];
        #pragma unroll
        for (int z = 0; z < Channels; ++z) {
            const auto* p = weights + (int64_t)(first + z) * k + col;
            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(p));
            const auto* pair = reinterpret_cast<const uint16_t*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[z][j] = bc_fp8x2_to_f32x2(pair[j]);
        }
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            const auto* p = reinterpret_cast<const uint4*>(x + (Tail && r >= left ? 0 : r) * k + col);
            uint4 a = p[0], b = p[1];
            const __nv_bfloat162* rows[2] = {reinterpret_cast<const __nv_bfloat162*>(&a),
                                             reinterpret_cast<const __nv_bfloat162*>(&b)};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 v = __bfloat1622float2(rows[j / 4][j & 3]);
                #pragma unroll
                for (int z = 0; z < Channels; ++z) {
                    sum[r][z] = fmaf(w[z][j].x, v.x, sum[r][z]);
                    sum[r][z] = fmaf(w[z][j].y, v.y, sum[r][z]);
                }
            }
        }
    }
    #pragma unroll
    for (int z = 0; z < Channels; ++z) {
        int row = first + z;
        float s = scale[row];
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = bc_warp_sum(sum[r][z]);
            if (!lane && (!Tail || r < left)) {
                v *= s;
                if constexpr (ACT) v = bc_clamped_relu2_f32(v, clamp, inv);
                if constexpr (F32) ((float*)y)[r * n + row] = v;
                else ((__nv_bfloat16*)y)[r * n + row] = __float2bfloat16_rn(v);
            }
        }
    }
}

// Scattered writes to the registered buffer slowed down decode on GB10.
// Gather sixteen adjacent outputs in shared memory and write two aligned
// vectors per row. The dot product is unchanged.
template<int M>
__global__ void bc_decode_send_kernel(
    const __nv_bfloat16* x, const uint8_t* w, const float* scale,
    uint4* dst, int k
) {
    constexpr int W = 16;
    __shared__ __align__(16) uint8_t tile[M * W * sizeof(__nv_bfloat16)];
    int first = blockIdx.x * W;
    bc_gemv_row<M, true, false, false>(0, x, w + first * k, scale + first, tile, W, k, 0, 0);
    __syncthreads();
    int i = threadIdx.x;
    if (i < M * 2) {
        dst[(i / 2) * (5632 / 8) + first / 8 + i % 2] = reinterpret_cast<const uint4*>(tile)[i];
    }
}

extern "C" int32_t bc_project_decode(uint64_t x, uint64_t w, uint64_t scale, uint64_t dst,
                                     int32_t m, int32_t k) {
    if (!x || !w || !scale || !dst || ((x | w | dst) & 15) || (scale & 3) ||
        (k != 640 && k != 2048 && k != 1792 && k != 5632) || bc_wide_suffix) return -1;
    auto project = [&](auto rows) {
        bc_decode_send_kernel<decltype(rows)::value><<<5632 / 16, 512, 0, bc_get_stream()>>>(
            (const __nv_bfloat16*)x, (const uint8_t*)w, (const float*)scale, (uint4*)dst, k);
    };
    switch (m) {
        case 1: project(std::integral_constant<int, 1>{}); break;
        case 2: project(std::integral_constant<int, 2>{}); break;
        case 3: project(std::integral_constant<int, 3>{}); break;
        case 4: project(std::integral_constant<int, 4>{}); break;
        case 5: project(std::integral_constant<int, 5>{}); break;
        case 6: project(std::integral_constant<int, 6>{}); break;
        case 7: project(std::integral_constant<int, 7>{}); break;
        case 8: project(std::integral_constant<int, 8>{}); break;
        default: return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// The first 512 channels read the shortcut. Each block gathers eight
// channels for contiguous writes to the network slot, with all FP32 gate
// rows first and BF16 latent rows second. Independent blocks in the same
// grid read the normalized stream and compute the local GDP decay and
// beta projection or the indexer's key and weights. No extra transfer.
template<int M, int W>
__global__ void bc_shortcut_side_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* gate, const uint8_t* down,
    const float* scale, uint8_t* y, const __nv_bfloat16* src,
    const __nv_bfloat16* weight, __nv_bfloat16* out, int n
) {
    static_assert(W == 8);
    __shared__ __align__(16) uint8_t tile[M * W * sizeof(float)];
    const int first = blockIdx.x * W;
    if (first >= 512) {
        bc_gemv_row<M, false, false, false>(blockIdx.x - 512 / W, src, weight, nullptr, out, n, 5632, 0, 0);
        return;
    }
    const int i = threadIdx.x;
    auto* dst = reinterpret_cast<uint32_t*>(y);
    const auto* data = reinterpret_cast<const uint32_t*>(tile);
    if (first < 128) {
        bc_gemv_row<M, false, true, false>(0, x, gate + first * 5632, nullptr, tile, W, 5632, 0, 0);
        __syncthreads();
        if (i < M * W) {
            int row = i / W, col = i % W;
            dst[row * 128 + first + col] = data[i];
        }
    } else {
        const int off = first - 128;
        bc_gemv_row<M, true, false, false>(0, x, down + off * 5632, scale + off, tile, W, 5632, 0, 0);
        __syncthreads();
        if (i < M * W / 2) {
            int row = i / (W / 2), col = i % (W / 2);
            dst[M * 128 + row * 192 + off / 2 + col] = data[i];
        }
    }
}

extern "C" int32_t bc_project_side(
    uint64_t x, uint64_t gate, uint64_t down, uint64_t scale, uint64_t y, int32_t m,
    uint64_t src, uint64_t weight, uint64_t out, int32_t n
) {
    if (!src || !weight || !out || (n != 40 && n != 136)) return -1;
    if (!x || !gate || !down || !scale || !y || (y & 3) || m < 1 || m > 8 || bc_wide_suffix) return -1;
    constexpr int warps = 8;
    auto launch = [&](auto size) {
        bc_shortcut_side_kernel<decltype(size)::value, warps><<<(512 + n) / warps, warps * 32, 0, bc_get_stream()>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)gate, (const uint8_t*)down, (const float*)scale, (uint8_t*)y,
            (const __nv_bfloat16*)src, (const __nv_bfloat16*)weight, (__nv_bfloat16*)out, n);
    };
    switch (m) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ============================================================================
// 2. Blackwell sm_121a Tensor Core m16n8k16 GEMM (Prefill M > 8)
//    Tile: BM=64, BN=64, BK=64, 4 warps (2x2 warp grid, 32x32 per warp).
//    L2-friendly block ordering (bm = blockIdx.x, bn = blockIdx.y) + L2-cached loads -> 0 spills!
// ============================================================================

template<bool IS_FP8, bool OUT_F32, bool APPLY_ACT>
__global__ void bc_gemm_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W,
    const float* __restrict__ W_scale,
    void* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    float clamp_scale,
    float inv_clamp_scale
) {
    // 64x64 A tile + 64x64 B tile (padded stride 72 -> 16B aligned per row & zero bank conflicts)
    __shared__ __nv_bfloat16 sA[64][72];
    __shared__ __nv_bfloat16 sB[64][72];

    const int bm = (int)blockIdx.x * 64;
    const int bn = (int)blockIdx.y * 64;
    const int tid = (int)threadIdx.x; // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0 or 32
    const int wn = (warp & 1) * 32;  // 0 or 32

    float c[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                c[im][in][r] = 0.0f;

    const int group = lane >> 2;  // 0..7
    const int t4    = lane & 3;   // 0..3
    const bool k_aligned16 = ((K & 15) == 0);
    const bool k_aligned8  = ((K & 7) == 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        // --- Vectorized uint4 load of sA[64][64] BF16 (512 uint4s = 4 loads/thread!) ---
        if (k_aligned8 && k0 + 64 <= K) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                int idx = pass * 128 + tid; // 0..511
                int r = idx >> 3;           // 0..63
                int col = (idx & 7) << 3;   // 0, 8, ..., 56
                int gm = bm + r;
                uint4 v = (gm < M) ? *reinterpret_cast<const uint4*>(X + (int64_t)gm * K + k0 + col) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sA[r][col]) = v;
            }
        } else {
            #pragma unroll
            for (int idx = tid * 2; idx < 64 * 64; idx += 256) {
                int r = idx >> 6;
                int col = idx & 63;
                int gm = bm + r;
                int gk = k0 + col;
                sA[r][col]     = (gm < M && gk < K)     ? X[(int64_t)gm * K + gk]     : __float2bfloat16(0.0f);
                sA[r][col + 1] = (gm < M && gk + 1 < K) ? X[(int64_t)gm * K + gk + 1] : __float2bfloat16(0.0f);
            }
        }

        // --- L2-cached vectorized uint4 load of sB[64][64] (FP8: 2 uint4/thread + PTX cvt!) ---
        if constexpr (!IS_FP8) {
            const __nv_bfloat16* Wb = reinterpret_cast<const __nv_bfloat16*>(W);
            if (k_aligned8 && k0 + 64 <= K) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    int idx = pass * 128 + tid;
                    int r = idx >> 3;
                    int col = (idx & 7) << 3;
                    int gn = bn + r;
                    uint4 v = (gn < N) ? *reinterpret_cast<const uint4*>(Wb + (int64_t)gn * K + k0 + col) : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sB[r][col]) = v;
                }
            } else {
                #pragma unroll
                for (int idx = tid * 2; idx < 64 * 64; idx += 256) {
                    int r = idx >> 6;
                    int col = idx & 63;
                    int gn = bn + r;
                    int gk = k0 + col;
                    sB[r][col]     = (gn < N && gk < K)     ? Wb[(int64_t)gn * K + gk]     : __float2bfloat16(0.0f);
                    sB[r][col + 1] = (gn < N && gk + 1 < K) ? Wb[(int64_t)gn * K + gk + 1] : __float2bfloat16(0.0f);
                }
            }
        } else {
            const uint8_t* W8 = reinterpret_cast<const uint8_t*>(W);
            if (k_aligned16 && k0 + 64 <= K) {
                // 64 rows x 4 uint4 (16 FP8 bytes each) = 256 uint4 = 2 loads/thread!
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    int idx = pass * 128 + tid; // 0..255
                    int r = idx >> 2;           // 0..63
                    int col = (idx & 3) << 4;   // 0, 16, 32, 48
                    int gn = bn + r;
                    if (gn < N) {
                        uint4 wv = *reinterpret_cast<const uint4*>(W8 + (int64_t)gn * K + k0 + col);
                        const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(&wv);
                        __nv_bfloat162 out0[4], out1[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            out0[j] = bc_fp8_to_bf16_pair(wp16[j]);
                            out1[j] = bc_fp8_to_bf16_pair(wp16[j + 4]);
                        }
                        *reinterpret_cast<uint4*>(&sB[r][col])     = *reinterpret_cast<const uint4*>(out0);
                        *reinterpret_cast<uint4*>(&sB[r][col + 8]) = *reinterpret_cast<const uint4*>(out1);
                    } else {
                        *reinterpret_cast<uint4*>(&sB[r][col])     = make_uint4(0, 0, 0, 0);
                        *reinterpret_cast<uint4*>(&sB[r][col + 8]) = make_uint4(0, 0, 0, 0);
                    }
                }
            } else {
                #pragma unroll
                for (int idx = tid * 2; idx < 64 * 64; idx += 256) {
                    int r = idx >> 6;
                    int col = idx & 63;
                    int gn = bn + r;
                    int gk = k0 + col;
                    sB[r][col]     = (gn < N && gk < K)     ? __float2bfloat16_rn(bc_fp8_e4m3_to_f32(W8[(int64_t)gn * K + gk]))     : __float2bfloat16(0.0f);
                    sB[r][col + 1] = (gn < N && gk + 1 < K) ? __float2bfloat16_rn(bc_fp8_e4m3_to_f32(W8[(int64_t)gn * K + gk + 1])) : __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        // Four k-steps of 16 using Blackwell Tensor Core m16n8k16
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            uint32_t a[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + group;
                int r1 = r0 + 8;
                int c0 = kk + t4 * 2;
                int c1 = c0 + 8;
                a[im][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][c0]);
                a[im][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][c0]);
                a[im][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][c1]);
                a[im][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][c1]);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int nr = wn + in * 8 + group;
                int c0 = kk + t4 * 2;
                int c1 = c0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[nr][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[nr][c1]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    bc_mma_m16n8k16_bf16(
                        c[im][in][0], c[im][in][1], c[im][in][2], c[im][in][3],
                        a[im][0], a[im][1], a[im][2], a[im][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: store MMA fragments
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = bm + wm + im * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int col0 = bn + wn + in * 8 + t4 * 2;
            int col1 = col0 + 1;
            float sc0 = (IS_FP8 && col0 < N) ? W_scale[col0] : 1.0f;
            float sc1 = (IS_FP8 && col1 < N) ? W_scale[col1] : 1.0f;

            float v00 = c[im][in][0] * sc0;
            float v01 = c[im][in][1] * sc1;
            float v10 = c[im][in][2] * sc0;
            float v11 = c[im][in][3] * sc1;
            if constexpr (APPLY_ACT) {
                v00 = bc_clamped_relu2_f32(v00, clamp_scale, inv_clamp_scale);
                v01 = bc_clamped_relu2_f32(v01, clamp_scale, inv_clamp_scale);
                v10 = bc_clamped_relu2_f32(v10, clamp_scale, inv_clamp_scale);
                v11 = bc_clamped_relu2_f32(v11, clamp_scale, inv_clamp_scale);
            }
            if (r0 < M) {
                if constexpr (OUT_F32) {
                    if (col0 < N) reinterpret_cast<float*>(Y)[(int64_t)r0 * N + col0] = v00;
                    if (col1 < N) reinterpret_cast<float*>(Y)[(int64_t)r0 * N + col1] = v01;
                } else {
                    if (col0 < N) reinterpret_cast<__nv_bfloat16*>(Y)[(int64_t)r0 * N + col0] = __float2bfloat16_rn(v00);
                    if (col1 < N) reinterpret_cast<__nv_bfloat16*>(Y)[(int64_t)r0 * N + col1] = __float2bfloat16_rn(v01);
                }
            }
            if (r1 < M) {
                if constexpr (OUT_F32) {
                    if (col0 < N) reinterpret_cast<float*>(Y)[(int64_t)r1 * N + col0] = v10;
                    if (col1 < N) reinterpret_cast<float*>(Y)[(int64_t)r1 * N + col1] = v11;
                } else {
                    if (col0 < N) reinterpret_cast<__nv_bfloat16*>(Y)[(int64_t)r1 * N + col0] = __float2bfloat16_rn(v10);
                    if (col1 < N) reinterpret_cast<__nv_bfloat16*>(Y)[(int64_t)r1 * N + col1] = __float2bfloat16_rn(v11);
                }
            }
        }
    }
}

// Aligned prefill path. Stage the next tile as the current tile is consumed.
// K advances in exactly the same m16n8k16 order as the general tail kernel.
template <int BM, int BN, int BK, int NT, bool FP8>
__device__ __forceinline__ void bc_stage_tile(
    const __nv_bfloat16* x, const void* w, __nv_bfloat16 (*a)[BK],
    __nv_bfloat16 (*b)[BK], int k, int off, int rows
) {
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < BM * BK / 8 / NT; ++i) {
        int vec = i * NT + tid;
        int row = vec / (BK / 8), col = (vec % (BK / 8)) * 8;
        int source = min(row, rows - 1);
        unsigned smem = (unsigned)__cvta_generic_to_shared(&a[row][bc_tile_col<BK>(row, col)]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                    "r"(smem), "l"(x + source * k + off + col) : "memory");
    }
    if constexpr (!FP8) {
        #pragma unroll
        for (int i = 0; i < BN * BK / 8 / NT; ++i) {
            int vec = i * NT + tid;
            int row = vec / (BK / 8), col = (vec % (BK / 8)) * 8;
            unsigned smem = (unsigned)__cvta_generic_to_shared(&b[row][bc_tile_col<BK>(row, col)]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(smem), "l"((const __nv_bfloat16*)w + row * k + off + col) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int BN, int BK, int NT>
__device__ __forceinline__ void bc_unpack_weights(
    const uint4* src, __nv_bfloat16 (*b)[BK]) {
    #pragma unroll
    for (int i = 0; i < BN * BK / 16 / NT; ++i) {
        int vec = i * NT + threadIdx.x;
        int row = vec / (BK / 16), col = (vec % (BK / 16)) * 16;
        const uint16_t* v = reinterpret_cast<const uint16_t*>(&src[i]);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            __nv_bfloat162 values[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                values[j] = bc_fp8_to_bf16_pair(v[4*half+j]);
            }
            *reinterpret_cast<uint4*>(&b[row][bc_tile_col<BK>(row, col + 8*half)]) = *reinterpret_cast<const uint4*>(values);
        }
    }
}

// One barrier for each of two activation tiles. The tensor map uses
// the same 128-byte row permutation as bc_tile_col<64>. The transfer
// supplies zeroes for the inactive rows at the bottom of the last tile.
struct ActivationTiles {
    const CUtensorMap* map;
    unsigned bar;

    __device__ __forceinline__ void init() const {
        if (!threadIdx.x) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                         "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                         "fence.proxy.async.shared::cta;" :: "r"(bar), "r"(bar + 8) : "memory");
        }
        __syncthreads();
    }

    __device__ __forceinline__ void post(void* dest, int slot, int col, int row) const {
        if (!threadIdx.x) {
            unsigned addr = (unsigned)__cvta_generic_to_shared(dest);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                         "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                         "[%2], [%3, {%4, %5}], [%0];"
                         :: "r"(bar + 8 * slot), "r"(256 * 64 * 2), "r"(addr), "l"(map),
                            "r"(col), "r"(row) : "memory");
        }
    }

    __device__ __forceinline__ void wait(int slot, int parity) const {
        asm volatile("{ .reg .pred done;\n"
                     "WAIT: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                     "@!done bra WAIT; }"
                     :: "r"(bar + 8 * slot), "r"(parity) : "memory");
    }

    __device__ __forceinline__ void close() const {
        __syncthreads();
        if (!threadIdx.x) {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n"
                         "mbarrier.inval.shared::cta.b64 [%1];"
                         :: "r"(bar), "r"(bar + 8) : "memory");
        }
    }
};

template<int BM, int BN, int BK, int WM, int WN, bool FP8, bool ACT, bool F32, bool PACKED, bool TMA>
__device__ __forceinline__ void bc_prefill_tiles(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w, const float* __restrict__ scales,
    void* __restrict__ y, int m, int n, int k, float cs, float inv_cs,
    __nv_bfloat16* sm, ActivationTiles tiles
) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    static_assert(BM * BK % (8 * NT) == 0 && BN * BK % (16 * NT) == 0);
    static_assert(!TMA || (FP8 && BM == 256 && BK == 64));
    auto a = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(sm);
    auto b = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(sm + 2 * BM * BK);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Nearby CTAs reuse both A and B when the row axis is split
    // into L2-sized strips. The last strip may be partially populated.
    int r0 = (blockIdx.z * gridDim.x + blockIdx.x) * BM, c0 = blockIdx.y * BN;
    if (r0 >= m) return;
    int wr = (warp / (BN / WN)) * WM, wc = (warp % (BN / WN)) * WN;
    if constexpr (!TMA) x += (int64_t)r0 * k;
    const uint8_t* wbase = (const uint8_t*)w + (int64_t)c0 * k * (FP8 ? 1 : 2);
    float acc[WM / 16][WN / 8][4] = {};
    uint4 raw[BN * BK / 16 / NT];
    auto load = [&](int off) {
        #pragma unroll
        for (int i = 0; i < BN * BK / 16 / NT; ++i) {
            int vec = i * NT + threadIdx.x;
            int row = vec / (BK / 16), col = (vec % (BK / 16)) * 16;
            raw[i] = *reinterpret_cast<const uint4*>(wbase + row * k + off + col);
        }
    };
    if constexpr (TMA) {
        tiles.init();
        tiles.post(a[0], 0, 0, r0);
    }
    if constexpr (FP8) load(0);
    if constexpr (!TMA) bc_stage_tile<BM, BN, BK, NT, FP8>(x, wbase, a[0], b[0], k, 0, m - r0);
    if constexpr (FP8) bc_unpack_weights<BN, BK, NT>(raw, b[0]);
    if constexpr (TMA) tiles.wait(0, 0);
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int phase = 0;
    constexpr int pipeline_steps = TMA ? 2 : 1;
    #pragma unroll pipeline_steps
    for (int start = 0; start < k; start += BK) {
        bool next = start + BK < k;
        if (next) {
            if constexpr (TMA) tiles.post(a[phase ^ 1], phase ^ 1, start + BK, r0);
            if constexpr (FP8) load(start + BK);
            if constexpr (!TMA) {
                bc_stage_tile<BM, BN, BK, NT, FP8>(x, wbase, a[phase ^ 1], b[phase ^ 1],
                                                   k, start + BK, m - r0);
            }
        }
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint4 aa[WM / 16], bb[WN / 16];
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i) aa[i] = bc_load_tile(a[phase], wr + i * 16, kk, lane);
            #pragma unroll
            for (int j = 0; j < WN / 16; ++j) bb[j] = bc_load_tile(b[phase], wc + j * 16, kk, lane);
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
                #pragma unroll
                for (int j = 0; j < WN / 16; ++j) {
                    float* lo = acc[i][2*j];
                    float* hi = acc[i][2*j+1];
                    auto f = aa[i], g = bb[j];
                    bc_mma_m16n8k16_bf16(lo[0],lo[1],lo[2],lo[3],f.x,f.y,f.z,f.w,g.x,g.z);
                    bc_mma_m16n8k16_bf16(hi[0],hi[1],hi[2],hi[3],f.x,f.y,f.z,f.w,g.y,g.w);
                }
            }
        }
        phase ^= 1;
        if (next) {
            if constexpr (FP8) bc_unpack_weights<BN, BK, NT>(raw, b[phase]);
            // Each slot completes once every two iterations.
            if constexpr (TMA) tiles.wait(phase, ((start + BK) / (2 * BK)) & 1);
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
    if constexpr (TMA) tiles.close();
    // The mapped ring buffer is slow with scattered 16-byte stores.
    // Reuse the activation tiles after the last MMA to emit contiguous
    // stores. The 128-column case needs both halves of the double buffer.
    if constexpr (PACKED) {
        static_assert(BN % 64 == 0 && BN <= 2 * BK && !F32 && !ACT);
        if constexpr (!TMA) __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < WN / 8; ++j) {
        int col = c0 + wc + j * 8 + (lane & 3) * 2;
        float2 scale = FP8 ? *reinterpret_cast<const float2*>(scales + col) : make_float2(1, 1);
        #pragma unroll
        for (int i = 0; i < WM / 16; ++i) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int row = r0 + wr + i * 16 + lane / 4 + 8 * half;
                if (row >= m) continue;
                float u = acc[i][j][half*2] * scale.x;
                float v = acc[i][j][half*2+1] * scale.y;
                if constexpr (ACT) {
                    u = bc_clamped_relu2_f32(u, cs, inv_cs);
                    v = bc_clamped_relu2_f32(v, cs, inv_cs);
                }
                int64_t pos = (int64_t)row * n + col;
                if constexpr (PACKED) {
                    int offset = (col - c0) ^ ((row & 7) * 8);
                    *reinterpret_cast<__nv_bfloat162*>(sm + (row - r0) * BN + offset) =
                        __float22bfloat162_rn(make_float2(u, v));
                } else if constexpr (F32)
                    *reinterpret_cast<float2*>((float*)y + pos) = make_float2(u, v);
                else
                    *reinterpret_cast<__nv_bfloat162*>((__nv_bfloat16*)y + pos) =
                        __float22bfloat162_rn(make_float2(u, v));
            }
        }
    }
    if constexpr (PACKED) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < BM * BN / (8 * NT); ++v) {
            int i = threadIdx.x + v * NT;
            int r = i / (BN / 8), c = (i % (BN / 8)) * 8;
            int row = r0 + r;
            if (row < m) {
                uint4 vec = *reinterpret_cast<const uint4*>(sm + r * BN + (c ^ ((r & 7) * 8)));
                *reinterpret_cast<uint4*>((__nv_bfloat16*)y + (int64_t)row * n + c0 + c) = vec;
            }
        }
    }
}

template<int BM, int BN, int BK, int WM, int WN, bool FP8, bool ACT, bool F32, bool PACKED = false>
__global__ void bc_prefill_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w, const float* __restrict__ scales,
    void* __restrict__ y, int m, int n, int k, float cs, float inv_cs
) {
    constexpr int elems = 2 * (BM + BN) * BK;
    static_assert(elems * sizeof(__nv_bfloat16) <= 49152);
    __shared__ __align__(16) __nv_bfloat16 sm[elems];
    bc_prefill_tiles<BM, BN, BK, WM, WN, FP8, ACT, F32, PACKED, false>(
        x, w, scales, y, m, n, k, cs, inv_cs, sm, {nullptr, 0});
}

template<bool ACT, bool PACKED>
__global__ void bc_prefill_tma_kernel(
    const __grid_constant__ CUtensorMap map, const void* __restrict__ w, const float* __restrict__ scales,
    void* __restrict__ y, int m, int n, int k, float cs, float inv_cs
) {
    extern __shared__ __align__(1024) __nv_bfloat16 sm[];
    __shared__ __align__(8) unsigned long long barriers[2];
    ActivationTiles tiles{&map, (unsigned)__cvta_generic_to_shared(barriers)};
    bc_prefill_tiles<256, 128, 64, 64, 32, true, ACT, false, PACKED, true>(
        nullptr, w, scales, y, m, n, k, cs, inv_cs, sm, tiles);
}

// Partial vectors can also misalign every subsequent row. Preserve the
// vector kernel's lane assignment and sequential FMA order for such tails.
template<bool FP8, bool FLOAT_OUT, bool ACT>
__global__ void bc_gemv_tail_kernel(
    const __nv_bfloat16* x, const void* w, const float* scale, void* y,
    int n, int k, float clamp, float inv_clamp
) {
    constexpr int V = FP8 ? 16 : 8;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int m = blockIdx.y;
    if (row >= n) return;
    float acc = 0;
    for (int base = lane * V; base < k; base += V * 32) {
        for (int j = base; j < min(base + V, k); ++j) {
            int64_t offset = (int64_t)row * k + j;
            float weight = FP8 ? bc_fp8_e4m3_to_f32(((const uint8_t*)w)[offset])
                               : __bfloat162float(((const __nv_bfloat16*)w)[offset]);
            acc = fmaf(weight, __bfloat162float(x[(int64_t)m * k + j]), acc);
        }
    }
    acc = bc_warp_sum(acc);
    if (!lane) {
        if constexpr (FP8) acc *= scale[row];
        if constexpr (ACT) acc = bc_clamped_relu2_f32(acc, clamp, inv_clamp);
        int64_t pos = (int64_t)m * n + row;
        if constexpr (FLOAT_OUT) ((float*)y)[pos] = acc;
        else ((__nv_bfloat16*)y)[pos] = __float2bfloat16_rn(acc);
    }
}

// These two skinny BF16 projections have a long K dimension. A single
// warp can own a complete 16 x 8 output tile and skip the block barriers.
// This is still the same sequence of k16 MMA operations as cold prefill.
__global__ void bc_skinny_bf16_kernel(
    const uint32_t* __restrict__ x, const uint32_t* __restrict__ w,
    __nv_bfloat162* __restrict__ y, int m, int n
) {
    constexpr int K = 5632 / 2;  // pairs
    int row = threadIdx.x / 4, pair = threadIdx.x & 3;
    int r = blockIdx.x * 16 + row, c = blockIdx.y * 8;
    const uint32_t* lo = x + min(r, m - 1) * K + pair;
    const uint32_t* hi = x + min(r + 8, m - 1) * K + pair;
    const uint32_t* b = w + (c + row) * K + pair;
    float z0 = 0, z1 = 0, z2 = 0, z3 = 0;
    #pragma unroll 16
    for (int k = 0; k < K; k += 8) {
        bc_mma_m16n8k16_bf16(z0, z1, z2, z3,
            lo[k], hi[k], lo[k + 4], hi[k + 4], b[k], b[k + 4]);
    }
    int col = c / 2 + pair;
    if (r < m) y[r * (n / 2) + col] = __floats2bfloat162_rn(z0, z1);
    if (r + 8 < m) y[(r + 8) * (n / 2) + col] = __floats2bfloat162_rn(z2, z3);
}

// Obtain the driver entry point through the CUDA runtime, once per
// process. Each call encodes its actual view of the activation matrix.
static int bc_activation_map(CUtensorMap* map, const __nv_bfloat16* x, int m, int k) {
    static const auto encode = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
        void* address = nullptr;
        cudaDriverEntryPointQueryResult result{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &address, 12000,
                                            cudaEnableDefault, &result) != cudaSuccess ||
            result != cudaDriverEntryPointSuccess) return nullptr;
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(address);
    }();
    if (!encode) return -1;
    cuuint64_t shape[]{(unsigned)k, (unsigned)m}, pitch[]{(unsigned)k * 2};
    cuuint32_t box[]{64, 256}, stride[]{1, 1};
    CUresult rc = encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<__nv_bfloat16*>(x),
                         shape, pitch, box, stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return rc == CUDA_SUCCESS ? 0 : -1;
}

// GB10 permits a 96 KiB block with an explicit opt-in. Cover twice as
// many rows and columns per block while preserving k16 accumulation order.
template<bool ACT, bool PACKED>
static int32_t large_linear(const __nv_bfloat16* x, const void* w, const float* scales, void* y,
                            int m, int n, int k, float clamp, float inv, cudaStream_t st) {
    constexpr int bytes = 2 * (256 + 128) * 64 * sizeof(__nv_bfloat16);
    constexpr int threads = (256 / 64) * (128 / 32) * 32;
    static const cudaError_t status = cudaFuncSetAttribute(
        bc_prefill_tma_kernel<ACT, PACKED>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return -1;
    CUtensorMap map{};
    if (bc_activation_map(&map, x, m, k)) return -1;
    int tiles = (m + 255) / 256;
    int width = n == 7680 ? 4 : 2;
    int strip = tiles > width ? width : tiles;
    dim3 grid(strip, n / 128, (tiles + strip - 1) / strip);
    bc_prefill_tma_kernel<ACT, PACKED>
        <<<grid, threads, bytes, st>>>(map, w, scales, y, m, n, k, clamp, inv);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// For short prompts and cached suffixes the final partial tile is a
// substantial fraction of the work. Aim for fewer padded rows while
// preserving the sequence of k16 operations used by a cold prefill.
template<int BM, int BN, int BK, int WM, int WN, bool ACT, bool PACKED>
__global__ void bc_suffix_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const void* __restrict__ w, const float* __restrict__ scales,
    void* __restrict__ y, int m, int n, int k, float cs, float inv_cs
) {
    extern __shared__ __align__(16) __nv_bfloat16 tile[];
    bc_prefill_tiles<BM, BN, BK, WM, WN, true, ACT, false, PACKED, false>(
        x, w, scales, y, m, n, k, cs, inv_cs, tile, {nullptr, 0});
}

template<int BM, int BN, int BK, int WM, int WN, bool ACT, bool PACKED = false>
static int32_t short_linear(const __nv_bfloat16* x, const void* w, const float* scales, void* y,
                            int m, int n, int k, float clamp, float inv, cudaStream_t st) {
    constexpr int threads = (BM / WM) * (BN / WN) * 32;
    constexpr int bytes = 2 * (BM + BN) * BK * sizeof(__nv_bfloat16);
    static_assert(bytes <= 98304 && threads <= 1024);
    const int tiles = (m + BM - 1) / BM;
    const int strip = tiles > 8 ? 8 : tiles;
    dim3 grid(strip, n / BN, (tiles + strip - 1) / strip);
    if constexpr (bytes <= 49152) {
        bc_prefill_mma_kernel<BM, BN, BK, WM, WN, true, ACT, false, PACKED>
            <<<grid, threads, 0, st>>>(x, w, scales, y, m, n, k, clamp, inv);
    } else {
        static const cudaError_t status = cudaFuncSetAttribute(
            bc_suffix_mma_kernel<BM, BN, BK, WM, WN, ACT, PACKED>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess) return -1;
        bc_suffix_mma_kernel<BM, BN, BK, WM, WN, ACT, PACKED>
            <<<grid, threads, bytes, st>>>(x, w, scales, y, m, n, k, clamp, inv);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template<bool IS_FP8, bool OUT_F32, bool APPLY_ACT>
static int32_t dispatch_linear(
    const __nv_bfloat16* X, const void* W, const float* W_scale, void* Y,
    int32_t M, int32_t N, int32_t K, float clamp_scale
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    cudaStream_t st = bc_get_stream();
    float inv_cs = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    const bool wide = bc_wide_suffix;
    const bool vectors = !wide && (M <= 8 || bc_verifying);
    // With just 40 decay/beta rows a four-warp block would occupy only
    // ten SMs. Spread those long dot products, preserving the lane order.
    const int threads = !IS_FP8 && N <= 64 ? 32 : 128;
    const int blocks = (N + threads / 32 - 1) / (threads / 32);
    if (vectors && (K % (IS_FP8 ? 16 : 8) || ((uintptr_t)X | (uintptr_t)W) % 16)) {
        bc_gemv_tail_kernel<IS_FP8, OUT_F32, APPLY_ACT><<<dim3(blocks, M), threads, 0, st>>>(
            X, W, W_scale, Y, N, K, clamp_scale, inv_cs);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (!vectors) {
        if constexpr (!IS_FP8 && !OUT_F32 && !APPLY_ACT) {
            if (K == 5632 && ((N == 40 && M <= 1024) || (N == 136 && M <= 256)) &&
                !(((uintptr_t)X | (uintptr_t)W | (uintptr_t)Y) & 3)) {
                bc_skinny_bf16_kernel<<<dim3((M + 15) / 16, N / 8), 32, 0, st>>>(
                    (const uint32_t*)X, (const uint32_t*)W, (__nv_bfloat162*)Y, M, N);
                return cudaGetLastError() == cudaSuccess ? 0 : -1;
            }
        }
        if constexpr (IS_FP8 && !OUT_F32) {
            if (N % 128 == 0 && K % 128 == 0 &&
                !(((uintptr_t)X | (uintptr_t)W | (uintptr_t)W_scale | (uintptr_t)Y) & 15u)) {
                if (M <= 32) {
                    return short_linear<16, 32, 128, 16, 16, APPLY_ACT>(
                        X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                }
                if (M <= 96) {
                    return short_linear<32, 64, 128, 32, 16, APPLY_ACT>(
                        X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                }
                if (M <= 128) {
                    return short_linear<128, 64, 128, 32, 32, APPLY_ACT>(
                        X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                }
                if (M <= 192) {
                    return short_linear<64, 128, 128, 32, 32, APPLY_ACT>(
                        X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                }
                // Wider output tiles pay off on medium batches with
                // a short final strip. Keep the existing kernel for
                // nearly full strips and the large-prompt TMA path.
                if (M > 256 && M <= 640 && (M - 1) % 128 < 96) {
                    if constexpr (!APPLY_ACT) {
                        if (N == 5632) {
                            return short_linear<128, 128, 64, 64, 32, false, true>(
                                X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                        }
                    }
                    return short_linear<128, 128, 64, 64, 32, APPLY_ACT>(
                        X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                }
            }
        }
        // Keep the exact k16 reduction sequence, including narrow suffixes
        // that must match a tensor-core cold prefill.
        if (M <= 16 && N % 64 == 0 && K % 64 == 0) {
            bc_prefill_mma_kernel<16, 64, 64, 16, 16, IS_FP8, APPLY_ACT, OUT_F32>
                <<<dim3(1, N/64), 128, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
            return cudaGetLastError() == cudaSuccess ? 0 : -1;
        }
        if (M <= 32 && N % 64 == 0 && K % 64 == 0) {
            bc_prefill_mma_kernel<32, 64, 64, 32, 32, IS_FP8, APPLY_ACT, OUT_F32>
                <<<dim3(1, N/64), 64, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
            return cudaGetLastError() == cudaSuccess ? 0 : -1;
        }
        if (M <= 192 && N % 64 == 0 && K % 64 == 0) {
            bc_prefill_mma_kernel<64, 64, 64, 32, 32, IS_FP8, APPLY_ACT, OUT_F32>
                <<<dim3((M+63)/64, N/64), 128, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
            return cudaGetLastError() == cudaSuccess ? 0 : -1;
        }
        if constexpr (IS_FP8 && !OUT_F32) {
            // Require enough full tiles for the 512-thread blocks.
            int minimum = APPLY_ACT || K < 1536 ? 2048 : (N >= 2048 && K >= 4096 ? 512 : 1024);
            if (M >= minimum && N >= 1536 && K >= 640 && N % 128 == 0 && K % 64 == 0 &&
                !((uintptr_t)X & 15u)) {
                if constexpr (!APPLY_ACT) {
                    if (N == 5632 && !((uintptr_t)Y & 15u)) {
                        return large_linear<false, true>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
                    }
                }
                return large_linear<APPLY_ACT, false>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs, st);
            }
        }
        if (M >= 193 && N % 64 == 0 && K % 64 == 0) {
            // The wider K tile reuses a 128-row activation strip. Two
            // 64-column blocks can independently read that same strip.
            int tiles = (M+127) / 128;
            int strip = tiles > 8 ? 8 : tiles;
            dim3 grid(strip, N/64, (tiles + strip - 1)/strip);
            if constexpr (!OUT_F32 && !APPLY_ACT) {
                if (N == 5632 && M >= 256 && !((uintptr_t)Y & 15u)) {
                    bc_prefill_mma_kernel<128, 64, 64, 64, 32, IS_FP8, false, false, true>
                        <<<grid, 128, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
                    return cudaGetLastError() == cudaSuccess ? 0 : -1;
                }
            }
            bc_prefill_mma_kernel<128, 64, 64, 64, 32, IS_FP8, APPLY_ACT, OUT_F32>
                <<<grid, 128, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
            return cudaGetLastError() == cudaSuccess ? 0 : -1;
        }
    }
    if (vectors) {
        if constexpr (IS_FP8) {
            // Check the candidate rows in one pass over the weights.
            // Share the same activation lanes across adjacent outputs,
            // keeping the order of each dot product and warp reduction.
            if (M >= 5 && M <= 8 && N >= 1024 && N % 8 == 0) {
                auto exact = [&](auto height) {
                    constexpr int rows = decltype(height)::value;
                    constexpr int channels = 4;
                    constexpr int threads = rows == 5 || rows == 8 ? 128 : 256;
                    constexpr int cols = channels * (threads / 32);
                    bc_gemv_channels<rows, channels, false, OUT_F32, APPLY_ACT>
                        <<<dim3(1, (N + cols - 1) / cols), threads, 0, st>>>(
                            X, (const uint8_t*)W, W_scale, Y, N, K, clamp_scale, inv_cs, M);
                    return cudaGetLastError() == cudaSuccess ? 0 : -1;
                };
                switch (M) {
                    case 5: return exact(std::integral_constant<int, 5>{});
                    case 6: return exact(std::integral_constant<int, 6>{});
                    case 7: return exact(std::integral_constant<int, 7>{});
                    case 8: return exact(std::integral_constant<int, 8>{});
                }
            }
            // Keep a full 8x2 group when possible. Four channels per
            // warp let us include leftover rows in the same launch.
            if (N >= 1024 && N % 2 == 0 && M % 8 == 0) {
                bc_gemv_channels<8, 2, false, OUT_F32, APPLY_ACT>
                    <<<dim3(M / 8, (N + 7) / 8), 128, 0, st>>>(
                        X, (const uint8_t*)W, W_scale, Y, N, K, clamp_scale, inv_cs, M);
                return cudaGetLastError() == cudaSuccess ? 0 : -1;
            }
            if (N >= 1024 && N % 4 == 0 && M >= 4) {
                const dim3 grid((M + 3) / 4, (N + 15) / 16);
                if (M % 4) {
                    bc_gemv_channels<4, 4, true, OUT_F32, APPLY_ACT><<<grid, 128, 0, st>>>(
                        X, (const uint8_t*)W, W_scale, Y, N, K, clamp_scale, inv_cs, M);
                } else {
                    bc_gemv_channels<4, 4, false, OUT_F32, APPLY_ACT><<<grid, 128, 0, st>>>(
                        X, (const uint8_t*)W, W_scale, Y, N, K, clamp_scale, inv_cs, M);
                }
                return cudaGetLastError() == cudaSuccess ? 0 : -1;
            }
        }
        // Other shapes can leave at most seven rows for the exact tail.
        if (M > 8 && N > 64) {
            int full = M / 8;
            bc_gemv_small_kernel<8, IS_FP8, OUT_F32, APPLY_ACT, true>
                <<<dim3(full, blocks), threads, 0, st>>>(X, W, W_scale, Y, N, K, clamp_scale, inv_cs);
            if (cudaGetLastError() != cudaSuccess) return -1;
            M -= full * 8;
            if (!M) return 0;
            X += (int64_t)full * 8 * K;
            Y = (uint8_t*)Y + (int64_t)full * 8 * N * (OUT_F32 ? sizeof(float) : sizeof(__nv_bfloat16));
        }
        // Each width has an exact register tile. This removes bounds checks
        // on every FMA and avoids loading activations for unused rows.
        const int rows = N <= 64 ? 1 : M;
        const dim3 grid(blocks, M / rows);
        auto launch = [&](auto count) {
            bc_gemv_small_kernel<decltype(count)::value, IS_FP8, OUT_F32, APPLY_ACT>
                <<<grid, threads, 0, st>>>(X, W, W_scale, Y, N, K, clamp_scale, inv_cs);
        };
        switch (rows) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}); break;
        }
    } else {
        dim3 grid((M + 63) / 64, (N + 63) / 64);
        bc_gemm_mma_kernel<IS_FP8, OUT_F32, APPLY_ACT><<<grid, 128, 0, st>>>(X, W, W_scale, Y, M, N, K, clamp_scale, inv_cs);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// ============================================================================
// 3. Standalone ClampedReLU2(clamp_scale)
// ============================================================================

__global__ void bc_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int64_t n,
    float clamp_scale,
    float inv_clamp_scale
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float y = bc_clamped_relu2_f32(__bfloat162float(X[i]), clamp_scale, inv_clamp_scale);
        Y[i] = __float2bfloat16_rn(y);
    }
}

// ============================================================================
// 4. Exact Mistral 5 Router: FP32 GateLinear + sigmoid_bias_topk (logit space)
//    Matches vLLM moe.py:
//      logits = x_bf16 @ gate_bf16.T  (strict FP32 dot product!)
//      keys = logits + router_biases  (logit space)
//      topk_ids = topk(keys, K=10)    (lower expert id wins exact ties)
//      weights = sigmoid(logits[topk_ids])
//      weights = weights / sum(weights) * routed_scale (3.16)
// ============================================================================

__global__ void bc_sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int32_t M,
    int32_t num_experts,
    int32_t topk,
    float routed_scale
) {
    int32_t tok = (int32_t)blockIdx.x;
    if (tok >= M) return;
    int tid = (int)threadIdx.x; // 128 threads, handles up to 512+ experts in shared memory

    __shared__ float s_keys[512];
    __shared__ float s_logits[512];
    __shared__ int32_t s_best_id[16];
    __shared__ float s_best_w[16];

    const float* row = logits + (int64_t)tok * num_experts;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float lg = row[e];
        float ky = bias ? (lg + bias[e]) : lg;
        if (ky != ky) ky = INFINITY; // match vLLM NaN handling
        s_logits[e] = lg;
        s_keys[e] = ky;
    }
    __syncthreads();

    // Sequential top-K extraction across 128 threads (K=10 -> 10 fast reductions, exact tie break!)
    __shared__ float s_val[4];
    __shared__ int32_t s_idx[4];
    int warp = tid >> 5;
    int lane = tid & 31;

    for (int k = 0; k < topk; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_e = num_experts;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            float v = s_keys[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        // Warp reduction
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_e;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_val[0];
            int32_t be = s_idx[0];
            for (int w = 1; w < 4; ++w) {
                if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < be)) {
                    bv = s_val[w];
                    be = s_idx[w];
                }
            }
            s_best_id[k] = be;
            s_best_w[k] = bc_sigmoid_f32(s_logits[be]);
            s_keys[be] = -INFINITY; // mask out selected expert
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) sum += s_best_w[k];
        float inv_sum = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[(int64_t)tok * topk + k] = s_best_id[k];
            out_wts[(int64_t)tok * topk + k] = s_best_w[k] * inv_sum;
        }
    }
}

// ============================================================================
// 5. Local Argmax on FP32 Logits (returns (max_val, global_id) per token for TP4)
// ============================================================================

__global__ void bc_argmax_local_f32_kernel(
    const float* __restrict__ logits,
    int32_t M,
    int32_t local_vocab,
    int32_t vocab_offset,
    float* __restrict__ out_max_val,
    int32_t* __restrict__ out_global_id
) {
    int32_t tok = (int32_t)blockIdx.x;
    if (tok >= M) return;
    const float* row = logits + (int64_t)tok * local_vocab;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        out_max_val[tok] = bv;
        out_global_id[tok] = vocab_offset + bi;
    }
}

extern "C" {

int32_t bc_linear(
    uint64_t d_x_bf16, uint64_t d_w, uint64_t d_w_scale_f32, uint64_t d_y_bf16,
    int32_t m, int32_t n, int32_t k
) {
    if (d_w_scale_f32 == 0) {
        return dispatch_linear<false, false, false>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, nullptr, (void*)d_y_bf16, m, n, k, 0.0f);
    } else {
        return dispatch_linear<true, false, false>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, (const float*)d_w_scale_f32, (void*)d_y_bf16, m, n, k, 0.0f);
    }
}

int32_t bc_linear_f32(
    uint64_t d_x_bf16, uint64_t d_w, uint64_t d_w_scale_f32, uint64_t d_y_f32,
    int32_t m, int32_t n, int32_t k
) {
    if (d_w_scale_f32 == 0) {
        return dispatch_linear<false, true, false>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, nullptr, (void*)d_y_f32, m, n, k, 0.0f);
    } else {
        return dispatch_linear<true, true, false>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, (const float*)d_w_scale_f32, (void*)d_y_f32, m, n, k, 0.0f);
    }
}

int32_t bc_linear_clamped_relu2(
    uint64_t d_x_bf16, uint64_t d_w, uint64_t d_w_scale_f32, uint64_t d_y_bf16,
    int32_t m, int32_t n, int32_t k, float clamp_scale
) {
    if (d_w_scale_f32 == 0) {
        return dispatch_linear<false, false, true>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, nullptr, (void*)d_y_bf16, m, n, k, clamp_scale);
    } else {
        return dispatch_linear<true, false, true>((const __nv_bfloat16*)d_x_bf16, (const void*)d_w, (const float*)d_w_scale_f32, (void*)d_y_bf16, m, n, k, clamp_scale);
    }
}

int32_t bc_clamped_relu2(uint64_t d_x_bf16, uint64_t d_y_bf16, int64_t n, float clamp_scale) {
    int blocks = (int)((n + 255) / 256);
    bc_clamped_relu2_kernel<<<blocks, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_x_bf16, (__nv_bfloat16*)d_y_bf16, n, clamp_scale, 1.0f / clamp_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_select_experts(
    uint64_t d_logits_scratch_f32, uint64_t d_bias_f32,
    uint64_t d_out_ids_i32, uint64_t d_out_wts_f32,
    int32_t m, int32_t num_experts, int32_t topk, float routed_scale
) {
    bc_sigmoid_bias_topk_kernel<<<m, 128, 0, bc_get_stream()>>>(
        (const float*)d_logits_scratch_f32, (const float*)d_bias_f32,
        (int32_t*)d_out_ids_i32, (float*)d_out_wts_f32,
        m, num_experts, topk, routed_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_router_topk(
    uint64_t d_x_bf16, uint64_t d_gate_w_bf16, uint64_t d_bias_f32,
    uint64_t d_logits_scratch_f32, uint64_t d_out_ids_i32, uint64_t d_out_wts_f32,
    int32_t m, int32_t h, int32_t num_experts, int32_t topk, float routed_scale
) {
    // Strict FP32 router matmul (GateLinear force_fp32_compute=True)
    if (dispatch_linear<false, true, false>(
            (const __nv_bfloat16*)d_x_bf16, (const void*)d_gate_w_bf16, nullptr,
            (void*)d_logits_scratch_f32, m, num_experts, h, 0.0f) != 0) {
        return -1;
    }
    return bc_select_experts(d_logits_scratch_f32, d_bias_f32, d_out_ids_i32, d_out_wts_f32,
                             m, num_experts, topk, routed_scale);
}

int32_t bc_argmax_local_f32(
    uint64_t d_logits_f32, int32_t m, int32_t local_vocab, int32_t vocab_offset,
    uint64_t d_out_max_f32, uint64_t d_out_id_i32
) {
    bc_argmax_local_f32_kernel<<<m, 256, 0, bc_get_stream()>>>(
        (const float*)d_logits_f32, m, local_vocab, vocab_offset,
        (float*)d_out_max_f32, (int32_t*)d_out_id_i32);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"

#include "bc_draft.cuh"
