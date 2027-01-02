// BloodChonk — Blackwell sm_121a Native MXFP4 (E2M1 x UE8M0) Latent MoE kernels.
// Architecture: 512 experts, top_k=10, latent_dim=1536, expert_hidden_dim=7168 (TP4 -> 1792/Spark),
// non-gated ClampedReLU2(16.0) activation.
// Exact OCP MXFP4 packing: low nibble = even col, high nibble = odd col, 1 UE8M0 scale byte per 32 cols.
//
// Single-token decode streams the active experts. Multi-token calls group
// assignments by expert. Tensor-core tiles share 16 to 128 rows per CTA.

#include "bc_common.cuh"
#include "bc_unpack.cuh"
#include <algorithm>
#include <type_traits>

extern "C" cudaStream_t bc_get_stream();

static constexpr int BC_MOE_MAX_EXPERTS = 512;
static constexpr int BC_MOE_MAX_M = 16384;
static constexpr int BC_MOE_MAX_PAIRS = BC_MOE_MAX_M * 10;
// Only 9..32 token batches can use a smaller tile (16 rows).
// Even with no sharing, those need at most 320 descriptors.
static constexpr int BC_EXPERT_TILE = 32;
static constexpr int BC_MOE_TILES = BC_MOE_MAX_EXPERTS + BC_MOE_MAX_PAIRS / BC_EXPERT_TILE;

struct MoeGroupScratch {
    bool     ready = false;
    int32_t* d_uniq_exp = nullptr;  // [BC_MOE_TILES]
    int32_t* d_exp_off  = nullptr;  // [BC_MOE_TILES+1]
    int32_t* d_pair_idx = nullptr;  // [BC_MOE_MAX_PAIRS]
    int32_t* d_num_uniq = nullptr;  // [1]
    float*   d_pair_lat = nullptr;  // [BC_MOE_MAX_PAIRS * 1536], deterministic slot reduction
};

static MoeGroupScratch g_moe_sc;

static int ensure_moe_scratch(int32_t m, int32_t n_latent) {
    if (m > BC_MOE_MAX_M || n_latent > 1536) return -1;
    if (g_moe_sc.ready) return 0;
    if (cudaMalloc(&g_moe_sc.d_uniq_exp, BC_MOE_TILES * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_exp_off,  (BC_MOE_TILES + 1) * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_pair_idx, BC_MOE_MAX_PAIRS * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_num_uniq, sizeof(int32_t)) != cudaSuccess) return -1;
    g_moe_sc.ready = true;
    return 0;
}

// ============================================================================
// 0. 1-Block GPU Expert-Grouping CSR Kernel (runs in < 3 us for M <= 64!)
// ============================================================================

__global__ void bc_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_pairs, int tile_shift,
    int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ pair_idx,
    int32_t* __restrict__ num_uniq_out
) {
    // One lane per expert. Both prefix sums fit in a single 32-bit scan:
    // low 18 bits count routed pairs, higher bits count grouped tiles.
    constexpr int shift = 18;
    constexpr int step = 1 << shift;
    static_assert(BC_MOE_TILES < (1 << (31 - shift)));
    static_assert(BC_MOE_MAX_PAIRS < step);
    __shared__ int32_t cursor[BC_MOE_MAX_EXPERTS];
    __shared__ int32_t totals[BC_MOE_MAX_EXPERTS / 32];
    int e = threadIdx.x;
    int lane = e & 31, warp = e >> 5;
    cursor[e] = 0;
    __syncthreads();
    for (int p = e; p < total_pairs; p += BC_MOE_MAX_EXPERTS) {
        unsigned id = topk_ids[p];
        if (id < BC_MOE_MAX_EXPERTS) atomicAdd(&cursor[id], 1);
    }
    __syncthreads();
    int count = cursor[e];
    // Give each tile of rows its own CTA range. Hot experts can
    // occupy multiple SMs and consecutive groups share weights via L2.
    int tiles = (count + (1 << tile_shift) - 1) >> tile_shift;
    int own = count + tiles * step;
    int prefix = own;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        int prev = __shfl_up_sync(0xffffffff, prefix, i);
        if (lane >= i) prefix += prev;
    }
    if (lane == 31) totals[warp] = prefix;
    __syncthreads();
    if (warp == 0) {
        int v = lane < BC_MOE_MAX_EXPERTS / 32 ? totals[lane] : 0;
        #pragma unroll
        for (int i = 1; i < BC_MOE_MAX_EXPERTS / 32; i <<= 1) {
            int prev = __shfl_up_sync(0xffffffff, v, i);
            if (lane >= i) v += prev;
        }
        if (lane < BC_MOE_MAX_EXPERTS / 32) totals[lane] = v;
        if (lane == BC_MOE_MAX_EXPERTS / 32 - 1) {
            *num_uniq_out = v >> shift;
            exp_off[v >> shift] = v & (step - 1);
        }
    }
    __syncthreads();
    if (count) {
        int off = prefix - own + (warp ? totals[warp - 1] : 0);
        cursor[e] = off & (step - 1);
        for (int j = 0; j < tiles; ++j) {
            uniq_exp[(off >> shift) + j] = e;
            exp_off[(off >> shift) + j] = (off & (step - 1)) + (j << tile_shift);
        }
    }
    __syncthreads();
    for (int p = e; p < total_pairs; p += BC_MOE_MAX_EXPERTS) {
        unsigned id = topk_ids[p];
        if (id < BC_MOE_MAX_EXPERTS) pair_idx[atomicAdd(&cursor[id], 1)] = p;
    }
}

// Keep the ten slot FMAs dependent, but expose every source address
// immediately so weight and contribution loads can run together.
__global__ void bc_ten_slots_kernel(
    const float* __restrict__ slots, const float* __restrict__ weights, __nv_bfloat16* __restrict__ out
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y, first = row * 10;
    float total = 0.0f;
    #pragma unroll
    for (int j = 0; j < 10; ++j)
        total = fmaf(weights[first+j], slots[(first+j)*1536 + col], total);
    out[row*1536 + col] = __float2bfloat16_rn(total);
}

// Deterministic slot-order reduction: matches M=1 bc_moe_mxfp4_down_accum_kernel bit-for-bit!
__global__ void bc_moe_reduce_slots_kernel(
    const float* __restrict__ pair_lat,
    const float* __restrict__ topk_wts,
    __nv_bfloat16* __restrict__ out_lat,
    int32_t M,
    int32_t topk,
    int32_t N_latent
) {
    int32_t row = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    int32_t tok = (int32_t)blockIdx.y;
    if (tok >= M || row >= N_latent) return;
    float total = 0.0f;
    for (int32_t slot = 0; slot < topk; ++slot) {
        int32_t pair = tok * topk + slot;
        total = fmaf(topk_wts[pair], pair_lat[(int64_t)pair * N_latent + row], total);
    }
    out_lat[(int64_t)tok * N_latent + row] = __float2bfloat16_rn(total);
}

// ============================================================================
// 1. M == 1 Direct MXFP4 Up + Fused ClampedReLU2(16.0) (__ldcs streaming weights)
// ============================================================================

// Decode keeps the original FP32 dot and applies the E8M0 scale *after*
// the eight products. Only conversion of the E2M1 inputs is vectorized.
// The family-specific instruction unpacks two nibbles to a half2.
// Every E2M1 value, including signed zero, is exact in FP16 and FP32.
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300
__device__ __forceinline__ void bc_decode_octet(uint32_t p, float (&out)[8]) {
    uint32_t r[4];
    asm("{ .reg .b8 a, b, c, d;\n"
        "  mov.b32 {a,b,c,d}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, a;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, c;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, d;\n"
        "}" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&r[i]));
        out[2*i] = pair.x;
        out[2*i + 1] = pair.y;
    }
}
#else
__device__ __forceinline__ void bc_decode_octet(uint32_t p, float (&out)[8]) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint2 raw = bc_e2m1_quad(p >> (j * 16));
        float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        out[j*4] = x.x; out[j*4+1] = x.y;
        out[j*4+2] = y.x; out[j*4+3] = y.y;
    }
}
#endif

#include "bc_moe_tp4.cuh"

__global__ void bc_moe_mxfp4_up_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sf,
    __nv_bfloat16* __restrict__ out_act,
    int32_t M,
    int32_t topk,
    int32_t N_local,
    int32_t K,
    float clamp_scale,
    float inv_clamp_scale
) {
    extern __shared__ __nv_bfloat16 s_x[]; // [K] BF16

    const int32_t pair_id = (int32_t)blockIdx.y;
    if (pair_id >= M * topk) return;
    const int32_t tok = pair_id / topk;
    const int32_t exp_id = topk_ids[pair_id];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + warp;

    const __nv_bfloat16* xrow = x_latent + (int64_t)tok * K;
    for (int32_t i = tid; i < K; i += 128) {
        s_x[i] = xrow[i];
    }
    __syncthreads();

    if (row >= N_local || exp_id < 0) return;

    const int32_t K_bytes = K >> 1;
    const int32_t K_blks  = K >> 5;
    const uint8_t* w_row  = w1_u8 + ((int64_t)exp_id * N_local + row) * K_bytes;
    const uint8_t* sf_row = w1_sf + ((int64_t)exp_id * N_local + row) * K_blks;

    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;

    float acc = 0.0f;
    #pragma unroll 2
    for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
        int32_t blk = b0 + blk_in_warp;
        if (blk < K_blks) {
            uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
            float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
            int32_t k_off = blk * 32 + sub * 8;

            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(s_x + k_off);
            float2 x0 = __bfloat1622float2(xp[0]);
            float2 x1 = __bfloat1622float2(xp[1]);
            float2 x2 = __bfloat1622float2(xp[2]);
            float2 x3 = __bfloat1622float2(xp[3]);

            float d = 0.0f;
            float values[8];
            bc_decode_octet(packed, values);
            d = fmaf(values[0], x0.x, d);
            d = fmaf(values[1], x0.y, d);
            d = fmaf(values[2], x1.x, d);
            d = fmaf(values[3], x1.y, d);
            d = fmaf(values[4], x2.x, d);
            d = fmaf(values[5], x2.y, d);
            d = fmaf(values[6], x3.x, d);
            d = fmaf(values[7], x3.y, d);
            acc = fmaf(d, scale, acc);
        }
    }

    float sum = bc_warp_sum(acc);
    if (lane == 0) {
        float y = bc_clamped_relu2_f32(sum, clamp_scale, inv_clamp_scale);
        out_act[(int64_t)pair_id * N_local + row] = __float2bfloat16_rn(y);
    }
}

// ============================================================================
// 2. M > 1 Expert-Grouped MXFP4 Up + Fused ClampedReLU2(16.0)
//    Share weights across routes to the same expert.
// ============================================================================

// The 1536 and 1792 input columns divide exactly into 6 or 7 warp
// iterations. Every lane consumes a contiguous octet in each step.
template<bool UP, int ITEMS, bool ShortGroup = false>
__device__ __forceinline__ void bc_expert_dot(
    const __nv_bfloat16* x, const int* pairs, const uint8_t* raw, const uint8_t* sf, void* y,
    int row, int lane, float clamp, float inv) {
    constexpr int K = UP ? 1536 : 1792, N = UP ? 1792 : 1536;
    float sums[ITEMS] = {};
    const uint4* src[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int p = pairs[i];
        src[i] = reinterpret_cast<const uint4*>(x + (UP ? p / 10 : p) * K) + lane;
    }
    const uint32_t* w = reinterpret_cast<const uint32_t*>(raw) + lane;
    constexpr int unroll = ShortGroup ? 2 : (UP ? 6 : 7);
    #pragma unroll unroll
    for (int j = 0; j < K/256; ++j) {
        uint32_t packed = __ldcs(w + j * 32);
        const uint8_t* sc = sf + j * 8 + (lane >> 2);
        float scale = bc_ue8m0_to_f32(ShortGroup ? __ldcs(sc) : *sc);
        float v[8];
        bc_decode_octet(packed, v);
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            uint4 vec = src[i][j * 32];
            const auto* a = reinterpret_cast<const __nv_bfloat162*>(&vec);
            float d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float2 p = __bfloat1622float2(a[r]);
                d = fmaf(v[2*r], p.x, d);
                d = fmaf(v[2*r + 1], p.y, d);
            }
            sums[i] = fmaf(d, scale, sums[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        float val = bc_warp_sum(sums[i]);
        if (!lane) {
            int pos = pairs[i] * N + row;
            if constexpr (UP) ((__nv_bfloat16*)y)[pos] = __float2bfloat16_rn(bc_clamped_relu2_f32(val, clamp, inv));
            else ((float*)y)[pos] = val;
        }
    }
}

// TP4 single-token and short verifier shapes. Each warp owns one
// output. A pair of routes to the same expert shares every unpack.
template<bool Direct, bool Mapped>
__global__ void __launch_bounds__(Direct ? 128 : 256) bc_moe_up_tp4_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ experts,
    const int* __restrict__ offsets, const int* __restrict__ pairs, const int* __restrict__ groups,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ sf, void* __restrict__ out,
    float clamp, float inv, const uint16_t* __restrict__ map, const int* __restrict__ enable) {
    int u = blockIdx.y;
    if (!Direct && u >= *groups) return;
    int row = blockIdx.x * (Direct ? 4 : 8) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int base = experts[u] * 1792;
    if constexpr (Mapped) {
        // Map whole warps to the original W1 row. A skipped column has
        // zero weight for every W2 output, including signed FP4 zeros.
        if (*enable) {
            uint16_t tag = map[base + row];
            if (tag & 0x8000) return;
            row = tag & 0x7fff;
        }
    }
    int r = base + row;
    const auto* weights = w + r * (1536 / 2);
    const auto* scales = sf + r * (1536 / 32);
    if constexpr (Direct) {
        bc_expert_dot<true, 1>(x, &u, weights, scales, out, row, lane, clamp, inv);
    } else {
        int i = offsets[u], end = offsets[u+1];
        for (; i + 2 <= end; i += 2) {
            bc_expert_dot<true, 2, true>(x, pairs + i, weights, scales, out, row, lane, clamp, inv);
        }
        if (i < end) bc_expert_dot<true, 1, true>(x, pairs + i, weights, scales, out, row, lane, clamp, inv);
    }
}

template<bool UP>
__global__ void bc_decode_expert_group(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ experts,
    const int* __restrict__ offsets, const int* __restrict__ pairs, const int* __restrict__ count,
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ sf, void* __restrict__ y,
    float clamp, float inv) {
    constexpr int K = UP ? 1536 : 1792, N = UP ? 1792 : 1536;
    int u = blockIdx.y;
    if (u >= *count) return;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    // A few pairs can share each unpacked weight without changing the
    // sequence of FMAs. The best group on the measured routes was five.
    int at = offsets[u], end = offsets[u + 1];
    int expert_row = experts[u] * N + row;
    auto weights = w + expert_row * (K/2);
    auto scale = sf + expert_row * (K/32);
    while (end - at >= 5) {
        bc_expert_dot<UP, 5>(x, pairs + at, weights, scale, y, row, lane, clamp, inv);
        at += 5;
    }
    if (end - at == 4) {
        bc_expert_dot<UP, 4>(x, pairs + at, weights, scale, y, row, lane, clamp, inv);
    } else if (end - at == 3) {
        bc_expert_dot<UP, 3>(x, pairs + at, weights, scale, y, row, lane, clamp, inv);
    } else if (end - at == 2) {
        bc_expert_dot<UP, 2>(x, pairs + at, weights, scale, y, row, lane, clamp, inv);
    } else if (end - at == 1) {
        bc_expert_dot<UP, 1>(x, pairs + at, weights, scale, y, row, lane, clamp, inv);
    }
}

__global__ void bc_moe_mxfp4_up_grouped_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ pair_idx,
    const int32_t* __restrict__ num_uniq,
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sf,
    __nv_bfloat16* __restrict__ out_act,
    int32_t topk,
    int32_t N_local,
    int32_t K,
    float clamp_scale,
    float inv_clamp_scale
) {
    const int32_t u = (int32_t)blockIdx.y;
    if (u >= *num_uniq) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + warp;
    if (row >= N_local) return;

    const int32_t exp_id = uniq_exp[u];
    const int32_t beg = exp_off[u];
    const int32_t end = exp_off[u + 1];

    const int32_t K_bytes = K >> 1;
    const int32_t K_blks  = K >> 5;
    const uint8_t* w_row  = w1_u8 + ((int64_t)exp_id * N_local + row) * K_bytes;
    const uint8_t* sf_row = w1_sf + ((int64_t)exp_id * N_local + row) * K_blks;

    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;

    // Process all pairs hitting this expert in register tiles of 4!
    for (int32_t b_beg = beg; b_beg < end; b_beg += 4) {
        int32_t b_cnt = (end - b_beg < 4) ? (end - b_beg) : 4;
        int32_t p0 = pair_idx[b_beg];
        int32_t p1 = (b_cnt > 1) ? pair_idx[b_beg + 1] : p0;
        int32_t p2 = (b_cnt > 2) ? pair_idx[b_beg + 2] : p0;
        int32_t p3 = (b_cnt > 3) ? pair_idx[b_beg + 3] : p0;

        const __nv_bfloat16* x0p = x_latent + (int64_t)(p0 / topk) * K;
        const __nv_bfloat16* x1p = x_latent + (int64_t)(p1 / topk) * K;
        const __nv_bfloat16* x2p = x_latent + (int64_t)(p2 / topk) * K;
        const __nv_bfloat16* x3p = x_latent + (int64_t)(p3 / topk) * K;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #pragma unroll 2
        for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
            int32_t blk = b0 + blk_in_warp;
            if (blk < K_blks) {
                uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
                float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
                float values[8];
                bc_decode_octet(packed, values);

                int32_t k_off = blk * 32 + sub * 8;
                auto dot8 = [&](const __nv_bfloat16* xp_row, float a) -> float {
                    uint4 xv = *reinterpret_cast<const uint4*>(xp_row + k_off);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 f0 = __bfloat1622float2(xp[0]);
                    float2 f1 = __bfloat1622float2(xp[1]);
                    float2 f2 = __bfloat1622float2(xp[2]);
                    float2 f3 = __bfloat1622float2(xp[3]);
                    float d = 0.0f;
                    d = fmaf(values[0], f0.x, d); d = fmaf(values[1], f0.y, d);
                    d = fmaf(values[2], f1.x, d); d = fmaf(values[3], f1.y, d);
                    d = fmaf(values[4], f2.x, d); d = fmaf(values[5], f2.y, d);
                    d = fmaf(values[6], f3.x, d); d = fmaf(values[7], f3.y, d);
                    return fmaf(d, scale, a);
                };

                acc0 = dot8(x0p, acc0);
                if (b_cnt > 1) acc1 = dot8(x1p, acc1);
                if (b_cnt > 2) acc2 = dot8(x2p, acc2);
                if (b_cnt > 3) acc3 = dot8(x3p, acc3);
            }
        }

        float s0 = bc_warp_sum(acc0);
        if (lane == 0) out_act[(int64_t)p0 * N_local + row] = __float2bfloat16_rn(bc_clamped_relu2_f32(s0, clamp_scale, inv_clamp_scale));
        if (b_cnt > 1) {
            float s1 = bc_warp_sum(acc1);
            if (lane == 0) out_act[(int64_t)p1 * N_local + row] = __float2bfloat16_rn(bc_clamped_relu2_f32(s1, clamp_scale, inv_clamp_scale));
        }
        if (b_cnt > 2) {
            float s2 = bc_warp_sum(acc2);
            if (lane == 0) out_act[(int64_t)p2 * N_local + row] = __float2bfloat16_rn(bc_clamped_relu2_f32(s2, clamp_scale, inv_clamp_scale));
        }
        if (b_cnt > 3) {
            float s3 = bc_warp_sum(acc3);
            if (lane == 0) out_act[(int64_t)p3 * N_local + row] = __float2bfloat16_rn(bc_clamped_relu2_f32(s3, clamp_scale, inv_clamp_scale));
        }
    }
}

// ============================================================================
// 3. M == 1 Direct MXFP4 Down + Fused Weighted Accum (__ldcs streaming weights)
// ============================================================================

__global__ void bc_moe_mxfp4_down_accum_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sf,
    __nv_bfloat16* __restrict__ out_lat,
    int32_t M,
    int32_t topk,
    int32_t N_latent,
    int32_t K_local
) {
    extern __shared__ __nv_bfloat16 s_act[]; // [K_local] BF16

    const int32_t tok = (int32_t)blockIdx.y;
    if (tok >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + warp;

    const int32_t K_bytes = K_local >> 1;
    const int32_t K_blks  = K_local >> 5;
    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;

    float total_acc = 0.0f;

    for (int32_t slot = 0; slot < topk; ++slot) {
        int32_t exp_id = topk_ids[(int64_t)tok * topk + slot];
        float rw = topk_wts[(int64_t)tok * topk + slot];

        const __nv_bfloat16* arow = act + ((int64_t)tok * topk + slot) * K_local;
        for (int32_t i = tid; i < K_local; i += 128) {
            s_act[i] = arow[i];
        }
        __syncthreads();

        if (row < N_latent && exp_id >= 0) {
            const uint8_t* w_row  = w2_u8 + ((int64_t)exp_id * N_latent + row) * K_bytes;
            const uint8_t* sf_row = w2_sf + ((int64_t)exp_id * N_latent + row) * K_blks;

            float exp_acc = 0.0f;
            #pragma unroll 2
            for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
                int32_t blk = b0 + blk_in_warp;
                if (blk < K_blks) {
                    uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
                    float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
                    int32_t k_off = blk * 32 + sub * 8;

                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(s_act + k_off);
                    float2 a0 = __bfloat1622float2(ap[0]);
                    float2 a1 = __bfloat1622float2(ap[1]);
                    float2 a2 = __bfloat1622float2(ap[2]);
                    float2 a3 = __bfloat1622float2(ap[3]);

                    float d = 0.0f;
                    float values[8];
                    bc_decode_octet(packed, values);
                    d = fmaf(values[0], a0.x, d);
                    d = fmaf(values[1], a0.y, d);
                    d = fmaf(values[2], a1.x, d);
                    d = fmaf(values[3], a1.y, d);
                    d = fmaf(values[4], a2.x, d);
                    d = fmaf(values[5], a2.y, d);
                    d = fmaf(values[6], a3.x, d);
                    d = fmaf(values[7], a3.y, d);
                    exp_acc = fmaf(d, scale, exp_acc);
                }
            }
            float exp_sum = bc_warp_sum(exp_acc);
            if (lane == 0) total_acc = fmaf(rw, exp_sum, total_acc);
        }
        __syncthreads();
    }

    if (row < N_latent && lane == 0) {
        out_lat[(int64_t)tok * N_latent + row] = __float2bfloat16_rn(total_acc);
    }
}

// ============================================================================
// 4. M > 1 Expert-Grouped MXFP4 Down (Zero-Atomic, Bit-Exact with M=1!)
//    Loads each unique active expert's w2 ONCE per batch of up to 4 pairs,
//    writes exact pair sums to pair_lat[pair, row], then deterministic slot reduction!
// ============================================================================

__global__ void bc_moe_mxfp4_down_grouped_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ pair_idx,
    const int32_t* __restrict__ num_uniq,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_sf,
    float* __restrict__ pair_lat_f32,
    int32_t N_latent,
    int32_t K_local
) {
    const int32_t u = (int32_t)blockIdx.y;
    if (u >= *num_uniq) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = (int32_t)blockIdx.x * 4 + warp;
    if (row >= N_latent) return;

    const int32_t exp_id = uniq_exp[u];
    const int32_t beg = exp_off[u];
    const int32_t end = exp_off[u + 1];

    const int32_t K_bytes = K_local >> 1;
    const int32_t K_blks  = K_local >> 5;
    const uint8_t* w_row  = w2_u8 + ((int64_t)exp_id * N_latent + row) * K_bytes;
    const uint8_t* sf_row = w2_sf + ((int64_t)exp_id * N_latent + row) * K_blks;

    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;

    for (int32_t b_beg = beg; b_beg < end; b_beg += 4) {
        int32_t b_cnt = (end - b_beg < 4) ? (end - b_beg) : 4;
        int32_t p0 = pair_idx[b_beg];
        int32_t p1 = (b_cnt > 1) ? pair_idx[b_beg + 1] : p0;
        int32_t p2 = (b_cnt > 2) ? pair_idx[b_beg + 2] : p0;
        int32_t p3 = (b_cnt > 3) ? pair_idx[b_beg + 3] : p0;

        const __nv_bfloat16* a0p = act + (int64_t)p0 * K_local;
        const __nv_bfloat16* a1p = act + (int64_t)p1 * K_local;
        const __nv_bfloat16* a2p = act + (int64_t)p2 * K_local;
        const __nv_bfloat16* a3p = act + (int64_t)p3 * K_local;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #pragma unroll 2
        for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
            int32_t blk = b0 + blk_in_warp;
            if (blk < K_blks) {
                uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
                float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
                float values[8];
                bc_decode_octet(packed, values);

                int32_t k_off = blk * 32 + sub * 8;
                auto dot8 = [&](const __nv_bfloat16* ap_row, float a) -> float {
                    uint4 av = *reinterpret_cast<const uint4*>(ap_row + k_off);
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    float2 f0 = __bfloat1622float2(ap[0]);
                    float2 f1 = __bfloat1622float2(ap[1]);
                    float2 f2 = __bfloat1622float2(ap[2]);
                    float2 f3 = __bfloat1622float2(ap[3]);
                    float d = 0.0f;
                    d = fmaf(values[0], f0.x, d); d = fmaf(values[1], f0.y, d);
                    d = fmaf(values[2], f1.x, d); d = fmaf(values[3], f1.y, d);
                    d = fmaf(values[4], f2.x, d); d = fmaf(values[5], f2.y, d);
                    d = fmaf(values[6], f3.x, d); d = fmaf(values[7], f3.y, d);
                    return fmaf(d, scale, a);
                };

                acc0 = dot8(a0p, acc0);
                if (b_cnt > 1) acc1 = dot8(a1p, acc1);
                if (b_cnt > 2) acc2 = dot8(a2p, acc2);
                if (b_cnt > 3) acc3 = dot8(a3p, acc3);
            }
        }

        float s0 = bc_warp_sum(acc0);
        if (lane == 0) pair_lat_f32[(int64_t)p0 * N_latent + row] = s0;
        if (b_cnt > 1) {
            float s1 = bc_warp_sum(acc1);
            if (lane == 0) pair_lat_f32[(int64_t)p1 * N_latent + row] = s1;
        }
        if (b_cnt > 2) {
            float s2 = bc_warp_sum(acc2);
            if (lane == 0) pair_lat_f32[(int64_t)p2 * N_latent + row] = s2;
        }
        if (b_cnt > 3) {
            float s3 = bc_warp_sum(acc3);
            if (lane == 0) pair_lat_f32[(int64_t)p3 * N_latent + row] = s3;
        }
    }
}

// ============================================================================
// 5. Grouped MXFP4 prefill. Tile sizes follow the activation and weight
// layouts below. Double-buffering the gathered inputs overlaps copies
// with the current tile, while packed weights are prefetched in registers.
// Up applies ClampedReLU2 and stores BF16. Down keeps FP32 for the slot sum.
// ============================================================================

template<int BM, int BN, int BK, int WM, int WN>
struct ExpertTile {
    static constexpr int rows = BM, cols = BN, depth = BK;
    static constexpr int warp_m = WM, warp_n = WN;
    static constexpr int threads = (BM / WM) * (BN / WN) * 32;
    static_assert(BN * BK == threads * 32); // one MXFP4 block per thread
};

// For long TP4 prompts the two projections use the same expert list.
// Keep the intermediate activations in that order. Only the down
// projection maps back to token and route, before the ordered FP32 sum.
template<bool IS_UP, class Tile, int First, bool Packed, bool Masked, bool GroupActs, bool Mapped = false>
__global__ void bc_moe_mxfp4_mma_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ pair_idx,
    const int32_t* __restrict__ num_uniq,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf,
    void* __restrict__ Y,
    int32_t routes,
    int32_t n,
    int32_t k,
    float clamp_scale,
    float inv_clamp_scale, int first_column = 0,
    const uint16_t* order = nullptr, const int* enable = nullptr
) {
    constexpr int BM = Tile::rows, BN = Tile::cols, BK = Tile::depth;
    constexpr int WM = Tile::warp_m, WN = Tile::warp_n, NT = Tile::threads;
    constexpr bool fixed = Packed || BM > BC_EXPERT_TILE;
    static_assert(!GroupActs || (Packed && BM > 32 && !Masked));
    const int N_dim = fixed ? (IS_UP ? 1792 : 1536) : n;
    const int K_dim = fixed ? (IS_UP ? 1536 : 1792) : k;
    const int topk = fixed ? 10 : routes;
    const int u = blockIdx.y;
    if (u >= *num_uniq) return;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int wm = (warp / (BN / WN)) * WM, wn = (warp % (BN / WN)) * WN;
    const int group = lane >> 2, t4 = lane & 3;
    const int beg = exp_off[u], count = exp_off[u+1] - beg;
    // The list uses 128-row segments. Give a partial segment to
    // exactly one of the two kernels, without changing pair order.
    if constexpr (First > 0) {
        if (count < First || count > BM) return;
    }
    const int expert = uniq_exp[u];
    const uint16_t* map = nullptr;
    if constexpr (Mapped) {
        static_assert(IS_UP && Packed);
        if (*enable) {
            map = order + expert * N_dim;
            // Live rows are first. A completely unused tile already
            // contains positive zeros from the guard kernel.
            if (map[bn] & 0x8000) return;
        }
    }
    const int bytes = K_dim / 2, blocks = K_dim / 32;
    constexpr int slices = BK / 32;
    constexpr bool transposed = Packed && !IS_UP;
    // Each lane loads four output channels at the same input, or two
    // on a partial panel. The up projection keeps its original layout.
    static_assert(!transposed || BN == 128 || BN == 64);
    constexpr bool four = BN == 128;
    constexpr int ways = four ? 4 : 2;
    const int side = (warp / slices) & (ways - 1);
    const int panel_row = (warp / (ways * slices)) * (32 * ways) + lane;
    const int r = transposed ? panel_row : tid / slices;
    const int sub = transposed ? warp % slices : tid % slices;
    int load = min(bn + r, N_dim - 1);
    if constexpr (Mapped) {
        if (map) load = map[bn + r] & 0x7fff;
    }
    const int64_t row = (int64_t)expert * N_dim + load;
    const uint8_t* w = w_u8 + row * bytes;
    const uint8_t* scales = w_sf + row * blocks;
    __shared__ __align__(16) __nv_bfloat16 sa[2][BM][BK];
    __shared__ __align__(16) __nv_bfloat16 sb[BN][BK];
    __shared__ int s_pairs[BM];
    // Large tiles use up to 48 KiB of shared memory for inputs and weights.
    // Look up their routing entries directly in the read-only list.
    if constexpr (!fixed) {
        if (tid < BM) s_pairs[tid] = tid < count ? pair_idx[beg + tid] : -1;
        __syncthreads();
    }
    auto pair_at = [&](int i) {
        if constexpr (fixed) return i < count ? pair_idx[beg+i] : -1;
        else return i < BM ? s_pairs[i] : -1;
    };
    constexpr int NP = (BM * BK / 8 + NT - 1) / NT;
    const __nv_bfloat16* rows[NP];
    #pragma unroll
    for (int i = 0; i < NP; ++i) {
        int rr = (tid + i*NT) / (BK/8);
        int pair = !IS_UP && GroupActs ? (rr < count ? beg + rr : -1) : pair_at(rr);
        int xrow = pair >= 0 ? (IS_UP ? pair / topk : pair) : 0;
        rows[i] = X + (int64_t)xrow * K_dim;
    }
    uint4 raw;
    uint8_t e_sf, sc[4];
    auto stage = [&](int off, int phase) {
        if constexpr (transposed) {
            int g = off / 32 + sub;
            int start = g * 32 + side * (32 / ways);
            // Scales are offset to the requested output range. Weight
            // packets can straddle a split, so index them from column 0.
            int channel = int(row) + first_column;
            int base = (int(row) / 32 * blocks + g) * 32 + lane;
            #pragma unroll
            for (int i = 0; i < ways; ++i) sc[i] = w_sf[base + i * 32 * blocks];
            uint32_t mask = ~0u;
            if constexpr (Masked) {
                const auto* ms = reinterpret_cast<const uint32_t*>(pair_idx + BC_MASK_BASE);
                mask = ms[u * BC_MASK_WORDS + g] >> (side * (32 / ways));
            }
            if constexpr (four) raw = bc_down_four_rows(w_u8, channel / 128, start, lane, mask, sc);
            else raw = bc_down_two_rows(w_u8, channel, start, lane, mask, sc);
        } else if (fixed || (bn + r < N_dim && off + sub * 32 < K_dim)) {
            raw = *reinterpret_cast<const uint4*>(w + off/2 + sub * 16);
            e_sf = scales[off/32 + sub];
        } else {
            raw = make_uint4(0, 0, 0, 0);
            e_sf = 127;
        }
        #pragma unroll
        for (int i = 0; i < NP; ++i) {
            int rr = (tid + i * NT) / (BK / 8), col = ((tid + i*NT) % (BK / 8)) * 8;
            if (rr < BM) {
                int sz = rr < count && (fixed || off + col < K_dim) ? 16 : 0;
                unsigned addr = (unsigned)__cvta_generic_to_shared(&sa[phase][rr][bc_tile_col<BK>(rr, col)]);
                const auto* src = rows[i] + (sz ? off + col : 0);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                    "r"(addr), "l"(src), "r"(sz) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[WM / 16][WN / 8][4] = {};
    int phase = 0;
    auto write_block = [&](){
        if constexpr (transposed) {
            int col = sub * 32 + side * (32 / ways);
            if constexpr (four) {
                uint32_t v[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int dst = r + 32 * i;
                    bc_unpack_mx_block<1>(make_uint4(v[i], 0, 0, 0), sc[i], sb[dst], bc_tile_col<BK>(dst, col));
                }
            } else {
                bc_unpack_mx_block<2>(raw, sc[0], sb[r], bc_tile_col<BK>(r, col));
                bc_unpack_mx_block<2>(make_uint4(raw.z, raw.w, 0, 0), sc[1], sb[r + 32], bc_tile_col<BK>(r + 32, col));
            }
        } else {
            bc_unpack_mx_block(raw, e_sf, sb[r], bc_tile_col<BK>(r, sub * 32));
        }
    };
    stage(0, phase);
    write_block();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    #pragma unroll 1
    for (int start = 0; start < K_dim; start += BK) {
        bool next = start + BK < K_dim;
        if (next) stage(start + BK, phase ^ 1);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint4 aa[WM / 16], bb[WN / 16];
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i) aa[i] = bc_load_tile(sa[phase], wm + i * 16, kk, lane);
            #pragma unroll
            for (int j = 0; j < WN / 16; ++j) bb[j] = bc_load_tile(sb, wn + j * 16, kk, lane);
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
            __syncthreads(); // finished reading the previous weights
            write_block();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int rr = wm + i * 16 + group + half * 8;
            int p = IS_UP && GroupActs ? (rr < count ? beg + rr : -1) : pair_at(rr);
            if (p >= 0) {
                #pragma unroll
                for (int j = 0; j < WN / 8; ++j) {
                    int col = bn + wn + j*8 + t4 * 2;
                    if (fixed || col < N_dim) {
                        float a = acc[i][j][half*2], b = acc[i][j][half*2+1];
                        int64_t idx = (int64_t)p * N_dim + col;
                        if constexpr (IS_UP) {
                            a = bc_clamped_relu2_f32(a, clamp_scale, inv_clamp_scale);
                            b = bc_clamped_relu2_f32(b, clamp_scale, inv_clamp_scale);
                            if constexpr (Mapped) {
                                // Only the W1 tile assignment changed. W2 consumes
                                // channels in exactly the original order.
                                uint16_t left = map ? map[col] : col;
                                uint16_t right = map ? map[col + 1] : col + 1;
                                auto* dst = ((__nv_bfloat16*)Y) + p * N_dim;
                                if (!(left & 0x8000)) dst[left] = __float2bfloat16_rn(a);
                                if (!(right & 0x8000)) dst[right] = __float2bfloat16_rn(b);
                            } else if constexpr (GroupActs) {
                                reinterpret_cast<__nv_bfloat162*>(Y)[idx / 2] = __floats2bfloat162_rn(a, b);
                            } else {
                                ((__nv_bfloat16*)Y)[idx] = __float2bfloat16_rn(a);
                                if (fixed || col+1 < N_dim) ((__nv_bfloat16*)Y)[idx+1] = __float2bfloat16_rn(b);
                            }
                        } else if constexpr (GroupActs) {
                            reinterpret_cast<float2*>(Y)[idx / 2] = make_float2(a, b);
                        } else {
                            ((float*)Y)[idx] = a;
                            if (fixed || col+1 < N_dim) ((float*)Y)[idx+1] = b;
                        }
                    }
                }
            }
        }
    }
}

// Larger expert lists can amortize each weight block across more rows.
// Both projections must pick the same grouping, including split down calls.
static int expert_tile_shift(int m, int topk, int hidden, int latent, bool packed) {
    if (topk != 10 || hidden != 1792 || latent != 1536 || bc_verifying) return 5;
    // Short additions, including a small suffix of a wide prompt,
    // use 16 routed rows per tile. Preserve the ordinary decode and
    // verification paths, which use warp reductions instead.
    if (packed && (m >= 9 || bc_wide_suffix) && m <= 32) return 4;
    if (m < 1024) return 5;
    return m >= 3072 ? 7 : 6;
}

template<bool IS_UP>
static void launch_expert_mma(cudaStream_t st, int shift, int max_u, int columns,
                              const __nv_bfloat16* x, const uint8_t* w, const uint8_t* sf,
                              void* y, int topk, int n, int k, float clamp, float inv, bool packed,
                              bool masked = false, bool group_act = false, int first_column = 0,
                              const uint16_t* rows = nullptr, const int* enable = nullptr) {
    auto launch = [&](auto tile, auto first) {
        using Tile = decltype(tile);
        auto run = [&](auto shape, auto order, auto use_mask, auto group) {
            using Shape = decltype(shape);
            dim3 grid((columns + Shape::cols - 1) / Shape::cols, max_u);
            auto emit = [&](auto mapped) {
                bc_moe_mxfp4_mma_grouped_kernel<IS_UP, Shape, decltype(first)::value,
                    decltype(order)::value, decltype(use_mask)::value, decltype(group)::value, decltype(mapped)::value>
                    <<<grid, Shape::threads, 0, st>>>(
                        x, g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx,
                        g_moe_sc.d_num_uniq, w, sf, y, topk, n, k, clamp, inv, first_column, rows, enable);
            };
            if constexpr (IS_UP && decltype(order)::value && Shape::rows <= 64) {
                if (rows) return emit(std::true_type{});
            }
            emit(std::false_type{});
        };
        if constexpr (!IS_UP && Tile::rows == 32) {
            if (masked) {
                bc_moe_activation_mask<<<max_u, 1792 / 4, 0, st>>>(
                    x, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq);
                // A packed 128-column slice can halve the K step.
                // Narrower slices still use a full 128-input step.
                if (columns % 128 == 0 && first_column % 128 == 0) {
                    if (shift == 4)
                        run(ExpertTile<16, 128, 64, 16, 16>{}, std::true_type{}, std::true_type{}, std::false_type{});
                    else
                        run(ExpertTile<32, 128, 64, 16, 32>{}, std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    run(tile, std::true_type{}, std::true_type{}, std::false_type{});
                }
                return;
            }
        }
        if constexpr (Tile::rows > 32) {
            if (group_act) {
                // The packed down projection reads transposed weights
                // and contiguous rows of activations. Write 128 columns
                // at a time for either kind of expert group. Keep the
                // existing layout for narrower column slices.
                if constexpr (!IS_UP) {
                    if (columns % 128 == 0 && first_column % 128 == 0) {
                        using Down = std::conditional_t<Tile::rows == 128,
                            ExpertTile<128, 128, 64, 32, 64>, ExpertTile<64, 128, 64, 64, 16>>;
                        run(Down{}, std::true_type{}, std::false_type{}, std::true_type{});
                        return;
                    }
                }
                run(tile, std::true_type{}, std::false_type{}, std::true_type{});
                return;
            }
        }
        if (packed) run(tile, std::true_type{}, std::false_type{}, std::false_type{});
        else run(tile, std::false_type{}, std::false_type{}, std::false_type{});
    };
    constexpr std::integral_constant<int, 0> all{};
    if (shift == 7) {
        // Keep long groups on the large tile. A second launch visits
        // the same list but only processes groups of at most 64.
        constexpr std::integral_constant<int, 65> large{};
        constexpr std::integral_constant<int, 1> small{};
        if (!IS_UP && (columns % 128 || first_column % 128)) launch(ExpertTile<128, 64, 64, 64, 32>{}, large);
        else launch(ExpertTile<128, 128, 64, 64, 32>{}, large);
        launch(ExpertTile<64, 64, 128, 32, 16>{}, small);
    } else if (shift == 6) {
        launch(ExpertTile<64, 64, 128, 32, 16>{}, all);
    } else {
        launch(ExpertTile<32, 64, 128, 16, 16>{}, all);
    }
}

extern "C" {

// One index per hidden channel and a word for the number of omitted
// rows. The loader owns the map for exactly as long as these weights.
int32_t bc_expert_rows(uint64_t w2, uint64_t sf1, uint64_t sf2, uint64_t map,
                       uint64_t w2_bytes, uint64_t sf1_bytes, uint64_t sf2_bytes, uint64_t map_bytes) {
    constexpr uint64_t rows = 512 * 1792;
    if (!w2 || !sf1 || !sf2 || !map || ((w2 | map) & 3) || w2_bytes != rows * (1536 / 2) ||
        sf1_bytes != rows * (1536 / 32) || sf2_bytes != rows * (1536 / 32) || map_bytes != 2 * rows + 4) return -1;
    auto st = bc_get_stream();
    auto* order = (uint16_t*)map;
    auto* count = (uint32_t*)(order + rows);
    if (cudaMemsetAsync(count, 0, 4, st) != cudaSuccess) return -1;
    bc_find_unused<<<dim3(7, 512), 256, 0, st>>>(
        (const uint32_t*)w2, (const uint8_t*)sf1, (const uint8_t*)sf2, order, count);
    if (cudaGetLastError() != cudaSuccess) return -1;
    bc_live_first<<<512, 256, 0, st>>>(order);
    if (cudaGetLastError() != cudaSuccess) return -1;
    int total;
    if (cudaMemcpyAsync(&total, count, sizeof(total), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) return -1;
    return total;
}

// This permutation is private to an engine weight load. Raw tensor
// callers retain the original entry points and on-disk row order.
int32_t bc_prepare_expert_down(uint64_t w, uint64_t sf, uint64_t bytes, uint64_t scale_bytes) {
    constexpr uint64_t rows = 512 * 1536;
    if (!w || !sf || (w & 1) || bytes != rows * (1792 / 2) || scale_bytes != rows * (1792 / 32)) {
        return -1;
    }
    bc_pack_down_kernel<<<rows / 32, 256, 0, bc_get_stream()>>>((uint16_t*)w, (uint8_t*)sf);
    if (cudaGetLastError() != cudaSuccess) return -1;
    bc_interleave_down_kernel<<<rows / 32, 256, 0, bc_get_stream()>>>((uint16_t*)w);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

static int32_t moe_up(bool combined,
    uint64_t d_x_latent_bf16, uint64_t d_topk_ids_i32,
    uint64_t d_w1_u8, uint64_t d_w1_sf_u8,
    uint64_t d_out_act_bf16,
    int32_t m, int32_t topk, int32_t n_local, int32_t k_latent, float clamp_scale,
    bool packed = false, bool group_act = false,
    const uint16_t* rows = nullptr, const int* enable = nullptr
) {
    cudaStream_t st = bc_get_stream();
    auto short_up = [&](auto direct, int count) {
        constexpr bool one = decltype(direct)::value;
        auto launch = [&](auto mapped) {
            bc_moe_up_tp4_kernel<one, decltype(mapped)::value>
                <<<dim3(1792 / (one ? 4 : 8), count), one ? 128 : 256, 0, st>>>(
                (const __nv_bfloat16*)d_x_latent_bf16, one ? (const int*)d_topk_ids_i32 : g_moe_sc.d_uniq_exp,
                g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
                (const uint8_t*)d_w1_u8, (const uint8_t*)d_w1_sf_u8, (void*)d_out_act_bf16,
                clamp_scale, 1.0f / clamp_scale, rows, enable);
        };
        if (rows) launch(std::true_type{});
        else launch(std::false_type{});
    };
    if (packed && !bc_wide_suffix && m == 1) {
        short_up(std::true_type{}, topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if ((!combined && m > 1024) || (!bc_wide_suffix && m <= 1) || m > BC_MOE_MAX_M || (m * topk) > BC_MOE_MAX_PAIRS) {
        dim3 grid((n_local + 3) / 4, m * topk);
        size_t smem = (size_t)k_latent * sizeof(__nv_bfloat16);
        bc_moe_mxfp4_up_kernel<<<grid, 128, smem, st>>>(
            (const __nv_bfloat16*)d_x_latent_bf16,
            (const int32_t*)d_topk_ids_i32,
            (const uint8_t*)d_w1_u8,
            (const uint8_t*)d_w1_sf_u8,
            (__nv_bfloat16*)d_out_act_bf16,
            m, topk, n_local, k_latent, clamp_scale, 1.0f / clamp_scale);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    if (ensure_moe_scratch(m, k_latent) != 0) return -1;
    const int shift = expert_tile_shift(m, topk, n_local, k_latent, packed);
    bc_moe_group_experts_kernel<<<1, BC_MOE_MAX_EXPERTS, 0, st>>>(
        (const int32_t*)d_topk_ids_i32, m * topk, shift,
        g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq);
    int32_t max_u = std::min(m * topk, BC_MOE_MAX_EXPERTS + ((m * topk) >> shift));
    // On GB10, reusing the five-route dot pays off on long proposals.
    // Keep the short path for normal decode and small verifier batches.
    if (packed && !bc_wide_suffix && m <= 8) {
        short_up(std::false_type{}, max_u);
    } else if (!bc_wide_suffix && bc_verifying && m >= 24 &&
        topk == 10 && n_local == 1792 && k_latent == 1536) {
        bc_decode_expert_group<true><<<dim3(1792 / 4, max_u), 128, 0, st>>>(
            (const __nv_bfloat16*)d_x_latent_bf16, g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off,
            g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq, (const uint8_t*)d_w1_u8,
            (const uint8_t*)d_w1_sf_u8, (void*)d_out_act_bf16, clamp_scale, 1.0f / clamp_scale);
    } else if (!bc_wide_suffix && (m <= 8 || bc_verifying)) {
        dim3 grid((n_local + 3) / 4, max_u);
        bc_moe_mxfp4_up_grouped_kernel<<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)d_x_latent_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w1_u8, (const uint8_t*)d_w1_sf_u8,
            (__nv_bfloat16*)d_out_act_bf16,
            topk, n_local, k_latent, clamp_scale, 1.0f / clamp_scale);
    } else {
        launch_expert_mma<true>(st, shift, max_u, n_local,
            (const __nv_bfloat16*)d_x_latent_bf16,
            (const uint8_t*)d_w1_u8, (const uint8_t*)d_w1_sf_u8,
            (void*)d_out_act_bf16,
            topk, n_local, k_latent, clamp_scale, 1.0f / clamp_scale, packed, false, group_act, 0, rows, enable);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// Keep the exported single-projection entry points compatible with the
// original scratch limit. The combined engine path accepts the larger tiles.
int32_t bc_moe_mxfp4_up(uint64_t x, uint64_t ids, uint64_t w, uint64_t sf,
                        uint64_t out, int32_t m, int32_t topk, int32_t n, int32_t k, float clamp) {
    return moe_up(false, x, ids, w, sf, out, m, topk, n, k, clamp);
}

static int32_t down_accum(bool grouped,
    uint64_t d_act_bf16, uint64_t d_topk_ids_i32, uint64_t d_topk_wts_f32,
    uint64_t d_w2_u8, uint64_t d_w2_sf_u8,
    uint64_t d_out_lat_bf16,
    int32_t m, int32_t topk, int32_t n_latent, int32_t k_local,
    int first = 0, int last = 0, float* slots = nullptr, bool packed = false, bool group_act = false
) {
    cudaStream_t st = bc_get_stream();
    // Ranges share the grouping and row strides from moe_begin. Only
    // the final range reduces the ten slots, in original token order.
    if (first || last) {
        if (!grouped || m <= 8 || bc_verifying || m > BC_MOE_MAX_M ||
            first < 0 || last <= first || last > n_latent || first % 64 ||
            last % 64 || k_local % 32 || m * topk > BC_MOE_MAX_PAIRS) return -1;
    } else last = n_latent;
    if ((!grouped && m > 1024) || (!packed && !bc_wide_suffix && m <= 1) || m > BC_MOE_MAX_M || (m * topk) > BC_MOE_MAX_PAIRS) {
        dim3 grid((n_latent + 3) / 4, m);
        size_t smem = (size_t)k_local * sizeof(__nv_bfloat16);
        bc_moe_mxfp4_down_accum_kernel<<<grid, 128, smem, st>>>(
            (const __nv_bfloat16*)d_act_bf16,
            (const int32_t*)d_topk_ids_i32,
            (const float*)d_topk_wts_f32,
            (const uint8_t*)d_w2_u8,
            (const uint8_t*)d_w2_sf_u8,
            (__nv_bfloat16*)d_out_lat_bf16,
            m, topk, n_latent, k_local);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
    if (ensure_moe_scratch(m, n_latent) != 0) return -1;
    // The engine reuses the top-k score workspace. Stand-alone callers
    // retain a private allocation and the original public entry points.
    if (!slots) {
        if (!g_moe_sc.d_pair_lat && cudaMalloc(&g_moe_sc.d_pair_lat,
                (size_t)BC_MOE_MAX_PAIRS * 1536 * sizeof(float)) != cudaSuccess) return -1;
        slots = g_moe_sc.d_pair_lat;
    }
    const int shift = expert_tile_shift(m, topk, k_local, n_latent, packed);
    if (!grouped) {
        bc_moe_group_experts_kernel<<<1, BC_MOE_MAX_EXPERTS, 0, st>>>(
            (const int32_t*)d_topk_ids_i32, m * topk, shift,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq);
    }
    int32_t max_u = std::min(m * topk, BC_MOE_MAX_EXPERTS + ((m * topk) >> shift));
    if (packed && !bc_wide_suffix && (m <= 8 || bc_verifying)) {
        auto launch = [&](auto batch, auto direct) {
            bc_moe_down_sparse_kernel<decltype(batch)::value, decltype(direct)::value>
                <<<dim3(1536 / 128, max_u), 512, 0, st>>>(
                    (const __nv_bfloat16*)d_act_bf16,
                    direct ? (const int*)d_topk_ids_i32 : g_moe_sc.d_uniq_exp,
                    g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
                    (const uint16_t*)d_w2_u8, (const uint8_t*)d_w2_sf_u8, slots);
        };
        if (m == 1) launch(std::integral_constant<int, 1>{}, std::true_type{});
        else launch(std::integral_constant<int, 3>{}, std::false_type{});
    } else if (!bc_wide_suffix && bc_verifying && m >= 24 &&
        topk == 10 && n_latent == 1536 && k_local == 1792) {
        bc_decode_expert_group<false><<<dim3(1536 / 4, max_u), 128, 0, st>>>(
            (const __nv_bfloat16*)d_act_bf16, g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off,
            g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq, (const uint8_t*)d_w2_u8,
            (const uint8_t*)d_w2_sf_u8, slots, 0.0f, 0.0f);
    } else if (!bc_wide_suffix && (m <= 8 || bc_verifying)) {
        dim3 grid((n_latent + 3) / 4, max_u);
        bc_moe_mxfp4_down_grouped_kernel<<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)d_act_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w2_u8, (const uint8_t*)d_w2_sf_u8,
            slots,
            n_latent, k_local);
    } else {
        launch_expert_mma<false>(st, shift, max_u, last - first,
            (const __nv_bfloat16*)d_act_bf16,
            (const uint8_t*)d_w2_u8 + (packed ? 0 : (size_t)first * (k_local / 2)),
            (const uint8_t*)d_w2_sf_u8 + (size_t)first * (k_local / 32),
            (void*)(slots + first),
            topk, n_latent, k_local, 0.0f, 0.0f, packed, packed && m < 1024, group_act, packed ? first : 0);
    }
    if (last < n_latent) return cudaGetLastError() == cudaSuccess ? 0 : -1;
    dim3 rgrid((n_latent + 255) / 256, m);
    if (topk == 10 && n_latent == 1536 && m <= 8) {
        bc_ten_slots_kernel<<<rgrid, 256, 0, st>>>(slots, (const float*)d_topk_wts_f32, (__nv_bfloat16*)d_out_lat_bf16);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    bc_moe_reduce_slots_kernel<<<rgrid, 256, 0, st>>>(
        slots, (const float*)d_topk_wts_f32, (__nv_bfloat16*)d_out_lat_bf16,
        m, topk, n_latent);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_moe_mxfp4_down_accum(
    uint64_t d_act_bf16, uint64_t d_topk_ids_i32, uint64_t d_topk_wts_f32,
    uint64_t d_w2_u8, uint64_t d_w2_sf_u8,
    uint64_t d_out_lat_bf16,
    int32_t m, int32_t topk, int32_t n_latent, int32_t k_local
) {
    return down_accum(false, d_act_bf16, d_topk_ids_i32, d_topk_wts_f32, d_w2_u8, d_w2_sf_u8,
                      d_out_lat_bf16, m, topk, n_latent, k_local);
}

// Only the paired calls share grouping scratch. No intervening expert
// operation is allowed. The Blood worker issues both on the same stream.
int32_t bc_moe_begin(uint64_t x, uint64_t ids, uint64_t w1, uint64_t sf1, uint64_t act,
                     int32_t m, int32_t topk, int32_t n, int32_t k, float clamp_scale) {
    return moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp_scale);
}

int32_t bc_moe_finish(uint64_t act, uint64_t ids, uint64_t weights, uint64_t w2,
                      uint64_t sf2, uint64_t out, int32_t m, int32_t topk, int32_t n, int32_t k) {
    return down_accum(true, act, ids, weights, w2, sf2, out, m, topk, k, n);
}

int32_t bc_moe_columns_into(uint64_t slots, uint64_t act, uint64_t weights, uint64_t w2, uint64_t sf2,
                            uint64_t out, int32_t m, int32_t topk, int32_t n, int32_t k, int first, int last) {
    return down_accum(true, act, 0, weights, w2, sf2, out, m, topk, k, n, first, last, (float*)slots);
}

int32_t bc_moe_forward_into(
    uint64_t slots, uint64_t x, uint64_t ids, uint64_t weights, uint64_t w1, uint64_t sf1,
    uint64_t w2, uint64_t sf2, uint64_t act, uint64_t out,
    int32_t m, int32_t topk, int32_t n, int32_t k, float clamp_scale
) {
    if (moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp_scale)) return -1;
    return down_accum(true, act, ids, weights, w2, sf2, out, m, topk, k, n, 0, 0, (float*)slots);
}

int32_t bc_moe_columns(uint64_t act, uint64_t weights, uint64_t w2, uint64_t sf2,
                     uint64_t out, int32_t m, int32_t topk, int32_t n, int32_t k, int first, int last) {
    return bc_moe_columns_into(0, act, weights, w2, sf2, out, m, topk, n, k, first, last);
}

int32_t bc_moe_mxfp4_forward(
    uint64_t x, uint64_t ids, uint64_t weights, uint64_t w1, uint64_t sf1,
    uint64_t w2, uint64_t sf2, uint64_t act, uint64_t out,
    int32_t m, int32_t topk, int32_t n, int32_t k, float clamp_scale
) {
    return bc_moe_forward_into(0, x, ids, weights, w1, sf1, w2, sf2, act, out, m, topk, n, k, clamp_scale);
}

// The model passes its tensor-parallel degree on every call. Only the
// four-way loader changes the order of the down projection. Validate the
// fixed expert shape before using the specialized kernels.
static bool model_shape(int tp, int m, int topk, int n, int k) {
    return tp > 0 && m > 0 && m <= BC_MOE_MAX_M && topk == 10 && n * int64_t(tp) == 7168 && k == 1536;
}

int32_t bc_moe_model_begin(int tp, uint64_t x, uint64_t ids, uint64_t w1, uint64_t sf1, uint64_t act,
                           int m, int topk, int n, int k, float clamp) {
    if (!model_shape(tp, m, topk, n, k)) return -1;
    return moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp, tp == 4);
}

int32_t bc_moe_model_columns(int tp, uint64_t slots, uint64_t act, uint64_t weights, uint64_t w2,
                             uint64_t sf2, uint64_t out, int m, int topk, int n, int k, int first, int last) {
    if (!model_shape(tp, m, topk, n, k) || first >= last) return -1;
    return down_accum(true, act, 0, weights, w2, sf2, out, m, topk, k, n, first, last, (float*)slots, tp == 4);
}

// Private activation layout for the paired Blood prefill calls only.
// Full forward and raw tensor APIs still expose activations in route
// order. Tiles of up to 32 rows retain route order for their zero mask.
int32_t bc_moe_prefill_begin(int tp, uint64_t x, uint64_t ids, uint64_t w1, uint64_t sf1,
                             uint64_t act, int m, int topk, int n, int k, float clamp) {
    if (tp != 4 || !model_shape(tp, m, topk, n, k) || !act || (act & 3)) return -1;
    return moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp, true, true);
}

// The private row map also pays off for 32- and 64-row prefill tiles.
// The large-tile schedule starts at 3,072 tokens and stays unchanged.
int32_t bc_moe_target_begin(uint64_t rows, uint64_t slots, int tp, uint64_t x, uint64_t ids,
                            uint64_t w1, uint64_t sf1, uint64_t act, int m, int topk, int n, int k, float clamp) {
    if (!rows || m < 256 || m >= 3072 || tp != 4 || clamp != 16.f || bc_verifying || bc_wide_suffix)
        return bc_moe_prefill_begin(tp, x, ids, w1, sf1, act, m, topk, n, k, clamp);
    if (!model_shape(tp, m, topk, n, k) || !slots || !x || !ids || !w1 || !sf1 || !act ||
        ((x | act) & 15) || (rows & 1) || (slots & 3)) return -1;
    auto st = bc_get_stream();
    // A nonzero word allows remapping. Each input block can clear it.
    // W2 overwrites this slot only after the up projection has finished.
    if (cudaMemsetAsync((void*)slots, 1, sizeof(int), st) != cudaSuccess) return -1;
    bc_moe_bound<true><<<m + m * topk, 256, 0, st>>>((const uint4*)x, (uint4*)act, (int*)slots, m);
    if (cudaGetLastError() != cudaSuccess) return -1;
    return moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp, true, true,
                  (const uint16_t*)rows, (const int*)slots);
}

int32_t bc_moe_prefill_columns(int tp, uint64_t slots, uint64_t act, uint64_t weights, uint64_t w2,
                               uint64_t sf2, uint64_t out, int m, int topk, int n, int k, int first, int last) {
    if (tp != 4 || !model_shape(tp, m, topk, n, k) || first >= last || !slots || (slots & 7)) return -1;
    return down_accum(true, act, 0, weights, w2, sf2, out, m, topk, k, n, first, last,
                      (float*)slots, true, true);
}

int32_t bc_moe_model_forward(
    int tp, uint64_t slots, uint64_t x, uint64_t ids, uint64_t weights, uint64_t w1, uint64_t sf1,
    uint64_t w2, uint64_t sf2, uint64_t act, uint64_t out, int m, int topk, int n, int k, float clamp
) {
    if (bc_moe_model_begin(tp, x, ids, w1, sf1, act, m, topk, n, k, clamp)) return -1;
    return down_accum(true, act, ids, weights, w2, sf2, out, m, topk, k, n, 0, 0, (float*)slots, tp == 4);
}

// Only the combined target path can discard private W1 activations.
// The raw projection APIs and draft model keep their full tensors.
int32_t bc_moe_target(
    uint64_t rows, int tp, uint64_t slots, uint64_t x, uint64_t ids, uint64_t weights,
    uint64_t w1, uint64_t sf1, uint64_t w2, uint64_t sf2, uint64_t act, uint64_t out,
    int m, int topk, int n, int k, float clamp
) {
    if (!rows || tp != 4 || bc_wide_suffix || m > 8 || clamp != 16.f)
        return bc_moe_model_forward(tp, slots, x, ids, weights, w1, sf1, w2, sf2, act, out,
                                    m, topk, n, k, clamp);
    if (!model_shape(tp, m, topk, n, k) || !slots || !x || !ids || !weights || !w1 || !sf1 ||
        !w2 || !sf2 || !act || !out || ((x | act) & 15) || (rows & 1) || (slots & 3)) return -1;
    auto st = bc_get_stream();
    // Store the eligibility bit in the first slot until W2 overwrites it.
    bc_moe_bound<false><<<1 + m * topk, 256, 0, st>>>((const uint4*)x, (uint4*)act, (int*)slots, m);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (moe_up(true, x, ids, w1, sf1, act, m, topk, n, k, clamp, true, false,
               (const uint16_t*)rows, (const int*)slots)) return -1;
    return down_accum(true, act, ids, weights, w2, sf2, out, m, topk, k, n, 0, 0, (float*)slots, true);
}

} // extern "C"
