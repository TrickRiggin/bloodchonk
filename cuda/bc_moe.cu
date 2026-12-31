// BloodChonk — Blackwell sm_121a Native MXFP4 (E2M1 x UE8M0) Latent MoE kernels.
// Architecture: 512 experts, top_k=10, latent_dim=1536, expert_hidden_dim=7168 (TP4 -> 1792/Spark),
// non-gated ClampedReLU2(16.0) activation.
// Exact OCP MXFP4 packing: low nibble = even col, high nibble = odd col, 1 UE8M0 scale byte per 32 cols.
//
// Fast paths:
//   - M == 1: direct fused single-pass decode with __ldcs streaming weight loads (preserves L2 for X/SSM).
//   - M >  1: GPU expert-grouped CSR bucketing — each unique active expert's w1/w2 is loaded ONCE from
//             LPDDR5X across all tokens selecting it (4-token register tiling, 0 register spills!).

#include "bc_common.cuh"

extern "C" cudaStream_t bc_get_stream();

static constexpr int BC_MOE_MAX_EXPERTS = 512;
static constexpr int BC_MOE_MAX_M = 1024;
static constexpr int BC_MOE_MAX_PAIRS = BC_MOE_MAX_M * 10; // 10,240 pairs for M=1024 topk=10

struct MoeGroupScratch {
    bool     ready = false;
    int32_t* d_uniq_exp = nullptr;  // [512]
    int32_t* d_exp_off  = nullptr;  // [513]
    int32_t* d_pair_idx = nullptr;  // [10240]
    int32_t* d_num_uniq = nullptr;  // [1]
    float*   d_pair_lat = nullptr;  // [10240 * 1536] (~62.9 MB, zero-atomic deterministic reduction!)
};

static MoeGroupScratch g_moe_sc;

static int ensure_moe_scratch(int32_t m, int32_t n_latent) {
    if (m > BC_MOE_MAX_M || n_latent > 1536) return -1;
    if (g_moe_sc.ready) return 0;
    if (cudaMalloc(&g_moe_sc.d_uniq_exp, BC_MOE_MAX_EXPERTS * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_exp_off,  (BC_MOE_MAX_EXPERTS + 1) * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_pair_idx, BC_MOE_MAX_PAIRS * sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_num_uniq, sizeof(int32_t)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_moe_sc.d_pair_lat, (size_t)BC_MOE_MAX_PAIRS * 1536 * sizeof(float)) != cudaSuccess) return -1;
    g_moe_sc.ready = true;
    return 0;
}

// ============================================================================
// 0. 1-Block GPU Expert-Grouping CSR Kernel (runs in < 3 us for M <= 64!)
// ============================================================================

__global__ void bc_moe_group_experts_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_pairs,
    int32_t* __restrict__ uniq_exp,
    int32_t* __restrict__ exp_off,
    int32_t* __restrict__ pair_idx,
    int32_t* __restrict__ num_uniq_out
) {
    __shared__ int32_t s_cnt[BC_MOE_MAX_EXPERTS];
    __shared__ int32_t s_uid[BC_MOE_MAX_EXPERTS];
    __shared__ int32_t s_cur[BC_MOE_MAX_EXPERTS];

    int tid = (int)threadIdx.x;
    for (int e = tid; e < BC_MOE_MAX_EXPERTS; e += blockDim.x) {
        s_cnt[e] = 0;
        s_uid[e] = -1;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < BC_MOE_MAX_EXPERTS) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t u = 0;
        int32_t off = 0;
        for (int e = 0; e < BC_MOE_MAX_EXPERTS; ++e) {
            int32_t c = s_cnt[e];
            if (c > 0) {
                s_uid[e] = u;
                uniq_exp[u] = e;
                exp_off[u] = off;
                s_cur[u] = off;
                off += c;
                u++;
            }
        }
        exp_off[u] = off;
        *num_uniq_out = u;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int32_t eid = topk_ids[p];
        if (eid >= 0 && eid < BC_MOE_MAX_EXPERTS) {
            int32_t u = s_uid[eid];
            int32_t pos = atomicAdd(&s_cur[u], 1);
            pair_idx[pos] = p;
        }
    }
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
            d = fmaf(bc_e2m1_to_f32(packed & 0xFu),         x0.x, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 4) & 0xFu),  x0.y, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 8) & 0xFu),  x1.x, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 12) & 0xFu), x1.y, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 16) & 0xFu), x2.x, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 20) & 0xFu), x2.y, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 24) & 0xFu), x3.x, d);
            d = fmaf(bc_e2m1_to_f32((packed >> 28) & 0xFu), x3.y, d);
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
//    Loads each unique active expert's w1 ONCE per batch of up to 4 tokens!
// ============================================================================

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

        for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
            int32_t blk = b0 + blk_in_warp;
            if (blk < K_blks) {
                uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
                float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
                float w0 = bc_e2m1_to_f32(packed & 0xFu);
                float w1 = bc_e2m1_to_f32((packed >> 4) & 0xFu);
                float w2 = bc_e2m1_to_f32((packed >> 8) & 0xFu);
                float w3 = bc_e2m1_to_f32((packed >> 12) & 0xFu);
                float w4 = bc_e2m1_to_f32((packed >> 16) & 0xFu);
                float w5 = bc_e2m1_to_f32((packed >> 20) & 0xFu);
                float w6 = bc_e2m1_to_f32((packed >> 24) & 0xFu);
                float w7 = bc_e2m1_to_f32((packed >> 28) & 0xFu);

                int32_t k_off = blk * 32 + sub * 8;
                auto dot8 = [&](const __nv_bfloat16* xp_row, float a) -> float {
                    uint4 xv = *reinterpret_cast<const uint4*>(xp_row + k_off);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 f0 = __bfloat1622float2(xp[0]);
                    float2 f1 = __bfloat1622float2(xp[1]);
                    float2 f2 = __bfloat1622float2(xp[2]);
                    float2 f3 = __bfloat1622float2(xp[3]);
                    float d = 0.0f;
                    d = fmaf(w0, f0.x, d); d = fmaf(w1, f0.y, d);
                    d = fmaf(w2, f1.x, d); d = fmaf(w3, f1.y, d);
                    d = fmaf(w4, f2.x, d); d = fmaf(w5, f2.y, d);
                    d = fmaf(w6, f3.x, d); d = fmaf(w7, f3.y, d);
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
                    d = fmaf(bc_e2m1_to_f32(packed & 0xFu),         a0.x, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 4) & 0xFu),  a0.y, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 8) & 0xFu),  a1.x, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 12) & 0xFu), a1.y, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 16) & 0xFu), a2.x, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 20) & 0xFu), a2.y, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 24) & 0xFu), a3.x, d);
                    d = fmaf(bc_e2m1_to_f32((packed >> 28) & 0xFu), a3.y, d);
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

        for (int32_t b0 = 0; b0 < K_blks; b0 += 8) {
            int32_t blk = b0 + blk_in_warp;
            if (blk < K_blks) {
                uint32_t packed = __ldcs(reinterpret_cast<const uint32_t*>(w_row + blk * 16 + sub * 4));
                float scale = bc_ue8m0_to_f32(__ldcs(sf_row + blk));
                float w0 = bc_e2m1_to_f32(packed & 0xFu);
                float w1 = bc_e2m1_to_f32((packed >> 4) & 0xFu);
                float w2 = bc_e2m1_to_f32((packed >> 8) & 0xFu);
                float w3 = bc_e2m1_to_f32((packed >> 12) & 0xFu);
                float w4 = bc_e2m1_to_f32((packed >> 16) & 0xFu);
                float w5 = bc_e2m1_to_f32((packed >> 20) & 0xFu);
                float w6 = bc_e2m1_to_f32((packed >> 24) & 0xFu);
                float w7 = bc_e2m1_to_f32((packed >> 28) & 0xFu);

                int32_t k_off = blk * 32 + sub * 8;
                auto dot8 = [&](const __nv_bfloat16* ap_row, float a) -> float {
                    uint4 av = *reinterpret_cast<const uint4*>(ap_row + k_off);
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    float2 f0 = __bfloat1622float2(ap[0]);
                    float2 f1 = __bfloat1622float2(ap[1]);
                    float2 f2 = __bfloat1622float2(ap[2]);
                    float2 f3 = __bfloat1622float2(ap[3]);
                    float d = 0.0f;
                    d = fmaf(w0, f0.x, d); d = fmaf(w1, f0.y, d);
                    d = fmaf(w2, f1.x, d); d = fmaf(w3, f1.y, d);
                    d = fmaf(w4, f2.x, d); d = fmaf(w5, f2.y, d);
                    d = fmaf(w6, f3.x, d); d = fmaf(w7, f3.y, d);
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
// 5. Prefill M > 8: Blackwell sm_121a Tensor Core m16n8k16 Grouped MXFP4 MoE!
//    Tile: BM=32, BN=64, BK=128 (4 MXFP4 blocks = 64B/row = 1 full coalesced L2 sector!),
//    256 threads (8 warps, 2x4 -> 16x16/warp, only 8 accum regs!), 1 uint4 MXFP4 block/thread!
//    Zero-LUT bit-exact E2M1xUE8M0->BF16 ALU decode, 25.6 KB smem, 0 register spills!
//    IS_UP=true:  gathers X[pair/topk], applies fused ClampedReLU2(16.0), writes BF16 out_act[pair, N].
//    IS_UP=false: gathers Act[pair], writes FP32 pair_lat[pair, N] for deterministic slot sum!
// ============================================================================

template<bool IS_UP>
__global__ void bc_moe_mxfp4_mma_grouped_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ uniq_exp,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ pair_idx,
    const int32_t* __restrict__ num_uniq,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ w_sf,
    void* __restrict__ Y,
    int32_t topk,
    int32_t N_dim,
    int32_t K_dim,
    float clamp_scale,
    float inv_clamp_scale
) {
    // Grid: ((N_dim + 63) / 64, max_U), Block: 256 (8 warps)
    const int32_t u = (int32_t)blockIdx.y;
    if (u >= *num_uniq) return;

    __shared__ __nv_bfloat16 sA[32][136];
    __shared__ __nv_bfloat16 sB[64][136];
    __shared__ int32_t s_pairs[32];

    const int32_t bn = (int32_t)blockIdx.x * 64;
    const int tid = (int)threadIdx.x; // 0..255
    const int warp = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;  // 0 or 16
    const int wn = (warp & 3) * 16;   // 0, 16, 32, 48
    const int group = lane >> 2;      // 0..7
    const int t4    = lane & 3;       // 0..3

    const int32_t exp_id = uniq_exp[u];
    const int32_t beg = exp_off[u];
    const int32_t end = exp_off[u + 1];

    const int32_t K_bytes = K_dim >> 1;
    const int32_t K_blks  = K_dim >> 5;
    const uint8_t* w_exp  = w_u8 + ((int64_t)exp_id * N_dim) * K_bytes;
    const uint8_t* sf_exp = w_sf + ((int64_t)exp_id * N_dim) * K_blks;

    // Loop over all pairs routed to this expert in 32-token Tensor Core batches
    for (int32_t m_beg = beg; m_beg < end; m_beg += 32) {
        int32_t m_cnt = (end - m_beg < 32) ? (end - m_beg) : 32;
        if (tid < 32) {
            s_pairs[tid] = (tid < m_cnt) ? pair_idx[m_beg + tid] : -1;
        }
        __syncthreads();

        // Accumulators: 1 (m-tile of 16) x 2 (n-tiles of 8) x 4 regs = 8 float regs!
        float c[2][4];
        #pragma unroll
        for (int in = 0; in < 2; ++in)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                c[in][r] = 0.0f;

        for (int32_t blk0 = 0; blk0 < K_blks; blk0 += 4) {
            int32_t k0 = blk0 << 5;

            // 1. Load sA[32][128] BF16: 32 rows x 16 uint4/row = 512 uint4 = 2 uint4/thread!
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int idx = pass * 256 + tid; // 0..511
                int r = idx >> 4;           // 0..31
                int col = (idx & 15) << 3;  // 0, 8, ..., 120 (16 adjacent lanes = 256B coalesced row!)
                int32_t pair = s_pairs[r];
                int32_t gk = k0 + col;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (pair >= 0 && gk < K_dim) {
                    int32_t xrow = IS_UP ? (pair / topk) : pair;
                    v = *reinterpret_cast<const uint4*>(X + (int64_t)xrow * K_dim + gk);
                }
                *reinterpret_cast<uint4*>(&sA[r][col]) = v;
            }

            // 2. Load & decode sB[64][128] MXFP4: 64 rows x 4 blocks = 256 uint4 = EXACTLY 1 block/thread!
            {
                int r = tid >> 2;           // 0..63
                int sub = tid & 3;          // 0..3 (4 adjacent lanes = 64B coalesced L2 sector!)
                int32_t blk = blk0 + sub;
                int32_t gn = bn + r;
                int col = sub << 5;         // 0, 32, 64, 96
                if (gn < N_dim && blk < K_blks) {
                    uint4 wv = *reinterpret_cast<const uint4*>(w_exp + (int64_t)gn * K_bytes + (int64_t)blk * 16);
                    uint8_t e_sf = sf_exp[(int64_t)gn * K_blks + blk];
                    uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                    if (e_sf >= 2u && e_sf <= 250u) {
                        uint32_t base_exp = (uint32_t)(e_sf - 1u) << 7;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            uint32_t p = words[w];
                            uint32_t b0 = (uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p,       base_exp) | ((uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 4,  base_exp) << 16);
                            uint32_t b1 = (uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 8,  base_exp) | ((uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 12, base_exp) << 16);
                            uint32_t b2 = (uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 16, base_exp) | ((uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 20, base_exp) << 16);
                            uint32_t b3 = (uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 24, base_exp) | ((uint32_t)bc_e2m1_ue8m0_to_bf16_fast(p >> 28, base_exp) << 16);
                            *reinterpret_cast<uint4*>(&sB[r][col + w * 8]) = make_uint4(b0, b1, b2, b3);
                        }
                    } else {
                        float sc = bc_ue8m0_to_f32(e_sf);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            uint32_t p = words[w];
                            __nv_bfloat162 out[4];
                            out[0] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p) * sc,       bc_e2m1_to_f32(p >> 4) * sc));
                            out[1] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 8) * sc,  bc_e2m1_to_f32(p >> 12) * sc));
                            out[2] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 16) * sc, bc_e2m1_to_f32(p >> 20) * sc));
                            out[3] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 24) * sc, bc_e2m1_to_f32(p >> 28) * sc));
                            *reinterpret_cast<uint4*>(&sB[r][col + w * 8]) = *reinterpret_cast<const uint4*>(out);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        *reinterpret_cast<uint4*>(&sB[r][col + w * 8]) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            __syncthreads();

            // 3. Eight k-steps of 16 via Blackwell Tensor Core m16n8k16!
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                int r0 = wm + group;
                int r1 = r0 + 8;
                int c0 = kk + t4 * 2;
                int c1 = c0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[r0][c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[r1][c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[r0][c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[r1][c1]);
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    int nr = wn + in * 8 + group;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[nr][c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[nr][c1]);
                    bc_mma_m16n8k16_bf16(c[in][0], c[in][1], c[in][2], c[in][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        // 4. Epilogue: scatter rows back to pair_idx!
        int lr0 = wm + group;
        int lr1 = lr0 + 8;
        int32_t p0 = s_pairs[lr0];
        int32_t p1 = s_pairs[lr1];
        #pragma unroll
        for (int in = 0; in < 2; ++in) {
            int32_t col0 = bn + wn + in * 8 + t4 * 2;
            int32_t col1 = col0 + 1;
            if constexpr (IS_UP) {
                __nv_bfloat16* Yb = reinterpret_cast<__nv_bfloat16*>(Y);
                if (p0 >= 0) {
                    if (col0 < N_dim) Yb[(int64_t)p0 * N_dim + col0] = __float2bfloat16_rn(bc_clamped_relu2_f32(c[in][0], clamp_scale, inv_clamp_scale));
                    if (col1 < N_dim) Yb[(int64_t)p0 * N_dim + col1] = __float2bfloat16_rn(bc_clamped_relu2_f32(c[in][1], clamp_scale, inv_clamp_scale));
                }
                if (p1 >= 0) {
                    if (col0 < N_dim) Yb[(int64_t)p1 * N_dim + col0] = __float2bfloat16_rn(bc_clamped_relu2_f32(c[in][2], clamp_scale, inv_clamp_scale));
                    if (col1 < N_dim) Yb[(int64_t)p1 * N_dim + col1] = __float2bfloat16_rn(bc_clamped_relu2_f32(c[in][3], clamp_scale, inv_clamp_scale));
                }
            } else {
                float* Yf = reinterpret_cast<float*>(Y);
                if (p0 >= 0) {
                    if (col0 < N_dim) Yf[(int64_t)p0 * N_dim + col0] = c[in][0];
                    if (col1 < N_dim) Yf[(int64_t)p0 * N_dim + col1] = c[in][1];
                }
                if (p1 >= 0) {
                    if (col0 < N_dim) Yf[(int64_t)p1 * N_dim + col0] = c[in][2];
                    if (col1 < N_dim) Yf[(int64_t)p1 * N_dim + col1] = c[in][3];
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {

int32_t bc_moe_mxfp4_up(
    uint64_t d_x_latent_bf16, uint64_t d_topk_ids_i32,
    uint64_t d_w1_u8, uint64_t d_w1_sf_u8,
    uint64_t d_out_act_bf16,
    int32_t m, int32_t topk, int32_t n_local, int32_t k_latent, float clamp_scale
) {
    cudaStream_t st = bc_get_stream();
    if (m <= 1 || m > BC_MOE_MAX_M || (m * topk) > BC_MOE_MAX_PAIRS) {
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
    bc_moe_group_experts_kernel<<<1, 128, 0, st>>>(
        (const int32_t*)d_topk_ids_i32, m * topk,
        g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq);
    int32_t max_u = (m * topk < BC_MOE_MAX_EXPERTS) ? (m * topk) : BC_MOE_MAX_EXPERTS;
    if (m <= 8) {
        dim3 grid((n_local + 3) / 4, max_u);
        bc_moe_mxfp4_up_grouped_kernel<<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)d_x_latent_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w1_u8, (const uint8_t*)d_w1_sf_u8,
            (__nv_bfloat16*)d_out_act_bf16,
            topk, n_local, k_latent, clamp_scale, 1.0f / clamp_scale);
    } else {
        dim3 grid((n_local + 63) / 64, max_u);
        bc_moe_mxfp4_mma_grouped_kernel<true><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)d_x_latent_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w1_u8, (const uint8_t*)d_w1_sf_u8,
            (void*)d_out_act_bf16,
            topk, n_local, k_latent, clamp_scale, 1.0f / clamp_scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_moe_mxfp4_down_accum(
    uint64_t d_act_bf16, uint64_t d_topk_ids_i32, uint64_t d_topk_wts_f32,
    uint64_t d_w2_u8, uint64_t d_w2_sf_u8,
    uint64_t d_out_lat_bf16,
    int32_t m, int32_t topk, int32_t n_latent, int32_t k_local
) {
    cudaStream_t st = bc_get_stream();
    if (m <= 1 || m > BC_MOE_MAX_M || (m * topk) > BC_MOE_MAX_PAIRS) {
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
    bc_moe_group_experts_kernel<<<1, 128, 0, st>>>(
        (const int32_t*)d_topk_ids_i32, m * topk,
        g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq);
    int32_t max_u = (m * topk < BC_MOE_MAX_EXPERTS) ? (m * topk) : BC_MOE_MAX_EXPERTS;
    if (m <= 8) {
        dim3 grid((n_latent + 3) / 4, max_u);
        bc_moe_mxfp4_down_grouped_kernel<<<grid, 128, 0, st>>>(
            (const __nv_bfloat16*)d_act_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w2_u8, (const uint8_t*)d_w2_sf_u8,
            g_moe_sc.d_pair_lat,
            n_latent, k_local);
    } else {
        dim3 grid((n_latent + 63) / 64, max_u);
        bc_moe_mxfp4_mma_grouped_kernel<false><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)d_act_bf16,
            g_moe_sc.d_uniq_exp, g_moe_sc.d_exp_off, g_moe_sc.d_pair_idx, g_moe_sc.d_num_uniq,
            (const uint8_t*)d_w2_u8, (const uint8_t*)d_w2_sf_u8,
            (void*)g_moe_sc.d_pair_lat,
            topk, n_latent, k_local, 0.0f, 0.0f);
    }
    dim3 rgrid((n_latent + 255) / 256, m);
    bc_moe_reduce_slots_kernel<<<rgrid, 256, 0, st>>>(
        g_moe_sc.d_pair_lat, (const float*)d_topk_wts_f32, (__nv_bfloat16*)d_out_lat_bf16,
        m, topk, n_latent);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
