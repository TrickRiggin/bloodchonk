// BloodChonk — Mistral 5 DSA Lightning Indexer + Sparse MQA FP8 KV Cache (head_dim=256, NoPE).
// Exact equations verified against vLLM sparse_mqa_fp8_cache.py, sparse_mqa_triton.py, indexer.py.

#include "bc_common.cuh"
#include <float.h>

extern "C" cudaStream_t bc_get_stream();

static constexpr int BC_MQA_HEAD_DIM = 256;
static constexpr int BC_MQA_FP8_ROW_BYTES = 528; // K(256) + V(256) + 4*FP32 scales
static constexpr int BC_IDX_HEAD_DIM = 128;
static constexpr int BC_IDX_ROW_BYTES = 132;     // K_fp8(128) + 1*FP32 scale
static constexpr int BC_IDX_N_HEADS = 8;

// ============================================================================
// 1. Write 528-byte FP8 KV Cache Rows (exact match to sparse_mqa_fp8_cache.py)
//    Reads K at qkv_buf + k_offset, V at qkv_buf + v_offset (row stride qkv_row_stride).
// ============================================================================

__global__ void bc_mqa_fp8_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    uint8_t* __restrict__ kv_cache,
    int32_t M,
    int32_t pos0,
    int32_t k_offset,
    int32_t v_offset,
    int32_t qkv_row_stride
) {
    // 4 warps per token -> 1 warp per 128-element group (K0, K1, V0, V1)
    int32_t tok = (int32_t)blockIdx.x;
    if (tok >= M) return;
    int warp = (int)(threadIdx.x >> 5); // 0=K0, 1=K1, 2=V0, 3=V1
    int lane = (int)(threadIdx.x & 31);

    const __nv_bfloat16* row_in = qkv_buf + (int64_t)tok * qkv_row_stride;
    const __nv_bfloat16* src = (warp < 2) ? (row_in + k_offset + warp * 128)
                                          : (row_in + v_offset + (warp - 2) * 128);
    uint8_t* dst_row = kv_cache + (int64_t)(pos0 + tok) * BC_MQA_FP8_ROW_BYTES;
    uint8_t* dst_q = dst_row + warp * 128;
    float* dst_s = reinterpret_cast<float*>(dst_row + 512);

    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = __bfloat162float(src[lane * 4 + j]);
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = bc_warp_max(amax);
    float scale = bc_ue8m0_pow2_scale(amax, 0.0f);
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    if (lane == 0) dst_s[warp] = scale;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst_q[lane * 4 + j] = bc_f32_to_fp8_e4m3(vals[j] * inv_scale);
    }
}

// ============================================================================
// 2. Write 132-byte DSA Indexer FP8 K Cache (fused LayerNorm eps=1e-6 + UE8M0 quant)
//    Matches indexer.py _fused_indexer_k_norm_cache_kernel (amax_floor=1e-10).
// ============================================================================

__global__ void bc_indexer_k_write_kernel(
    const __nv_bfloat16* __restrict__ kw_buf,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    uint8_t* __restrict__ idx_k_cache,
    int32_t M,
    int32_t pos0,
    int32_t kw_row_stride,
    float eps
) {
    // 1 warp per token (4 elems/lane = 128)
    int32_t tok = (int32_t)blockIdx.x;
    if (tok >= M) return;
    int lane = (int)(threadIdx.x & 31);

    const __nv_bfloat16* src = kw_buf + (int64_t)tok * kw_row_stride;
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(src[lane * 4 + j]);
        sum += v[j];
    }
    float mean = bc_warp_sum(sum) * (1.0f / 128.0f);
    float var = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float d = v[j] - mean;
        var += d * d;
    }
    float rstd = rsqrtf(bc_warp_sum(var) * (1.0f / 128.0f) + eps);

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        float wn = __bfloat162float(k_norm_w[c]);
        float bn = __bfloat162float(k_norm_b[c]);
        // Match vLLM: cast normed to bf16 then back to f32 before FP8 quant
        float normed = __bfloat162float(__float2bfloat16_rn(fmaf((v[j] - mean) * rstd, wn, bn)));
        v[j] = normed;
        amax = fmaxf(amax, fabsf(normed));
    }
    amax = bc_warp_max(amax);
    float scale = bc_ue8m0_pow2_scale(amax, 1e-10f);
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    uint8_t* dst = idx_k_cache + (int64_t)(pos0 + tok) * BC_IDX_ROW_BYTES;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[lane * 4 + j] = bc_f32_to_fp8_e4m3(v[j] * inv_scale);
    }
    if (lane == 0) {
        *reinterpret_cast<float*>(dst + 128) = scale;
    }
}

// ============================================================================
// 3. DSA Lightning Indexer: Score + Top-K Selection (topk=2048)
//    - Fast path when (pos0 + tok + 1 <= topk): emits exact [0..pos] directly!
//    - Long-context path (> 2048): computes exact FP8 Lightning Indexer scores:
//        score(t, s) = k_scale[s] * sum_{h=0..7} (w_eff[t, h] * relu(dot(q_fp8[t, h], k_fp8[s])))
//      and runs exact bit-radix threshold selection for top-K indices!
// ============================================================================

__global__ void bc_indexer_q_prep_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ kw_buf,
    uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ w_eff_out,
    int32_t M,
    int32_t kw_row_stride
) {
    // Grid: (M, 8), 1 warp per (token, head)
    int32_t tok = (int32_t)blockIdx.x;
    int32_t h   = (int32_t)blockIdx.y;
    int lane = (int)(threadIdx.x & 31);
    if (tok >= M || h >= BC_IDX_N_HEADS) return;

    const __nv_bfloat16* src = q_in + ((int64_t)tok * BC_IDX_N_HEADS + h) * BC_IDX_HEAD_DIM;
    float v[4];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(src[lane * 4 + j]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = bc_warp_max(amax);
    float q_scale = bc_ue8m0_pow2_scale(amax, 1e-10f);
    float inv_scale = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;

    uint8_t* dst = q_fp8_out + ((int64_t)tok * BC_IDX_N_HEADS + h) * BC_IDX_HEAD_DIM;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[lane * 4 + j] = bc_f32_to_fp8_e4m3(v[j] * inv_scale);
    }
    if (lane == 0) {
        // weights_scale = 128^-0.5 * 8^-0.5 = 1/32 = 0.03125f
        float w_raw = __bfloat162float(kw_buf[(int64_t)tok * kw_row_stride + 128 + h]);
        w_eff_out[(int64_t)tok * BC_IDX_N_HEADS + h] = w_raw * q_scale * 0.03125f;
    }
}

__global__ void bc_indexer_score_kernel(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ scores_out,
    int32_t M,
    int32_t pos0,
    int32_t max_len
) {
    // Grid: ((max_len + 3) / 4, M), Block: 128 (4 warps = 4 key positions per block)
    int32_t tok = (int32_t)blockIdx.y;
    int32_t s = (int32_t)blockIdx.x * 4 + (int32_t)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (tok >= M || s >= max_len) return;

    int32_t seq_len = pos0 + tok + 1;
    if (s >= seq_len) {
        if (lane == 0) scores_out[(int64_t)tok * max_len + s] = -INFINITY;
        return;
    }

    const uint8_t* k_row = idx_k_cache + (int64_t)s * BC_IDX_ROW_BYTES;
    float k_scale = *reinterpret_cast<const float*>(k_row + 128);
    float kv[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) kv[j] = bc_fp8_e4m3_to_f32(k_row[lane * 4 + j]);

    float total = 0.0f;
    const uint8_t* q_tok = q_fp8 + (int64_t)tok * BC_IDX_N_HEADS * BC_IDX_HEAD_DIM;
    const float* w_tok = w_eff + (int64_t)tok * BC_IDX_N_HEADS;

    #pragma unroll
    for (int h = 0; h < BC_IDX_N_HEADS; ++h) {
        const uint8_t* qh = q_tok + h * BC_IDX_HEAD_DIM + lane * 4;
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) d = fmaf(bc_fp8_e4m3_to_f32(qh[j]), kv[j], d);
        float dot = bc_warp_sum(d);
        if (dot > 0.0f) total = fmaf(w_tok[h], dot, total);
    }
    if (lane == 0) {
        scores_out[(int64_t)tok * max_len + s] = total * k_scale;
    }
}

// Fast exact top-K selector over scores [M, max_len]:
// - When seq_len <= topk: writes [0 .. seq_len-1] directly.
// - When seq_len > topk: 256-bin IEEE-754 ordered-uint32 radix threshold selection (exact top-K!).
__device__ __forceinline__ uint32_t bc_f32_to_ordered_u32(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__global__ void bc_indexer_select_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ topk_indices,
    int32_t* __restrict__ valid_counts,
    int32_t M,
    int32_t pos0,
    int32_t max_len,
    int32_t topk
) {
    int32_t tok = (int32_t)blockIdx.x;
    if (tok >= M) return;
    int tid = (int)threadIdx.x; // 256 threads
    int32_t seq_len = pos0 + tok + 1;
    int32_t* out_idx = topk_indices + (int64_t)tok * topk;

    if (seq_len <= topk) {
        for (int32_t i = tid; i < seq_len; i += blockDim.x) out_idx[i] = i;
        if (tid == 0) valid_counts[tok] = seq_len;
        return;
    }

    const float* srow = scores + (int64_t)tok * max_len;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)topk;
        s_out_cnt = 0u;
    }
    __syncthreads();

    // 4-byte MSB-first radix narrowing to find the exact 32-bit threshold key of the top-K element
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        uint32_t pfx = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int32_t i = tid; i < seq_len; i += blockDim.x) {
            uint32_t k = bc_f32_to_ordered_u32(srow[i]);
            if ((k & mask) == pfx) {
                uint32_t bin = (k >> shift) & 0xFFu;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pfx | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    // Pass 1: emit strictly greater than threshold
    for (int32_t i = tid; i < seq_len; i += blockDim.x) {
        uint32_t k = bc_f32_to_ordered_u32(srow[i]);
        if (k > thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int32_t)pos < topk) out_idx[pos] = i;
        }
    }
    __syncthreads();
    // Pass 2: emit equal to threshold up to exact topk count
    for (int32_t i = tid; i < seq_len; i += blockDim.x) {
        uint32_t k = bc_f32_to_ordered_u32(srow[i]);
        if (k == thresh) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int32_t)pos < topk) out_idx[pos] = i;
        }
    }
    if (tid == 0) valid_counts[tok] = topk;
}

// ============================================================================
// 4. Sparse MQA FP8 Attention Forward (head_dim=256, 8 local Q heads, 1 KV head)
//    Exact match to vLLM sparse_mqa_triton.py (_compute_fp8_tile, scale = 1/16).
//    Split-K over selected indices for fast decode + clean merge!
// ============================================================================

__global__ void bc_sparse_mqa_fp8_split_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ valid_counts,
    float* __restrict__ mid_out,   // [M, n_heads, n_splits, 256]
    float* __restrict__ mid_lse,   // [M, n_heads, n_splits]
    int32_t M,
    int32_t n_heads,
    int32_t q_row_stride,
    int32_t topk,
    int32_t n_splits,
    float sm_scale
) {
    // Grid: (n_heads, n_splits, M), Block: 32 (1 warp handles 1 head x 1 split, 8 dims/lane!)
    const int32_t h = (int32_t)blockIdx.x;
    const int32_t sp = (int32_t)blockIdx.y;
    const int32_t tok = (int32_t)blockIdx.z;
    const int lane = (int)(threadIdx.x & 31);
    if (h >= n_heads || sp >= n_splits || tok >= M) return;

    const int32_t vc = valid_counts[tok];
    const int32_t per_split = (vc + n_splits - 1) / n_splits;
    const int32_t s_begin = sp * per_split;
    const int32_t s_end   = (s_begin + per_split < vc) ? (s_begin + per_split) : vc;

    const __nv_bfloat16* qh = q_buf + (int64_t)tok * q_row_stride + h * BC_MQA_HEAD_DIM;
    // Lane owns 4 elems in group 0 (0..127) and 4 elems in group 1 (128..255)
    float q0[4], q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        q0[j] = __bfloat162float(qh[lane * 4 + j]);
        q1[j] = __bfloat162float(qh[128 + lane * 4 + j]);
    }

    float e_max = -INFINITY;
    float e_sum = 0.0f;
    const int32_t* idx_row = topk_indices + (int64_t)tok * topk;

    for (int32_t i = s_begin; i < s_end; ++i) {
        int32_t kv_pos = idx_row[i];
        if (kv_pos < 0) continue;
        const uint8_t* row = kv_cache + (int64_t)kv_pos * BC_MQA_FP8_ROW_BYTES;
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float sk0 = scales[0], sk1 = scales[1], sv0 = scales[2], sv1 = scales[3];

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = fmaf(q0[j], bc_fp8_e4m3_to_f32(row[lane * 4 + j]), d0);
            d1 = fmaf(q1[j], bc_fp8_e4m3_to_f32(row[128 + lane * 4 + j]), d1);
        }
        float qk = (bc_warp_sum(d0) * sk0 + bc_warp_sum(d1) * sk1) * sm_scale;

        float n_max = fmaxf(e_max, qk);
        float alpha = (e_max == -INFINITY) ? 0.0f : expf(e_max - n_max);
        float p = expf(qk - n_max);
        e_sum = e_sum * alpha + p;
        e_max = n_max;

        float p0 = p * sv0;
        float p1 = p * sv1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[j] = fmaf(p0, bc_fp8_e4m3_to_f32(row[256 + lane * 4 + j]), acc0[j] * alpha);
            acc1[j] = fmaf(p1, bc_fp8_e4m3_to_f32(row[384 + lane * 4 + j]), acc1[j] * alpha);
        }
    }

    int64_t mid_idx = ((int64_t)tok * n_heads + h) * n_splits + sp;
    float* mo = mid_out + mid_idx * BC_MQA_HEAD_DIM;
    float inv_sum = (e_sum > 0.0f) ? (1.0f / e_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mo[lane * 4 + j]       = acc0[j] * inv_sum;
        mo[128 + lane * 4 + j] = acc1[j] * inv_sum;
    }
    if (lane == 0) {
        mid_lse[mid_idx] = (e_sum > 0.0f) ? (e_max + logf(e_sum)) : -INFINITY;
    }
}

__global__ void bc_sparse_mqa_merge_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    __nv_bfloat16* __restrict__ out_buf,
    int32_t M,
    int32_t n_heads,
    int32_t n_splits
) {
    // Grid: (n_heads, M), Block: 256 (1 thread per head_dim element)
    const int32_t h = (int32_t)blockIdx.x;
    const int32_t tok = (int32_t)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (h >= n_heads || tok >= M || d >= BC_MQA_HEAD_DIM) return;

    int64_t base = ((int64_t)tok * n_heads + h) * n_splits;
    float e_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        e_max = fmaxf(e_max, mid_lse[base + s]);
    }
    float acc = 0.0f;
    float e_sum = 0.0f;
    if (e_max > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            float l = mid_lse[base + s];
            if (l > -INFINITY) {
                float w = expf(l - e_max);
                e_sum += w;
                acc = fmaf(w, mid_out[(base + s) * BC_MQA_HEAD_DIM + d], acc);
            }
        }
    }
    float res = (e_sum > 0.0f) ? (acc / e_sum) : 0.0f;
    out_buf[((int64_t)tok * n_heads + h) * BC_MQA_HEAD_DIM + d] = __float2bfloat16_rn(res);
}

// Fast single-split path when n_splits == 1 (writes directly to BF16 out_buf, zero merge!)
__global__ void bc_sparse_mqa_fp8_direct_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const uint8_t* __restrict__ kv_cache,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ valid_counts,
    __nv_bfloat16* __restrict__ out_buf,
    int32_t M,
    int32_t n_heads,
    int32_t q_row_stride,
    int32_t topk,
    float sm_scale
) {
    const int32_t h = (int32_t)blockIdx.x;
    const int32_t tok = (int32_t)blockIdx.y;
    const int lane = (int)(threadIdx.x & 31);
    if (h >= n_heads || tok >= M) return;

    const int32_t vc = valid_counts[tok];
    const __nv_bfloat16* qh = q_buf + (int64_t)tok * q_row_stride + h * BC_MQA_HEAD_DIM;
    float q0[4], q1[4];
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        q0[j] = __bfloat162float(qh[lane * 4 + j]);
        q1[j] = __bfloat162float(qh[128 + lane * 4 + j]);
    }

    float e_max = -INFINITY;
    float e_sum = 0.0f;
    const int32_t* idx_row = topk_indices + (int64_t)tok * topk;

    for (int32_t i = 0; i < vc; ++i) {
        int32_t kv_pos = idx_row[i];
        if (kv_pos < 0) continue;
        const uint8_t* row = kv_cache + (int64_t)kv_pos * BC_MQA_FP8_ROW_BYTES;
        const float* scales = reinterpret_cast<const float*>(row + 512);
        float sk0 = scales[0], sk1 = scales[1], sv0 = scales[2], sv1 = scales[3];

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = fmaf(q0[j], bc_fp8_e4m3_to_f32(row[lane * 4 + j]), d0);
            d1 = fmaf(q1[j], bc_fp8_e4m3_to_f32(row[128 + lane * 4 + j]), d1);
        }
        float qk = (bc_warp_sum(d0) * sk0 + bc_warp_sum(d1) * sk1) * sm_scale;

        float n_max = fmaxf(e_max, qk);
        float alpha = (e_max == -INFINITY) ? 0.0f : expf(e_max - n_max);
        float p = expf(qk - n_max);
        e_sum = e_sum * alpha + p;
        e_max = n_max;

        float p0 = p * sv0;
        float p1 = p * sv1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0[j] = fmaf(p0, bc_fp8_e4m3_to_f32(row[256 + lane * 4 + j]), acc0[j] * alpha);
            acc1[j] = fmaf(p1, bc_fp8_e4m3_to_f32(row[384 + lane * 4 + j]), acc1[j] * alpha);
        }
    }

    __nv_bfloat16* out_h = out_buf + ((int64_t)tok * n_heads + h) * BC_MQA_HEAD_DIM;
    float inv_sum = (e_sum > 0.0f) ? (1.0f / e_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_h[lane * 4 + j]       = __float2bfloat16_rn(acc0[j] * inv_sum);
        out_h[128 + lane * 4 + j] = __float2bfloat16_rn(acc1[j] * inv_sum);
    }
}

extern "C" {

int32_t bc_mqa_fp8_kv_write(
    uint64_t d_qkv_bf16, uint64_t d_kv_cache_u8,
    int32_t m, int32_t pos0, int32_t k_offset, int32_t v_offset, int32_t qkv_row_stride
) {
    bc_mqa_fp8_kv_write_kernel<<<m, 128, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_qkv_bf16, (uint8_t*)d_kv_cache_u8,
        m, pos0, k_offset, v_offset, qkv_row_stride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_indexer_k_write(
    uint64_t d_kw_bf16, uint64_t d_k_norm_w, uint64_t d_k_norm_b,
    uint64_t d_idx_k_cache_u8, int32_t m, int32_t pos0, int32_t kw_row_stride, float eps
) {
    bc_indexer_k_write_kernel<<<m, 32, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_kw_bf16, (const __nv_bfloat16*)d_k_norm_w,
        (const __nv_bfloat16*)d_k_norm_b, (uint8_t*)d_idx_k_cache_u8,
        m, pos0, kw_row_stride, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_indexer_topk(
    uint64_t d_q_bf16, uint64_t d_kw_bf16, uint64_t d_idx_k_cache_u8,
    uint64_t d_q_fp8_scratch, uint64_t d_weff_scratch, uint64_t d_scores_scratch,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    int32_t m, int32_t pos0, int32_t kw_row_stride, int32_t topk
) {
    cudaStream_t st = bc_get_stream();
    int32_t max_len = pos0 + m;
    if (max_len > topk) {
        dim3 qgrid(m, BC_IDX_N_HEADS);
        bc_indexer_q_prep_kernel<<<qgrid, 32, 0, st>>>(
            (const __nv_bfloat16*)d_q_bf16, (const __nv_bfloat16*)d_kw_bf16,
            (uint8_t*)d_q_fp8_scratch, (float*)d_weff_scratch, m, kw_row_stride);
        dim3 sgrid((max_len + 3) / 4, m);
        bc_indexer_score_kernel<<<sgrid, 128, 0, st>>>(
            (const uint8_t*)d_q_fp8_scratch, (const float*)d_weff_scratch,
            (const uint8_t*)d_idx_k_cache_u8, (float*)d_scores_scratch, m, pos0, max_len);
    }
    bc_indexer_select_topk_kernel<<<m, 256, 0, st>>>(
        (const float*)d_scores_scratch, (int32_t*)d_topk_indices_i32,
        (int32_t*)d_valid_counts_i32, m, pos0, max_len, topk);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_sparse_mqa_fp8_fwd(
    uint64_t d_q_bf16, uint64_t d_kv_cache_u8,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    uint64_t d_mid_out_f32, uint64_t d_mid_lse_f32,
    uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t q_row_stride, int32_t topk, int32_t max_valid_hint
) {
    cudaStream_t st = bc_get_stream();
    constexpr float SM_SCALE = 0.0625f; // 256^-0.5
    int32_t n_splits = 1;
    if (m <= 4 && max_valid_hint > 1024 && d_mid_out_f32 != 0 && d_mid_lse_f32 != 0) {
        n_splits = 8;
    }
    if (n_splits == 1) {
        dim3 grid(n_heads, m);
        bc_sparse_mqa_fp8_direct_kernel<<<grid, 32, 0, st>>>(
            (const __nv_bfloat16*)d_q_bf16, (const uint8_t*)d_kv_cache_u8,
            (const int32_t*)d_topk_indices_i32, (const int32_t*)d_valid_counts_i32,
            (__nv_bfloat16*)d_out_bf16, m, n_heads, q_row_stride, topk, SM_SCALE);
    } else {
        dim3 sgrid(n_heads, n_splits, m);
        bc_sparse_mqa_fp8_split_kernel<<<sgrid, 32, 0, st>>>(
            (const __nv_bfloat16*)d_q_bf16, (const uint8_t*)d_kv_cache_u8,
            (const int32_t*)d_topk_indices_i32, (const int32_t*)d_valid_counts_i32,
            (float*)d_mid_out_f32, (float*)d_mid_lse_f32,
            m, n_heads, q_row_stride, topk, n_splits, SM_SCALE);
        dim3 mgrid(n_heads, m);
        bc_sparse_mqa_merge_kernel<<<mgrid, 256, 0, st>>>(
            (const float*)d_mid_out_f32, (const float*)d_mid_lse_f32,
            (__nv_bfloat16*)d_out_bf16, m, n_heads, n_splits);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
