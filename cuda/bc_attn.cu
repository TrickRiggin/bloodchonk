// BloodChonk — Mistral 5 DSA Lightning Indexer + Sparse MQA FP8 KV Cache (head_dim=256, NoPE).
// Exact equations verified against vLLM sparse_mqa_fp8_cache.py, sparse_mqa_triton.py, indexer.py.

#include "bc_common.cuh"
#include <float.h>
#include <type_traits>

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

template<int TILE, int LANES = 32>
__device__ __forceinline__ float bc_packed_sum(float (&d)[TILE]) {
    constexpr int GROUP = LANES / TILE;
    int lane = threadIdx.x & 31;
    // Pack the independent dot products into disjoint lane groups
    // as each XOR butterfly halves the live partial sums. The offsets
    // and arithmetic match the serial butterfly for the given lane group.
    #pragma unroll
    for (int live = TILE / 2; live > 0; live /= 2) {
        int offset = live * GROUP;
        bool upper = lane & offset;
        #pragma unroll
        for (int i = 0; i < live; ++i) {
            float send = upper ? d[i] : d[i + live];
            float keep = upper ? d[i + live] : d[i];
            d[i] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
        }
    }
    float dot = d[0];
    #pragma unroll
    for (int offset = GROUP/2; offset > 0; offset >>= 1)
        dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    return dot;
}

static constexpr int BC_SCORE_TILE = 16;

__device__ __forceinline__ void bc_score_tile(
    const uint8_t* __restrict__ q_fp8, const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache, float* dst, int tok, int start,
    int limit, int max_len, const int* ids
) {
    // Each eight-lane group covers four keys. Fold offsets 16 and 8
    // within a lane and then 4, 2 and 1 within that group. This is the
    // original FP32 reduction tree, including the four-product FMA order.
    constexpr int L = 4, T = 4, G = 32 / L, TILE = BC_SCORE_TILE;
    static_assert(TILE == L * T);
    const int lane = threadIdx.x & 31;
    auto entry = [&](int k) {
        int at = min(k, limit - 1);
        return ids ? ids[at] : at;
    };
    const uint8_t* q = q_fp8 + (int64_t)tok * BC_IDX_N_HEADS * BC_IDX_HEAD_DIM + lane % G * 4;
    const float* weights = w_eff + (int64_t)tok * BC_IDX_N_HEADS;
    float2 k01[T][L], k23[T][L];
    constexpr int GROUP = G / T;
    const int key = start + lane / GROUP;
    const auto* row = idx_k_cache + (int64_t)entry(key) * BC_IDX_ROW_BYTES;
    const float scale = *reinterpret_cast<const float*>(row + 128);
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < T; ++i) {
        const uint8_t* k = idx_k_cache + (int64_t)entry(start + (lane / G) * T + i) * BC_IDX_ROW_BYTES;
        #pragma unroll
        for (int j = 0; j < L; ++j) {
            uint32_t kp = *reinterpret_cast<const uint32_t*>(k + (lane % G + j * G) * 4);
            k01[i][j] = bc_fp8x2_to_f32x2((uint16_t)kp);
            k23[i][j] = bc_fp8x2_to_f32x2((uint16_t)(kp >> 16));
        }
    }
    #pragma unroll
    for (int h = 0; h < BC_IDX_N_HEADS; ++h) {
        float v[T][L];
        #pragma unroll
        for (int j = 0; j < L; ++j) {
            uint32_t qp = *reinterpret_cast<const uint32_t*>(q + h * BC_IDX_HEAD_DIM + j * G * 4);
            float2 a = bc_fp8x2_to_f32x2((uint16_t)qp);
            float2 b = bc_fp8x2_to_f32x2((uint16_t)(qp >> 16));
            #pragma unroll
            for (int i = 0; i < T; ++i) {
                v[i][j] = fmaf(a.x, k01[i][j].x, fmaf(a.y, k01[i][j].y, fmaf(b.x, k23[i][j].x, b.y * k23[i][j].y)));
            }
        }
        float d[T];
        #pragma unroll
        for (int i = 0; i < T; ++i) {
            d[i] = (v[i][0] + v[i][2]) + (v[i][1] + v[i][3]);
        }
        float dot = bc_packed_sum<T, G>(d);
        if (dot > 0.0f) total = fmaf(weights[h], dot, total);
    }
    if (lane % GROUP == 0 && key < max_len)
        dst[key] = key < limit ? total * scale : -INFINITY;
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
    constexpr int TILE = BC_SCORE_TILE;
    const int tok = blockIdx.y;
    const int block = blockIdx.x + blockIdx.z * gridDim.x;
    const int start = (block * 4 + threadIdx.x / 32) * TILE;
    const int lane = threadIdx.x & 31;
    const int limit = pos0 + tok + 1;
    if (start >= max_len || tok >= M) return;
    float* dst = scores_out + (int64_t)tok * max_len;
    if (start >= limit) {
        if (lane < TILE && start + lane < max_len) dst[start + lane] = -INFINITY;
        return;
    }
    bc_score_tile(q_fp8, w_eff, idx_k_cache, dst, tok, start, limit, max_len, nullptr);
}

// Fast exact top-K selector over scores [M, max_len]:
// - When seq_len <= topk: writes [0 .. seq_len-1] directly.
// - When seq_len > topk: 256-bin IEEE-754 ordered-uint32 radix threshold selection (exact top-K!).
__device__ __forceinline__ uint32_t bc_f32_to_ordered_u32(float f) {
    uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ void bc_narrow_digit(
    const uint32_t* hist, int shift, uint32_t prefix, uint32_t rem,
    uint32_t* next, uint32_t* remaining
) {
    int tid = threadIdx.x;
    int hi = 255 - tid * 8;
    uint32_t count = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) count += hist[hi - i];
    uint32_t inclusive = count;
    #pragma unroll
    for (int off = 1; off < 32; off *= 2) {
        uint32_t val = __shfl_up_sync(0xffffffffu, inclusive, off);
        if (tid >= off) inclusive += val;
    }
    uint32_t before = inclusive - count;
    // The caller can store the next prefix and remaining rank over
    // the inputs. All 32 lanes must finish reading them before the
    // winning lane publishes either result. Shuffles do not fence memory.
    __syncwarp();
    if (before < rem && rem <= inclusive) {
        rem -= before;
        int bin = hi;
        while (hist[bin] < rem) rem -= hist[bin--];
        *next = prefix | ((uint32_t)bin << shift);
        *remaining = rem;
    }
}

__device__ __forceinline__ void bc_emit_ordered(
    const float* srow, int* out_idx, int seq_len, uint32_t threshold, uint32_t ties,
    int offset, uint32_t gt_before, uint32_t eq_before_part,
    const int* original = nullptr
) {
    int tid = threadIdx.x;
    __shared__ uint32_t n_greater[8], n_equal[8];
    const int warp = tid >> 5, lane = tid & 31;
    const uint32_t left = (1u << lane) - 1u;
    const int span = ((seq_len + 255) / 256) * 32;
    const int start = warp * span, end = min(start + span, seq_len);
    uint32_t gt = 0, eq = 0;
    for (int b = start; b < end; b += 32) {
        int i = b + lane;
        uint32_t key = i < end ? bc_f32_to_ordered_u32(srow[i]) : 0;
        gt += __popc(__ballot_sync(0xffffffffu, i < end && key > threshold));
        eq += __popc(__ballot_sync(0xffffffffu, i < end && key == threshold));
    }
    if (!lane) { n_greater[warp] = gt; n_equal[warp] = eq; }
    __syncthreads();
    gt = gt_before;
    eq = eq_before_part;
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        if (j < warp) { gt += n_greater[j]; eq += n_equal[j]; }
    }
    for (int b = start; b < end; b += 32) {
        int i = b + lane;
        uint32_t key = i < end ? bc_f32_to_ordered_u32(srow[i]) : 0;
        uint32_t more = __ballot_sync(0xffffffffu, i < end && key > threshold);
        uint32_t same = __ballot_sync(0xffffffffu, i < end && key == threshold);
        uint32_t eq_before = eq + __popc(same & left);
        if (i < end && (key > threshold || (key == threshold && eq_before < ties))) {
            out_idx[gt + __popc(more & left) + min(eq_before, ties)] = original ? original[i] : offset + i;
        }
        gt += __popc(more);
        eq += __popc(same);
    }
}

// At decode there may be only one long row. Split it among CTAs so that
// threshold selection can use the whole GPU. All 4 passes operate on the
// original float keys, with no score quantization or candidate truncation.
struct BcTopKRow {
    uint32_t hist[32][256];
    uint32_t prefix, remaining;
    uint32_t greater[32], equal[32];
};
static_assert(sizeof(BcTopKRow) <= 65536 * sizeof(float));

__global__ void bc_histogram_parts(
    const float* scores, BcTopKRow* work, int pos0, int width, int shift
) {
    int part = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    auto& row = work[tok];
    uint32_t prefix = shift == 24 ? 0 : row.prefix;
    uint32_t mask = shift == 24 ? 0 : (~0u << (shift + 8));
    const float* x = scores + (int64_t)tok * width;
    int n = pos0 + tok + 1;
    int span = ((n + gridDim.x * 256 - 1) / (gridDim.x * 256)) * 256;
    int end = min(n, (part + 1) * span);
    __shared__ uint32_t hist[256];
    hist[tid] = 0;
    __syncthreads();
    for (int i = part * span + tid; i < end; i += 256) {
        uint32_t key = bc_f32_to_ordered_u32(x[i]);
        if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    row.hist[part][tid] = hist[tid];
}

__global__ void bc_pick_digit(BcTopKRow* work, int shift, int parts, uint32_t topk) {
    auto& row = work[blockIdx.x];
    const int tid = threadIdx.x;
    uint32_t sum = 0;
    for (int p = 0; p < parts; ++p) sum += row.hist[p][tid];
    __shared__ uint32_t hist[256];
    hist[tid] = sum;
    __syncthreads();
    if (tid < 32) {
        uint32_t prefix = shift == 24 ? 0 : row.prefix;
        uint32_t rem = shift == 24 ? topk : row.remaining;
        bc_narrow_digit(hist, shift, prefix, rem, &row.prefix, &row.remaining);
    }
}

__global__ void bc_count_parts(const float* scores, BcTopKRow* work, int pos0, int width) {
    int part = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    auto& row = work[tok];
    const float* x = scores + (int64_t)tok * width;
    int n = pos0 + tok + 1;
    int span = ((n + gridDim.x * 256 - 1) / (gridDim.x * 256)) * 256;
    int end = min(n, (part + 1) * span);
    uint32_t key = row.prefix;
    uint32_t gt = 0, eq = 0;
    for (int i = part * span + tid; i < end; i += 256) {
        uint32_t v = bc_f32_to_ordered_u32(x[i]);
        gt += v > key;
        eq += v == key;
    }
    __shared__ uint32_t g[8], e[8];
    gt = __reduce_add_sync(0xffffffffu, gt);
    eq = __reduce_add_sync(0xffffffffu, eq);
    if (!(tid & 31)) { g[tid/32] = gt; e[tid/32] = eq; }
    __syncthreads();
    if (tid < 32) {
        gt = __reduce_add_sync(0xffffffffu, tid < 8 ? g[tid] : 0u);
        eq = __reduce_add_sync(0xffffffffu, tid < 8 ? e[tid] : 0u);
        if (!tid) { row.greater[part] = gt; row.equal[part] = eq; }
    }
}

__global__ void bc_emit_parts(const float* scores, const BcTopKRow* work,
                              int* output, int* counts, int pos0, int width, int topk) {
    int part = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x & 31;
    const auto& row = work[tok];
    int n = pos0 + tok + 1;
    int span = ((n + gridDim.x * 256 - 1) / (gridDim.x * 256)) * 256;
    int lo = part * span, hi = min(n, lo + span);
    if (lo >= n) return;
    uint32_t gt = __reduce_add_sync(0xffffffffu, lane < part ? row.greater[lane] : 0u);
    uint32_t eq = __reduce_add_sync(0xffffffffu, lane < part ? row.equal[lane] : 0u);
    bc_emit_ordered(scores + (int64_t)tok * width + lo, output + (int64_t)tok * topk,
                    hi - lo, row.prefix, row.remaining, lo, gt, eq);
    if (!part && !threadIdx.x) counts[tok] = topk;
}

__device__ __forceinline__ void bc_select_ordered_row(
    const float* srow, int* out_idx, int seq_len, int topk, const int* original
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;

    if (tid == 0) {
        s_prefix = 0u;
        s_rem = (uint32_t)topk;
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
        // One warp scans 32 groups of 8 bins, in descending order.
        // The single winning lane then selects within its group.
        if (tid < 32) bc_narrow_digit(s_hist, shift, pfx, s_rem, &s_prefix, &s_rem);
        __syncthreads();
    }

    // After the last pass s_rem is exactly the number of threshold ties
    // to retain. Give each warp a contiguous range and combine counts once.
    // Within each warp, ballots preserve ascending indices, including ties.
    bc_emit_ordered(srow, out_idx, seq_len, s_prefix, s_rem, 0, 0, 0, original);
}

// Two last children occupy different physical cache rows. For a second
// child, select over the logical path first (including ties), then map
// its last key back to the original physical address.
template<bool Siblings>
__global__ void bc_indexer_select_topk_kernel(
    float* __restrict__ scores,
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
    bool second = Siblings && tok + 1 == M;
    int32_t seq_len = pos0 + tok + 1 - int(second);
    int32_t* out_idx = topk_indices + (int64_t)tok * topk;

    if (seq_len <= topk) {
        for (int32_t i = tid; i < seq_len; i += blockDim.x) out_idx[i] = i + int(second && i + 1 == seq_len);
        if (tid == 0) valid_counts[tok] = seq_len;
        return;
    }

    float* srow = scores + (int64_t)tok * max_len;
    if (second) {
        if (tid == 0) srow[seq_len - 1] = srow[seq_len];
        __syncthreads();
    }
    bc_select_ordered_row(srow, out_idx, seq_len, topk, nullptr);
    if (second) {
        __syncthreads();
        for (int i = tid; i < topk; i += blockDim.x) {
            if (out_idx[i] == seq_len - 1) out_idx[i] = seq_len;
        }
    }
    if (!tid) valid_counts[tok] = topk;
}

// Coarse bin of an IEEE score. Saturation can only add candidates.
// Within each sign, compare exponent and the leading mantissa bits.
// This is monotone in bc_f32_to_ordered_u32, including both zeros.
__device__ __forceinline__ unsigned bc_score_bin(float score) {
    unsigned word = __float_as_uint(score);
    // Sixteen bins per power of two. The central range starts
    // at 2^-4 (biased exponent 123) and ends just below 2^4.
    constexpr int mantissa = 4;
    constexpr int start = (127 - 4) << mantissa;
    int high = (word & 0x7fffffffu) >> (23 - mantissa);
    int bin = min(127, max(0, high - start));
    return (word >> 31) ? 127 - bin : 128 + bin;
}

// One block per long causal row. First retain every score in or above
// the bin containing the kth result. Exact selection sees original floats
// in original index order. If the full bin does not fit, use the entire row.
__global__ void bc_compact_topk_kernel(
    const float* __restrict__ scores, int* __restrict__ output, int* __restrict__ valid,
    int pos0, int stride, int topk
) {
    constexpr int warps = 8;
    constexpr int capacity = 3200;
    __shared__ uint32_t hist[warps][256], totals[256], cut, left, counts[warps];
    __shared__ float values[capacity];
    __shared__ int indices[capacity];

    int row = blockIdx.x, length = pos0 + row + 1;
    const float* src = scores + (int64_t)row * stride;
    int* dst = output + (int64_t)row * topk;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int span = ((length + 255) / 256) * 32;
    int start = warp * span, end = min(start + span, length);
    auto* bins = hist[warp];
    #pragma unroll
    for (int j = lane; j < 256; j += 32) bins[j] = 0;
    __syncwarp();
    #pragma unroll 4
    for (int i = start + lane; i < end; i += 32) atomicAdd(bins + bc_score_bin(src[i]), 1u);
    __syncthreads();
    unsigned sum = 0;
    #pragma unroll
    for (int j = 0; j < warps; ++j) sum += hist[j][tid];
    totals[tid] = sum;
    __syncthreads();
    if (!warp) bc_narrow_digit(totals, 0, 0, topk, &cut, &left);
    __syncthreads();
    const unsigned digit = cut;
    const unsigned count = topk - left + totals[digit];
    const int* original = nullptr;
    if (count <= capacity) {
        // Concatenate warp ranges in order, then write lanes in order.
        unsigned n = 0;
        for (int i = digit + lane; i < 256; i += 32) n += bins[i];
        n = __reduce_add_sync(0xffffffffu, n);
        if (!lane) counts[warp] = n;
        __syncthreads();
        unsigned cursor = 0;
        #pragma unroll
        for (int j = 0; j < warps - 1; ++j) if (j < warp) cursor += counts[j];
        unsigned before = (1u << lane) - 1u;
        #pragma unroll 4
        for (int b = start; b < end; b += 32) {
            int i = b + lane;
            float v = i < end ? src[i] : 0.0f;
            bool keep = i < end && bc_score_bin(v) >= digit;
            unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                unsigned at = cursor + __popc(mask & before);
                values[at] = v;
                indices[at] = i;
            }
            cursor += __popc(mask);
        }
        length = count;
        src = values;
        original = indices;
    }
    __syncthreads();
    bc_select_ordered_row(src, dst, length, topk, original);
    if (!tid) valid[row] = topk;
}

#include "bc_index_bounds.cuh"

// ============================================================================
// 4. Sparse MQA FP8 Attention Forward (head_dim=256, 8 local Q heads, 1 KV head)
//    Exact match to vLLM sparse_mqa_triton.py (_compute_fp8_tile, scale = 1/16).
//    Split-K over selected indices for fast decode + clean merge!
// ============================================================================

// Bit-exact with the scalar decode path. Issue several independent gathers
// before consuming them in index order. Do not reassociate either softmax or dot.
__device__ __forceinline__ void bc_decode_segment(
    const uint8_t* kv, const int32_t* indices, int begin, int end,
    const float (&q0)[4], const float (&q1)[4], float scale,
    float (&a0)[4], float (&a1)[4], float& e_max, float& e_sum
) {
    constexpr int TILE = 16, DOT = 8, LANES = 32 / DOT;
    const int lane = threadIdx.x & 31;
    for (int base = begin; base < end; base += TILE) {
        uint32_t k0[TILE], k1[TILE], v0[TILE], v1[TILE];
        float4 sf[TILE];
        int idx[TILE];
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            idx[t] = (base + t < end) ? indices[base + t] : -1;
        }
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            if (idx[t] >= 0) {
                const uint8_t* row = kv + (int64_t)idx[t] * BC_MQA_FP8_ROW_BYTES;
                const uint32_t* p = reinterpret_cast<const uint32_t*>(row) + lane;
                k0[t] = p[0]; k1[t] = p[32];
                v0[t] = p[64]; v1[t] = p[96];
                sf[t] = *reinterpret_cast<const float4*>(row + 512);
            }
        }
        #pragma unroll
        for (int first = 0; first < TILE; first += DOT) {
            float d0[DOT] = {}, d1[DOT] = {};
            #pragma unroll
            for (int r = 0; r < DOT; ++r) {
                const int t = first + r;
                if (idx[t] < 0) continue;
                #pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    float2 ka = bc_fp8x2_to_f32x2((uint16_t)(k0[t] >> (8*j)));
                    float2 kb = bc_fp8x2_to_f32x2((uint16_t)(k1[t] >> (8*j)));
                    d0[r] = fmaf(q0[j], ka.x, d0[r]); d0[r] = fmaf(q0[j+1], ka.y, d0[r]);
                    d1[r] = fmaf(q1[j], kb.x, d1[r]); d1[r] = fmaf(q1[j+1], kb.y, d1[r]);
                }
            }
            float dot0 = bc_packed_sum(d0), dot1 = bc_packed_sum(d1);
            // Same shortcut as the prefill kernel. A lane group owns
            // one complete dot, so the vote covers all keys in this tile.
            float score = -INFINITY;
            bool valid = false;
            #pragma unroll
            for (int j = 0; j < DOT; ++j) {
                const int t = first + j;
                if (lane / LANES == j && idx[t] >= 0) {
                    valid = true;
                    score = (dot0 * sf[t].x + dot1 * sf[t].y) * scale;
                }
            }
            auto accumulate = [&](int t, float alpha, float p) {
                e_sum = e_sum * alpha + p;
                float p0 = p * sf[t].z;
                float p1 = p * sf[t].w;
                #pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    float2 va = bc_fp8x2_to_f32x2((uint16_t)(v0[t] >> (8*j)));
                    float2 vb = bc_fp8x2_to_f32x2((uint16_t)(v1[t] >> (8*j)));
                    a0[j] = fmaf(p0, va.x, a0[j] * alpha);
                    a0[j+1] = fmaf(p0, va.y, a0[j+1] * alpha);
                    a1[j] = fmaf(p1, vb.x, a1[j] * alpha);
                    a1[j+1] = fmaf(p1, vb.y, a1[j+1] * alpha);
                }
            };
            if (__all_sync(0xffffffffu, valid && isfinite(e_max) && score <= e_max)) {
                float weights = expf(score - e_max);
                #pragma unroll
                for (int r = 0; r < DOT; ++r)
                    accumulate(first + r, 1.0f, __shfl_sync(0xffffffffu, weights, r * LANES));
            } else {
                #pragma unroll
                for (int r = 0; r < DOT; ++r) {
                    const int t = first + r;
                    if (idx[t] < 0) continue;
                    float qk = __shfl_sync(0xffffffffu, score, r * LANES);
                    float next_max = fmaxf(e_max, qk);
                    float alpha = e_max == -INFINITY ? 0.0f : expf(e_max - next_max);
                    accumulate(t, alpha, expf(qk - next_max));
                    e_max = next_max;
                }
            }
        }
    }
}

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

    bc_decode_segment(kv_cache, idx_row, s_begin, s_end, q0, q1, sm_scale, acc0, acc1, e_max, e_sum);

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

    bc_decode_segment(kv_cache, idx_row, 0, vc, q0, q1, sm_scale, acc0, acc1, e_max, e_sum);

    __nv_bfloat16* out_h = out_buf + ((int64_t)tok * n_heads + h) * BC_MQA_HEAD_DIM;
    float inv_sum = (e_sum > 0.0f) ? (1.0f / e_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_h[lane * 4 + j]       = __float2bfloat16_rn(acc0[j] * inv_sum);
        out_h[128 + lane * 4 + j] = __float2bfloat16_rn(acc1[j] * inv_sum);
    }
}

// One block per query token. Warps share the double-buffered K/V
// rows. Each warp unpacks every FP8 pair once for its group of query
// heads, with separate FP32 softmax and output accumulators per head.
template <int TILE_K, int HEADS, int V, bool Local = false>
__global__ void bc_sparse_mqa_fp8_prefill_sharedkv_kernel(const __nv_bfloat16* __restrict__ q_buf,
                                                          const uint8_t* __restrict__ kv_cache,
                                                          const int32_t* __restrict__ topk_indices,
                                                          const int32_t* __restrict__ valid_counts,
                                                          __nv_bfloat16* __restrict__ out_buf, int32_t M,
                                                          int32_t n_heads, int32_t q_row_stride, int32_t topk,
                                                          float sm_scale) {
    static_assert(8 % HEADS == 0 && TILE_K <= 32 && TILE_K % V == 0 && 32 % V == 0);
    constexpr int WARPS = (Local ? 16 : 8) / HEADS, THREADS = 32 * WARPS, LANES = 32 / V;
    __shared__ alignas(16) uint8_t s_kv[2][TILE_K][BC_MQA_FP8_ROW_BYTES];
    __shared__ unsigned masks[2];
    const int32_t tok = Local ? blockIdx.x / 2 : blockIdx.x;
    const int group = Local ? (blockIdx.x % 2) * 2 : 0;
    if (tok >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t vc = valid_counts[tok];
    const int32_t* idx_row = topk_indices + (int64_t)tok * topk;

    float q0[HEADS][4] = {}, q1[HEADS][4] = {}, acc0[HEADS][4] = {}, acc1[HEADS][4] = {};
    float e_max[HEADS], e_sum[HEADS] = {};
#pragma unroll
    for (int h = 0; h < HEADS; h++) {
        e_max[h] = -INFINITY;
        int head = warp + WARPS * h;
        if (head < n_heads) {
            int row = Local ? tok + (group + head / 8) * M : tok;
            const __nv_bfloat16* qh = q_buf + (int64_t)row * q_row_stride + (Local ? (head & 7) : head) * BC_MQA_HEAD_DIM;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                q0[h][j] = __bfloat162float(qh[lane * 4 + j]);
                q1[h][j] = __bfloat162float(qh[128 + lane * 4 + j]);
            }
        }
    }
    // Stage K/V directly into shared memory. Issue the following tile
    // before computing the current one, keeping softmax in index order.
    auto stage = [&](int base, int phase) {
#pragma unroll
        for (int u = tid; u < TILE_K * 32; u += THREADS) {
            int r = u / 32, col = (u & 31) * 16;
            if (base + r < vc) {
                int idx = idx_row[base + r];
                if (idx >= 0) {
                    unsigned dst = (unsigned)__cvta_generic_to_shared(&s_kv[phase][r][col]);
                    const auto* src = kv_cache + (int64_t)idx * BC_MQA_FP8_ROW_BYTES + col;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
                }
            }
        }
        if (!warp) {
            int idx = tid < TILE_K && base + tid < vc ? idx_row[base + tid] : -1;
            unsigned flags = __ballot_sync(0xffffffffu, idx >= 0);
            if (!tid) masks[phase] = flags;
            if (idx >= 0) {
                unsigned dst = (unsigned)__cvta_generic_to_shared(&s_kv[phase][tid][512]);
                const auto* src = kv_cache + (int64_t)idx * BC_MQA_FP8_ROW_BYTES + 512;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int phase = 0;
    stage(0, phase);
    for (int i0 = 0; i0 < vc; i0 += TILE_K) {
        int tile_n = min(vc - i0, TILE_K);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (i0 + TILE_K < vc) stage(i0 + TILE_K, phase ^ 1);
        if (warp < n_heads) {

            unsigned used = masks[phase];
            for (int r = 0; r < tile_n; r += V) {
                // Use the staged mask for holes and partial groups.
                auto attend = [&](bool full) {
                    float d0[HEADS][V], d1[HEADS][V];
                    bool valid[V];
#pragma unroll
                    for (int j = 0; j < V; ++j) {
                        valid[j] = full || ((used >> (r + j)) & 1);
                        const uint8_t* row = s_kv[phase][r + j];
                        uint32_t kp0 = valid[j] ? *reinterpret_cast<const uint32_t*>(row + lane * 4) : 0;
                        uint32_t kp1 = valid[j] ? *reinterpret_cast<const uint32_t*>(row + 128 + lane * 4) : 0;
                        float2 k0a = bc_fp8x2_to_f32x2((uint16_t)kp0);
                        float2 k0b = bc_fp8x2_to_f32x2((uint16_t)(kp0 >> 16));
                        float2 k1a = bc_fp8x2_to_f32x2((uint16_t)kp1);
                        float2 k1b = bc_fp8x2_to_f32x2((uint16_t)(kp1 >> 16));

#pragma unroll
                        for (int h = 0; h < HEADS; h++) {
                            d0[h][j] = fmaf(q0[h][0], k0a.x,
                                            fmaf(q0[h][1], k0a.y, fmaf(q0[h][2], k0b.x, q0[h][3] * k0b.y)));
                            d1[h][j] = fmaf(q1[h][0], k1a.x,
                                            fmaf(q1[h][1], k1a.y, fmaf(q1[h][2], k1b.x, q1[h][3] * k1b.y)));
                        }
                    }
                    int part = r + lane / LANES;
                    bool good = full || ((used >> part) & 1);
                    float2 sk =
                        good ? *reinterpret_cast<const float2*>(s_kv[phase][part] + 512) : make_float2(0, 0);
                    float2 sv =
                        good ? *reinterpret_cast<const float2*>(s_kv[phase][part] + 520) : make_float2(0, 0);
                    float score[HEADS], weight[HEADS], decay[HEADS];
                    bool same = good;
#pragma unroll
                    for (int h = 0; h < HEADS; h++) {
                        float a = bc_packed_sum(d0[h]);
                        float b = bc_packed_sum(d1[h]);
                        score[h] = (a * sk.x + b * sk.y) * sm_scale;
                        same = same && isfinite(e_max[h]) && score[h] <= e_max[h];
                    }
                    auto update = [&](bool rescale) {
#pragma unroll
                        for (int j = 0; j < V; j++) {
                            if (rescale && !valid[j]) continue;
                            const uint8_t* row = s_kv[phase][r + j];
                            uint32_t vp0 = *reinterpret_cast<const uint32_t*>(row + 256 + lane * 4);
                            uint32_t vp1 = *reinterpret_cast<const uint32_t*>(row + 384 + lane * 4);
                            float2 v0a = bc_fp8x2_to_f32x2((uint16_t)(vp0 & 0xFFFFu));
                            float2 v0b = bc_fp8x2_to_f32x2((uint16_t)(vp0 >> 16));
                            float2 v1a = bc_fp8x2_to_f32x2((uint16_t)(vp1 & 0xFFFFu));
                            float2 v1b = bc_fp8x2_to_f32x2((uint16_t)(vp1 >> 16));

#pragma unroll
                            for (int h = 0; h < HEADS; h++) {
                                float alpha = rescale ? __shfl_sync(0xffffffffu, decay[h], j * LANES) : 1.0f;
                                float p = __shfl_sync(0xffffffffu, weight[h], j * LANES);
                                float p0 = __shfl_sync(0xffffffffu, weight[h] * sv.x, j * LANES);
                                float p1 = __shfl_sync(0xffffffffu, weight[h] * sv.y, j * LANES);
                                e_sum[h] = e_sum[h] * alpha + p;
                                acc0[h][0] = fmaf(p0, v0a.x, acc0[h][0] * alpha);
                                acc0[h][1] = fmaf(p0, v0a.y, acc0[h][1] * alpha);
                                acc0[h][2] = fmaf(p0, v0b.x, acc0[h][2] * alpha);
                                acc0[h][3] = fmaf(p0, v0b.y, acc0[h][3] * alpha);
                                acc1[h][0] = fmaf(p1, v1a.x, acc1[h][0] * alpha);
                                acc1[h][1] = fmaf(p1, v1a.y, acc1[h][1] * alpha);
                                acc1[h][2] = fmaf(p1, v1b.x, acc1[h][2] * alpha);
                                acc1[h][3] = fmaf(p1, v1b.y, acc1[h][3] * alpha);
                            }
                        }
                    };
                    // Skip the prefix scan only when EVERY key in
                    // this group leaves all of the running maxima unchanged.
                    if (__all_sync(0xffffffffu, same)) {
#pragma unroll
                        for (int h = 0; h < HEADS; h++) weight[h] = expf(score[h] - e_max[h]);
                        update(false);
                    } else {
#pragma unroll
                        for (int h = 0; h < HEADS; h++) {
                            // Compute the prefix maxima together, then
                            // apply values in the original index order.
                            float prefix = good ? fmaxf(e_max[h], score[h]) : e_max[h];
#pragma unroll
                            for (int step = LANES; step < 32; step *= 2) {
                                float prev = __shfl_up_sync(0xffffffffu, prefix, step);
                                if (lane >= step) prefix = fmaxf(prefix, prev);
                            }
                            float prior = __shfl_up_sync(0xffffffffu, prefix, LANES);
                            if (lane < LANES) prior = e_max[h];
                            decay[h] = prior == -INFINITY ? 0.0f : expf(prior - prefix);
                            weight[h] = expf(score[h] - prefix);
                            e_max[h] = __shfl_sync(0xffffffffu, prefix, 32 - LANES);
                        }
                        update(true);
                    }
                };
                constexpr unsigned all = (1u << V) - 1;
                if (((used >> r) & all) == all)
                    attend(true);
                else
                    attend(false);
            }
        }
        phase ^= 1;
    }
#pragma unroll
    for (int h = 0; h < HEADS; h++) {
        int head = warp + WARPS * h;
        if (head < n_heads) {
            int row = Local ? tok + (group + head / 8) * M : tok;
            __nv_bfloat16* out_h = out_buf + ((int64_t)row * (Local ? 8 : n_heads) + (Local ? (head & 7) : head)) * BC_MQA_HEAD_DIM;
            float inv = e_sum[h] > 0 ? 1.0f / e_sum[h] : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                out_h[lane * 4 + j] = __float2bfloat16_rn(acc0[h][j] * inv);
                out_h[128 + lane * 4 + j] = __float2bfloat16_rn(acc1[h][j] * inv);
            }
        }
    }
}

// Four consecutive query planes contain eight heads each. Two CTAs
// per row each share the selected K/V tiles across 16 heads.
extern "C" int bc_mqa_planes(uint64_t query, uint64_t kv, uint64_t ids,
                             uint64_t valid, uint64_t out, int32_t m) {
    if (!query || !kv || !ids || !valid || !out || m <= 0 || m > 4096) return -1;
    bc_sparse_mqa_fp8_prefill_sharedkv_kernel<8, 4, 4, true><<<2 * m, 128, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)query, (const uint8_t*)kv, (const int32_t*)ids, (const int32_t*)valid,
        (__nv_bfloat16*)out, m, 16, 2048, 2048, 0.0625f);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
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

// A split long batch assigns the second child to the final rank by
// itself. Keep the same radix passes and tie ordering as a single step.
__global__ void bc_map_child(int* indices, int last) {
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        if (indices[i] == last) indices[i] = last + 1;
    }
}

static int32_t bc_indexer_batch(
    uint64_t d_q_bf16, uint64_t d_kw_bf16, uint64_t d_idx_k_cache_u8,
    uint64_t d_q_fp8_scratch, uint64_t d_weff_scratch, uint64_t d_scores_scratch,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    int32_t m, int32_t pos0, int32_t kw_row_stride, int32_t topk,
    uint64_t workspace, uint64_t available, bool siblings
) {
    cudaStream_t st = bc_get_stream();
    int32_t max_len = pos0 + m;
    if (max_len > topk) {
        dim3 qgrid(m, BC_IDX_N_HEADS);
        bc_indexer_q_prep_kernel<<<qgrid, 32, 0, st>>>(
            (const __nv_bfloat16*)d_q_bf16, (const __nv_bfloat16*)d_kw_bf16,
            (uint8_t*)d_q_fp8_scratch, (float*)d_weff_scratch, m, kw_row_stride);
        constexpr int width = BC_SCORE_TILE * 4;
        // Reuse a strip of keys across nearby queries while it is in L2.
        int blocks = (max_len + width - 1) / width;
        int strip = m >= 32 ? min(blocks, 8) : blocks;
        dim3 sgrid(strip, m, (blocks + strip - 1) / strip);
        bc_indexer_score_kernel<<<sgrid, 128, 0, st>>>(
            (const uint8_t*)d_q_fp8_scratch, (const float*)d_weff_scratch,
            (const uint8_t*)d_idx_k_cache_u8, (float*)d_scores_scratch, m, pos0, max_len);
    }
    if (m <= 8 && max_len >= 16384 && pos0 >= topk && (!siblings || m == 1) &&
        workspace && available >= sizeof(BcTopKRow) * (size_t)m) {
        if (siblings) {
            // Select over the logical path, excluding the other child.
            // max_len remains the physical row stride. Restore the
            // physical address in the emitted indices below.
            float* last = (float*)d_scores_scratch + max_len - 1;
            if (cudaMemcpyAsync(last - 1, last, sizeof(float), cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
            --pos0;
        }
        auto* work = (BcTopKRow*)workspace;
        auto* scores = (const float*)d_scores_scratch;
        int parts = 32;
        dim3 gd(parts, m);
        for (int shift = 24; shift >= 0; shift -= 8) {
            bc_histogram_parts<<<gd, 256, 0, st>>>(scores, work, pos0, max_len, shift);
            bc_pick_digit<<<m, 256, 0, st>>>(work, shift, parts, topk);
        }
        bc_count_parts<<<gd, 256, 0, st>>>(scores, work, pos0, max_len);
        bc_emit_parts<<<gd, 256, 0, st>>>(scores, work, (int*)d_topk_indices_i32, (int*)d_valid_counts_i32,
                                           pos0, max_len, topk);
        if (siblings) bc_map_child<<<1, 256, 0, st>>>((int*)d_topk_indices_i32, pos0);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    if (m >= 128 && pos0 >= topk && topk == 2048 && max_len >= 16384) {
        bc_compact_topk_kernel<<<m, 256, 0, st>>>(
            (const float*)d_scores_scratch, (int*)d_topk_indices_i32, (int*)d_valid_counts_i32,
            pos0, max_len, topk);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    auto run = [&](auto branch) {
        bc_indexer_select_topk_kernel<decltype(branch)::value><<<m, 256, 0, st>>>(
            (float*)d_scores_scratch, (int32_t*)d_topk_indices_i32,
            (int32_t*)d_valid_counts_i32, m, pos0, max_len, topk);
    };
    if (siblings) run(std::true_type{});
    else run(std::false_type{});
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_indexer_workspace(
    uint64_t d_q_bf16, uint64_t d_kw_bf16, uint64_t d_idx_k_cache_u8,
    uint64_t d_q_fp8_scratch, uint64_t d_weff_scratch, uint64_t d_scores_scratch,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    int32_t m, int32_t pos0, int32_t kw_row_stride, int32_t topk,
    uint64_t workspace, uint64_t available
) {
    return bc_indexer_batch(d_q_bf16, d_kw_bf16, d_idx_k_cache_u8, d_q_fp8_scratch, d_weff_scratch,
                            d_scores_scratch, d_topk_indices_i32, d_valid_counts_i32,
                            m, pos0, kw_row_stride, topk, workspace, available, false);
}

int32_t bc_sibling_indices(uint64_t q, uint64_t weights, uint64_t keys, uint64_t q8,
                           uint64_t weff, uint64_t scores, uint64_t indices, uint64_t counts,
                           int rows, int pos, int stride, int limit, uint64_t workspace, uint64_t available) {
    if (!indices || !counts || pos < 0 || stride != 136 || limit != 2048) return -1;
    if (rows == 1) {
        if (pos < 16383) return -1;
    } else if ((rows != 3 && rows != 4) || (pos < 1024 && pos + rows > 1024)) return -1;
    if (pos + rows > limit && (!scores || !q || !weights || !keys || !q8 || !weff)) return -1;
    return bc_indexer_batch(q, weights, keys, q8, weff, scores, indices, counts,
                            rows, pos, stride, limit, workspace, available, true);
}

// Engine path. The score rectangle is temporary storage here. Call
// bc_indexer_workspace or bc_indexer_topk for all FP32 scores.
int32_t bc_indexer_routes(
    uint64_t d_q_bf16, uint64_t d_kw_bf16, uint64_t d_idx_k_cache_u8,
    uint64_t d_q_fp8_scratch, uint64_t d_weff_scratch, uint64_t d_scores_scratch,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    int32_t m, int32_t pos0, int32_t kw_row_stride, int32_t topk,
    uint64_t workspace, uint64_t available
) {
    int n = pos0 + m;
    // The extra pass breaks even near 6K keys on GB10. Leave shorter
    // rows on the direct route, including the initial prefill segment.
    if (m >= 128 && n >= 6656 && pos0 >= topk && topk == bc_bounds::topk &&
        workspace && !(workspace % alignof(uint4))) {
        bc_bounds::Scratch layout(m, n);
        if (available >= layout.bytes) {
            cudaStream_t st = bc_get_stream();
            dim3 qgrid(m, BC_IDX_N_HEADS);
            bc_indexer_q_prep_kernel<<<qgrid, 32, 0, st>>>(
                (const __nv_bfloat16*)d_q_bf16, (const __nv_bfloat16*)d_kw_bf16,
                (uint8_t*)d_q_fp8_scratch, (float*)d_weff_scratch, m, kw_row_stride);
            bc_bounds::run(layout, (uint4*)workspace, (const uint8_t*)d_q_fp8_scratch,
                           (const float*)d_weff_scratch, (const uint8_t*)d_idx_k_cache_u8,
                           (float*)d_scores_scratch, (int*)d_topk_indices_i32,
                           (int*)d_valid_counts_i32, m, pos0, n, st);
            return cudaGetLastError() == cudaSuccess ? 0 : -1;
        }
    }
    return bc_indexer_workspace(d_q_bf16, d_kw_bf16, d_idx_k_cache_u8, d_q_fp8_scratch,
                                d_weff_scratch, d_scores_scratch, d_topk_indices_i32,
                                d_valid_counts_i32, m, pos0, kw_row_stride, topk, workspace, available);
}

int32_t bc_indexer_topk(
    uint64_t d_q_bf16, uint64_t d_kw_bf16, uint64_t d_idx_k_cache_u8,
    uint64_t d_q_fp8_scratch, uint64_t d_weff_scratch, uint64_t d_scores_scratch,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    int32_t m, int32_t pos0, int32_t kw_row_stride, int32_t topk
) {
    return bc_indexer_workspace(d_q_bf16, d_kw_bf16, d_idx_k_cache_u8, d_q_fp8_scratch, d_weff_scratch,
                                d_scores_scratch, d_topk_indices_i32, d_valid_counts_i32,
                                m, pos0, kw_row_stride, topk, 0, 0);
}

int32_t bc_sparse_mqa_fp8_target(
    uint64_t d_q_bf16, uint64_t d_kv_cache_u8,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    uint64_t d_mid_out_f32, uint64_t d_mid_lse_f32,
    uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t q_row_stride, int32_t topk, int32_t max_valid_hint, int32_t verify
) {
    cudaStream_t st = bc_get_stream();
    constexpr float SM_SCALE = 0.0625f; // 256^-0.5
    int32_t n_splits = 1;
    if ((m <= 4 || verify) && max_valid_hint > 1024 && d_mid_out_f32 != 0 && d_mid_lse_f32 != 0) {
        n_splits = 8;
    }
    if (((!verify && m > 4) || bc_wide_suffix) && n_heads <= 8) {
        // Fewer warps per query give more K/V reuse once enough
        // queries are in flight to keep all of the SMs busy.
        auto prefill = [&](auto tile, auto heads, auto group) {
            constexpr int K = decltype(tile)::value, H = decltype(heads)::value, V = decltype(group)::value;
            bc_sparse_mqa_fp8_prefill_sharedkv_kernel<K, H, V><<<m, 256 / H, 0, st>>>(
                (const __nv_bfloat16*)d_q_bf16, (const uint8_t*)d_kv_cache_u8,
                (const int32_t*)d_topk_indices_i32, (const int32_t*)d_valid_counts_i32,
                (__nv_bfloat16*)d_out_bf16, m, n_heads, q_row_stride, topk, SM_SCALE);
        };
        constexpr std::integral_constant<int, 1> k1{};
        constexpr std::integral_constant<int, 2> k2{};
        constexpr std::integral_constant<int, 4> k4{};
        constexpr std::integral_constant<int, 8> k8{};
        constexpr std::integral_constant<int, 16> k16{};
        if (m <= 32) prefill(k16, k1, k8);
        else if (m <= 1024) prefill(k16, k2, k8);
        else prefill(k8, k4, k4);
    } else if (n_splits == 1) {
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

int32_t bc_sparse_mqa_fp8_fwd(
    uint64_t d_q_bf16, uint64_t d_kv_cache_u8,
    uint64_t d_topk_indices_i32, uint64_t d_valid_counts_i32,
    uint64_t d_mid_out_f32, uint64_t d_mid_lse_f32,
    uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t q_row_stride, int32_t topk, int32_t max_valid_hint
) {
    return bc_sparse_mqa_fp8_target(d_q_bf16, d_kv_cache_u8, d_topk_indices_i32, d_valid_counts_i32,
                                    d_mid_out_f32, d_mid_lse_f32, d_out_bf16,
                                    m, n_heads, q_row_stride, topk, max_valid_hint, 0);
}

} // extern "C"
