#pragma once

// Cheap *proposals only*. Every target and every accepted token still goes
// through the original full-vocabulary head. This index scores all rows by
// signed integer correlation, then the original FP8 dot rescans candidates.
// The proxy can change how many guesses are tried or accepted, never the
// verifier's logits. Layout is specialized for one TP4 MTP row.
namespace bc_draft {
constexpr int V = 65536, K = 5632, WORDS = K / 32;
constexpr int GROUPS = 256, KEEP = 4;
constexpr unsigned ALL = 0xffffffffu;
struct Index {
    unsigned signs[V][WORDS];
    float weight[V];
};
struct Work {
    int q[8][WORDS];
    int sum;
    int ids[GROUPS * KEEP];
};
static_assert(sizeof(Work) <= 7680 * 2); // idle GDP QKVG buffer, one TP4 row
static_assert(V == GROUPS * 256);

// Each finite E4M3 value is an integer multiple of 2^-9. Reduce its
// magnitude in that unit so the row's L1 factor is independent of order.
static_assert((int64_t)448 * 512 * K < INT32_MAX);
__global__ void build(const uint8_t* w, const float* scale, Index* index) {
    int row = blockIdx.x;
    int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    __shared__ int sums[8];
    int total = 0;
    bool invalid = false;
    #pragma unroll
    for (int i = tid; i < K; i += 256) {
        float a = bc_fp8_e4m3_to_f32(w[row * K + i]);
        unsigned bits = __ballot_sync(ALL, a >= 0);
        if (!lane) index->signs[row][i / 32] = bits;
        invalid |= !isfinite(a);
        if (isfinite(a)) total += __float2int_rn(fabsf(a) * 512.0f);
    }
    total = __reduce_add_sync(ALL, total);
    if (!lane) sums[warp] = total;
    int unsafe_row = __syncthreads_or(invalid);
    if (!warp) {
        int s = __reduce_add_sync(ALL, lane < 8 ? sums[lane] : 0);
        if (!lane) index->weight[row] = unsafe_row ? INFINITY : __int2float_rn(s) * scale[row];
    }
}

// Pack four signed bytes per DP4A operand. Byte j corresponds to bit j*8+b
// of the sign word. One common scale suffices to compare all local rows.
__global__ void quantize(const __nv_bfloat16* x, Work* work) {
    int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    __shared__ float peaks[8];
    __shared__ int sums[8];
    float peak = 0.0f;
    for (int i = tid; i < K; i += 256) peak = fmaxf(peak, fabsf(__bfloat162float(x[i])));
    peak = bc_warp_max(peak);
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    peak = bc_warp_max(lane < 8 ? peaks[lane] : 0.0f);
    float factor = peak > 0 ? 127.0f / peak : 0.0f;
    int total = 0;
    for (int i = tid; i < K / 4; i += 256) {
        int word = i / 8, b = i % 8;
        unsigned packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = __bfloat162float(x[word * 32 + j * 8 + b]);
            // Non-finite terms cast no vote in the index. Rescoring always
            // uses the original BF16 input, including all exceptional values.
            float value = isfinite(factor) ? v * factor : (v / peak) * 127.0f;
            int q = isfinite(value) ? __float2int_rn(value) : 0;
            total += q;
            packed |= ((unsigned)q & 255u) << (8 * j);
        }
        work->q[b][word] = (int)packed;
    }
    total = __reduce_add_sync(ALL, total);
    if (!lane) sums[warp] = total;
    __syncthreads();
    if (!warp) {
        int s = __reduce_add_sync(ALL, lane < 8 ? sums[lane] : 0);
        if (!lane) work->sum = s;
    }
}

__global__ void correlate(const Index* __restrict__ index, const Work* __restrict__ work,
                          float* scores) {
    int row = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    int dot = 0;
    #pragma unroll
    for (int i = lane; i < WORDS; i += 32) {
        unsigned bits = __ldcs(&index->signs[row][i]);
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int mask = (int)((bits >> b) & 0x01010101u);
            dot = __dp4a(mask, work->q[b][i], dot);
        }
    }
    int s = __reduce_add_sync(ALL, dot);
    if (!lane) {
        float key = (2 * s - work->sum) * index->weight[row];
        // Prioritize an indeterminate proxy for exact rescoring. The
        // shortlist needs a total order even for malformed input weights.
        scores[(row % GROUPS) * 256 + row / GROUPS] = isfinite(key) ? key : INFINITY;
    }
}

// Each warp covers interleaved vocabulary rows. Pick the first four by
// descending proxy score and ascending ID. Clear all scratch logits before
// the next kernel scatters the rescored values in original vocabulary order.
__global__ void shortlist(float* scores, Work* work) {
    int lane = threadIdx.x & 31;
    int g = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    float a[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int off = g * 256 + j * 32 + lane;
        a[j] = scores[off];
        scores[off] = -INFINITY;
    }
    #pragma unroll
    for (int n = 0; n < KEEP; ++n) {
        float high = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 8; ++j) high = fmaxf(high, a[j]);
        high = bc_warp_max(high);
        int pick = 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (a[j] == high) pick = min(pick, j * 32 + lane);
        pick = __reduce_min_sync(ALL, pick);
        if (!lane) work->ids[g * KEEP + n] = g + pick * GROUPS;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (pick == j * 32 + lane) a[j] = -INFINITY;
    }
}

// Match bc_gemv_small_kernel<1,true,true,false> lane assignment, float
// reduction order, FP8 E4M3 conversion and per-row scaling exactly.
__global__ void rescore(const __nv_bfloat16* x, const uint8_t* w, const float* scale,
                        const Work* work, float* logits) {
    int row = work->ids[(blockDim.x * blockIdx.x + threadIdx.x) / 32];
    int lane = threadIdx.x & 31;
    float acc = 0.0f;
    #pragma unroll 1
    for (int k = lane * 16; k < K; k += 512) {
        uint4 v = __ldcs(reinterpret_cast<const uint4*>(w + row * K + k));
        uint4 h[2] = {*reinterpret_cast<const uint4*>(x + k), *reinterpret_cast<const uint4*>(x + k + 8)};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 a = bc_fp8x2_to_f32x2(reinterpret_cast<const uint16_t*>(&v)[i]);
            float2 b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(h)[i]);
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
        }
    }
    float y = bc_warp_sum(acc) * scale[row];
    if (!lane) logits[row] = y;
}
} // namespace bc_draft

extern "C" uint64_t bc_proposal_bytes(int32_t rows, int32_t cols) {
    return rows == bc_draft::V && cols == bc_draft::K ? sizeof(bc_draft::Index) : 0;
}

extern "C" int32_t bc_build_proposals(uint64_t w, uint64_t scales, uint64_t index) {
    using namespace bc_draft;
    if (!w || !scales || !index) return -1;
    build<<<V, 256, 0, bc_get_stream()>>>((const uint8_t*)w, (const float*)scales, (Index*)index);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int32_t bc_propose(uint64_t x, uint64_t w, uint64_t scales, uint64_t index,
                               uint64_t scratch, uint64_t logits) {
    using namespace bc_draft;
    if (!x || !w || !scales || !index || !scratch || !logits) return -1;
    auto st = bc_get_stream();
    auto* work = (Work*)scratch;
    quantize<<<1, 256, 0, st>>>((const __nv_bfloat16*)x, work);
    if (cudaGetLastError() != cudaSuccess) return -1;
    correlate<<<V / 4, 128, 0, st>>>((const Index*)index, work, (float*)logits);
    if (cudaGetLastError() != cudaSuccess) return -1;
    shortlist<<<GROUPS / 4, 128, 0, st>>>((float*)logits, work);
    if (cudaGetLastError() != cudaSuccess) return -1;
    rescore<<<GROUPS * KEEP / 4, 128, 0, st>>>((const __nv_bfloat16*)x, (const uint8_t*)w,
                                              (const float*)scales, work, (float*)logits);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
