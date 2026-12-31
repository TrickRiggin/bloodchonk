#pragma once

// Conservative index screening for long prefill. Only the selected key IDs
// cross into attention. See docs/indexer.md for the error envelope and the
// full-score API. Every survivor goes through bc_score_tile in FP32.
namespace bc_bounds {
constexpr int topk = 2048;
constexpr int tokens = 16, keys = 16, threads = 128;
static_assert(BC_IDX_HEAD_DIM == 128 && BC_IDX_N_HEADS == 8);

// For E4M3 x, rint(x * 64) = 256 * hi + lo, both signed bytes.
// hi fits [-112,112]. Keep lo in [-128,127] even at half steps.
// A nonfinite operand marks an unbounded interval in measure().
__device__ __forceinline__ uint2 split(const uint8_t* p) {
    unsigned h = 0, l = 0;
    unsigned raw = *reinterpret_cast<const uint32_t*>(p);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b = raw >> (8 * j);
        int q = (b & 127) == 127 ? 0 : __float2int_rn(bc_fp8_e4m3_to_f32(b) * 64.f);
        h |= (((unsigned)((q + 128) >> 8)) & 255u) << (8 * j);
        l |= ((unsigned)q & 255u) << (8 * j);
    }
    return make_uint2(h, l);
}

// Lay out the two digit planes for row-major A (16 queries from one
// head) and column-major B (8 keys). Each of four warps packs 32 columns.
__global__ void pack_queries(const uint8_t* q, uint4* out, int m) {
    int tid = threadIdx.x, lane = tid & 31;
    int j = (tid >> 5) * 32 + (lane & 3) * 4;
    int row = blockIdx.x * tokens + lane / 4;
    const uint8_t* p = q + (min(m - 1, row) * 8 + blockIdx.y) * 128 + j;
    const uint8_t* r = q + (min(m - 1, row + 8) * 8 + blockIdx.y) * 128 + j;
    uint2 a = split(p), b = split(r), c = split(p + 16), d = split(r + 16);
    int pos = (blockIdx.x * 8 + blockIdx.y) * 256 + tid;
    out[pos] = make_uint4(a.x, b.x, c.x, d.x);
    out[pos + 128] = make_uint4(a.y, b.y, c.y, d.y);
}

__global__ void pack_keys(const uint8_t* k, uint4* out, int n) {
    int tid = threadIdx.x, lane = tid & 31;
    int j = (tid >> 5) * 32 + (lane & 3) * 4;
    int i = blockIdx.x * 8 + lane / 4;
    const uint8_t* p = k + min(n - 1, i) * BC_IDX_ROW_BYTES + j;
    uint2 a = split(p), b = split(p + 16);
    out[blockIdx.x * 128 + tid] = make_uint4(a.x, b.x, a.y, b.y);
}

// E4M3 is integral in units of 1/512. Measure the L1 reconstruction
// error in those units and multiply by the largest operand magnitude.
__global__ void measure(const uint8_t* data, const float* weights, float4* dst, int n, int stride) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    int lane = threadIdx.x & 31;
    unsigned raw = *reinterpret_cast<const unsigned*>(data + row * stride + lane * 4);
    int residual = 0, low = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b = raw >> (8 * j);
        if ((b & 127) == 127) {
            residual += 513;  // 128 finite values contribute at most 512.
        } else {
            float x = bc_fp8_e4m3_to_f32(b);
            int r = __float2int_rn(x * 64.f);
            residual += abs(__float2int_rn(x * 512.f) - 8 * r);
            low += abs(r - ((r + 128) >> 8) * 256);
        }
    }
    int sum = __reduce_add_sync(0xffffffffu, residual);
    int l1 = __reduce_add_sync(0xffffffffu, low);
    if (!lane) {
        float w = weights ? weights[row] :
            *reinterpret_cast<const float*>(data + row * stride + 128);
        bool good = sum <= 512 && isfinite(w) && (weights || w > 0.f);
        // The omitted low-low product is bounded by 2 times the
        // smaller of the two L1 norms since each low digit is <= 2.
        dst[row] = make_float4(good ? w : 0.f, sum * (448.f / 512.f),
                               l1 * (2.f / 64.f), good ? 0.f : 1.f);
    }
}

__device__ __forceinline__ void dot(int4& d, uint4 a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int element(int4 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Two adjacent key tiles share the same query fragment. Integer products
// and their sums are exact. The two endpoints propagate through ReLU and
// through the original ordered head reduction, swapping for negative weights.
__global__ void intervals(const uint4* __restrict__ query, const uint4* __restrict__ key,
                          const float4* __restrict__ qm, const float4* __restrict__ km,
                          float* __restrict__ scores, int m, int stride, int pos) {
    const int lane = threadIdx.x & 31;
    const int tile = blockIdx.x + blockIdx.z * gridDim.x;
    const int first = (tile * (threads / 32) + threadIdx.x / 32) * keys;
    const int tok = blockIdx.y * tokens;
    if (first >= stride || first >= pos + tok + tokens) return;
    const int row = tok + lane / 4;
    uint4 b[2][4];
    float4 scale[2][2];
    float lower[2][4] = {}, upper[2][4] = {};
    bool bad[2] = {};
    #pragma unroll
    for (int z = 0; z < 2; ++z) {
        int kb = min((stride - 1) >> 3, first / 8 + z);
        #pragma unroll
        for (int t = 0; t < 4; ++t) b[z][t] = key[kb * 128 + t * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 2; ++j) scale[z][j] = km[min(stride - 1, kb * 8 + (lane & 3) * 2 + j)];
    }
    #pragma unroll 1
    for (int h = 0; h < 8; ++h) {
        int4 hi[2] = {}, cross[2] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4* src = query + blockIdx.y * 2048 + h * 256 + k * 32 + lane;
            uint4 a = *src, al = src[128];
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                uint4 v = b[z][k];
                dot(hi[z], a, v.x, v.y);
                dot(cross[z], a, v.z, v.w);
                dot(cross[z], al, v.x, v.y);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 weight = qm[min(row + 8 * j, m - 1) * 8 + h];
            bad[j] |= weight.w != 0;
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                #pragma unroll
                for (int d = 0; d < 2; ++d) {
                    int r = j * 2 + d;
                    float err = 16.f + weight.y + scale[z][d].y + fminf(weight.z, scale[z][d].z);
                    float e = copysignf(err, weight.x);
                    float value = fmaf((float)element(cross[z], r), 1.f / 16,
                                       (float)element(hi[z], r) * 16);
                    lower[z][r] = fmaf(weight.x, fmaxf(value - e, 0.f), lower[z][r]);
                    upper[z][r] = fmaf(weight.x, fmaxf(value + e, 0.f), upper[z][r]);
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int i = row + j * 8;
        if (i >= m) continue;
        auto* bands = reinterpret_cast<uint16_t*>(scores + (int64_t)i * stride);
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                int col = first + z * 8 + (lane & 3) * 2 + d;
                if (col > pos + i) continue;
                int r = j * 2 + d;
                float l = lower[z][r] * scale[z][d].x, u = upper[z][r] * scale[z][d].x;
                unsigned low = bc_score_bin(l == 0 ? -0.f : l);
                unsigned high = bc_score_bin(u == 0 ? 0.f : u);
                bool ok = !bad[j] && scale[z][d].w == 0 && isfinite(l) && isfinite(u) && l <= u;
                bands[col] = ok ? (low | (high << 8)) : 0xff00;
            }
        }
    }
}

// The kth largest lower bin is a lower bound on the true kth bin.
// Include every upper bin that reaches it, including the whole tie.
// Store IDs in key order in the back half of each FP32 scratch row.
// A negative count requests a complete rescore, with implicit IDs.
__global__ void collect(float* storage, int* counts, int pos, int stride) {
    constexpr int warps = 8;
    __shared__ unsigned hist[warps][256], totals[256], sizes[warps], cut, left;
    int row = blockIdx.x, len = pos + row + 1;
    float* scratch = storage + (int64_t)row * stride;
    auto* band = reinterpret_cast<const uint16_t*>(scratch);
    auto* ids = reinterpret_cast<int*>(scratch) + (stride + 1) / 2;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int span = ((len + 255) >> 8) * 32, first = warp * span, last = min(len, first + span);
    unsigned* local = hist[warp];
    #pragma unroll
    for (int j = lane; j < 256; j += 32) local[j] = 0;
    __syncwarp();
    #pragma unroll 4
    for (int j = first + lane; j < last; j += 32) atomicAdd(local + (band[j] & 255), 1u);
    __syncthreads();
    unsigned sum = 0;
    #pragma unroll
    for (int z = 0; z < warps; ++z) sum += hist[z][tid];
    totals[tid] = sum;
    __syncthreads();
    if (!warp) bc_narrow_digit(totals, 0, 0, topk, &cut, &left);
    __syncthreads();
    unsigned threshold = cut;
    unsigned count = 0;
    #pragma unroll 4
    for (int j = first + lane; j < last; j += 32) count += (band[j] >> 8) >= threshold;
    unsigned n = __reduce_add_sync(0xffffffffu, count);
    if (!lane) sizes[warp] = n;
    __syncthreads();
    unsigned offset = 0, size = 0;
    #pragma unroll
    for (int z = 0; z < warps; ++z) {
        if (z < warp) offset += sizes[z];
        size += sizes[z];
    }
    bool compact = size <= stride / 2 && size >= topk;
    if (!tid) counts[row] = compact ? (int)size : -len;
    if (!compact) return;
    unsigned before = (1u << lane) - 1u;
    #pragma unroll 4
    for (int j = first; j < last; j += 32) {
        int col = j + lane;
        bool chosen = col < last && (band[col] >> 8) >= threshold;
        unsigned mask = __ballot_sync(0xffffffffu, chosen);
        if (chosen) ids[offset + __popc(mask & before)] = col;
        offset += __popc(mask);
    }
}

// The same FP32 computation as a full score tile, optionally reading
// keys through the compact list. Overwrite the (now dead) intervals.
__global__ void refine(const uint8_t* q, const float* w, const uint8_t* k,
                       float* scores, const int* counts, int stride) {
    int row = blockIdx.y, c = counts[row], limit = abs(c);
    float* dst = scores + (int64_t)row * stride;
    const int* ids = c > 0 ? reinterpret_cast<const int*>(dst) + (stride + 1) / 2 : nullptr;
    for (int start = (blockIdx.x * 4 + threadIdx.x / 32) * BC_SCORE_TILE; start < limit;
         start += gridDim.x * 4 * BC_SCORE_TILE) {
        bc_score_tile(q, w, k, dst, row, start, limit, limit, ids);
    }
}

__global__ void finish(const float* scores, int* output, int* counts, int stride) {
    int row = blockIdx.x, c = counts[row];
    const float* src = scores + (int64_t)row * stride;
    const int* ids = c > 0 ? reinterpret_cast<const int*>(src) + (stride + 1) / 2 : nullptr;
    __syncthreads();
    bc_select_ordered_row(src, output + (int64_t)row * topk, abs(c), topk, ids);
    if (!threadIdx.x) counts[row] = topk;
}

struct Scratch {
    size_t groups, tiles, bytes;

    Scratch(int m, int n)
        : groups((m + 15) / 16), tiles((n + 7) / 8),
          bytes((groups * 2048 + tiles * 128) * sizeof(uint4) +
                (m * 8 + n) * sizeof(float4)) {}
};

inline void screen(const Scratch& layout, uint4* arena, const uint8_t* q, const float* w,
                   const uint8_t* k, float* scores, int m, int pos, int n, cudaStream_t st) {
    uint4* qpack = arena;
    uint4* kpack = qpack + layout.groups * 2048;
    auto* qm = reinterpret_cast<float4*>(kpack + layout.tiles * 128);
    auto* km = qm + m * 8;
    pack_queries<<<dim3(layout.groups, 8), 128, 0, st>>>(q, qpack, m);
    pack_keys<<<layout.tiles, 128, 0, st>>>(k, kpack, n);
    measure<<<m, 256, 0, st>>>(q, w, qm, m * 8, 128);
    measure<<<layout.tiles, 256, 0, st>>>(k, nullptr, km, n, BC_IDX_ROW_BYTES);
    // A strip covers 32 blocks x 4 warps x 16 keys. Visit nearby
    // queries before proceeding to the next strip of keys.
    constexpr int strip = 32, width = strip * (threads / 32) * keys;
    dim3 grid(strip, layout.groups, (n + width - 1) / width);
    intervals<<<grid, threads, 0, st>>>(qpack, kpack, qm, km, scores, m, n, pos);
}

inline void run(const Scratch& layout, uint4* arena, const uint8_t* q, const float* w,
                const uint8_t* k, float* scores, int* output, int* counts, int m,
                int pos, int n, cudaStream_t st) {
    screen(layout, arena, q, w, k, scores, m, pos, n, st);
    collect<<<m, 256, 0, st>>>(scores, counts, pos, n);
    refine<<<dim3(48, m), 128, 0, st>>>(q, w, k, scores, counts, n);
    finish<<<m, 256, 0, st>>>(scores, output, counts, n);
}
}  // namespace bc_bounds
