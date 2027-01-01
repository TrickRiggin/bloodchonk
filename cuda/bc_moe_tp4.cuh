#pragma once

// Four-way expert down projection. In a group of 32 adjacent output
// channels, keep four consecutive FP4 inputs in one 16-bit word. A warp
// can then skip a word for an all-zero activation group or read the same
// four inputs across the whole group as one coalesced request.
//
// The on-disk tensors stay in model order. Each block owns exactly one
// 32-row region. Stage every weight and scale before overwriting either
// array so the change of order needs no additional device allocation.
__global__ void bc_pack_down_kernel(uint16_t* weights, uint8_t* scales) {
    constexpr int groups = 1792 / 4, blocks = 1792 / 32;
    __shared__ uint16_t w[32][groups + 2];
    __shared__ uint8_t sf[32][blocks + 1];
    weights += blockIdx.x * 32 * groups;
    scales += blockIdx.x * 32 * blocks;
    for (int i = threadIdx.x; i < 32 * groups; i += blockDim.x) {
        w[i / groups][i % groups] = weights[i];
    }
    for (int i = threadIdx.x; i < 32 * blocks; i += blockDim.x) {
        sf[i / blocks][i % blocks] = scales[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * groups; i += blockDim.x) {
        weights[i] = w[i % 32][i / 32];
    }
    for (int i = threadIdx.x; i < 32 * blocks; i += blockDim.x) {
        scales[i] = sf[i % 32][i / 32];
    }
}

// For short prompt batches, most experts receive only a few rows.
// Each warp marks the 32 four-input groups used by any row in the
// expert's tile. Full groups take the ordinary, unmasked load path.
// The unused end of the routing index holds one bit per group.
constexpr int BC_MASK_WORDS = 1792 / 128;
constexpr int BC_MASK_TILES = BC_MOE_MAX_EXPERTS + 1024 * 10 / 32;
constexpr int BC_MASK_BASE = BC_MOE_MAX_PAIRS - BC_MASK_WORDS * BC_MASK_TILES;
static_assert(BC_MASK_BASE >= 1024 * 10);

__global__ void bc_moe_activation_mask(
    const __nv_bfloat16* acts, const int* offsets, int* pairs, const int* groups
) {
    int tile = blockIdx.x;
    if (tile >= *groups) return;
    int start = offsets[tile], count = offsets[tile + 1] - start;
    int tid = threadIdx.x;
    unsigned active = 0;
    constexpr int max_rows = 8;
    if (count <= max_rows) {
        #pragma unroll
        for (int r = 0; r < max_rows; ++r) {
            if (r < count) {
                auto a = acts + pairs[start + r] * 1792;
                uint2 bits = reinterpret_cast<const uint2*>(a)[tid];
                active |= bits.x | bits.y;
            }
        }
    } else {
        // Larger groups share their weights across more rows already.
        active = ~0u;
    }
    uint32_t mask = __ballot_sync(0xffffffff, active != 0);
    if (tid % 32 == 0) {
        reinterpret_cast<uint32_t*>(pairs + BC_MASK_BASE)[tile * BC_MASK_WORDS + tid / 32] = mask;
    }
}

// Read one 32-value block in the original nibble order for tensor cores.
// Adjacent lanes fetch neighboring output channels at a fixed input.
__device__ __forceinline__ uint4 bc_down_block(const uint8_t* weights, int block, int lane,
                                               uint32_t mask = ~0u) {
    const auto* w = reinterpret_cast<const uint16_t*>(weights) + block * 8 * 32 + lane;
    uint32_t word[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo = (mask & (1u << (2*i))) ? w[(2*i)*32] : 0;
        uint32_t hi = (mask & (2u << (2*i))) ? w[(2*i+1)*32] : 0;
        word[i] = lo | (hi << 16);
    }
    return make_uint4(word[0], word[1], word[2], word[3]);
}

// For decode, make a whole warp work on adjacent output channels. All
// lanes check the same four BF16 inputs, so a zero group avoids a whole
// weight load. Keep the scale multiply and the original FP32 reduction
// tree, including the first addition at a distance of 16 lanes.
template<int Rows, bool Direct>
__global__ void __launch_bounds__(512) bc_moe_down_sparse_kernel(
    const __nv_bfloat16* __restrict__ acts, const int* __restrict__ experts,
    const int* __restrict__ offsets, const int* __restrict__ indices,
    const int* __restrict__ groups, const uint16_t* __restrict__ weights,
    const uint8_t* __restrict__ scales, float* __restrict__ slots
) {
    constexpr int K = 1792, N = 1536;
    static_assert(Rows == 1 || (Rows == 2 && !Direct));
    int u = blockIdx.y;
    if (!Direct && u >= *groups) return;
    int first = Direct ? u : offsets[u];
    int end = Direct ? u + 1 : offsets[u+1];
    int tid = threadIdx.x;
    int channel = tid % 32;
    int warp = tid / 32;
    int tile = experts[u] * (N / 32) + blockIdx.x;
    __shared__ float partial[Rows][32][16];
    // The count is uniform across a block. Pairs can share the load
    // and unpack, while singletons only need the one-row dot product.
    auto project = [&](auto width, int start) {
        constexpr int count = decltype(width)::value;
        int pair[count];
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            pair[b] = Direct ? start : indices[start + b];
        }
        float acc[count][2] = {};
        #pragma unroll 1
        for (int base = 0; base < K; base += 256) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int k = base + (half * 16 + warp) * 8;
                uint4 x[count];
                uint32_t lo = 0, hi = 0;
                #pragma unroll
                for (int b = 0; b < count; ++b) {
                    x[b] = *reinterpret_cast<const uint4*>(acts + pair[b] * K + k);
                    lo |= x[b].x | x[b].y;
                    hi |= x[b].z | x[b].w;
                }
                const auto* w = weights + (tile * (K / 4) + k / 4) * 32 + channel;
                uint32_t raw = lo ? __ldcs(w) : 0;
                if (hi) raw |= uint32_t(__ldcs(w + 32)) << 16;
                float scale = bc_ue8m0_to_f32(__ldcs(scales + (tile * (K / 32) + k / 32) * 32 + channel));
                float values[8];
                bc_decode_octet(raw, values);
                #pragma unroll
                for (int b = 0; b < count; ++b) {
                    float dot = 0;
                    const auto* a = reinterpret_cast<const __nv_bfloat162*>(&x[b]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 v = __bfloat1622float2(a[i]);
                        dot = fmaf(values[2*i], v.x, dot);
                        dot = fmaf(values[2*i+1], v.y, dot);
                    }
                    acc[b][half] = fmaf(dot, scale, acc[b][half]);
                }
            }
        }

        // Transpose the remaining partials. XOR permutes the shared
        // memory banks and is undone before the warp reduction.
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            partial[b][channel][warp ^ (channel & 15)] = acc[b][0] + acc[b][1];
        }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            int row = tid >> 4, lane = tid & 15;
            float value = partial[b][row][lane ^ (row & 15)];
            #pragma unroll
            for (int delta = 8; delta; delta >>= 1) {
                value += __shfl_xor_sync(0xffffffff, value, delta, 16);
            }
            if (!lane) {
                slots[pair[b] * N + blockIdx.x * 32 + row] = value;
            }
        }
    };
    int start = first;
    for (; start + Rows <= end; start += Rows) {
        project(std::integral_constant<int, Rows>{}, start);
        if (start + Rows < end) __syncthreads();
    }
    if constexpr (Rows == 2) {
        if (start < end) project(std::integral_constant<int, 1>{}, start);
    }
}
