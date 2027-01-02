#pragma once

// First transpose 32-row panels, including their shared exponents.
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

// Each warp will own four channels per lane. We keep the scale panels
// above and zip their FP4 values in place. At a fixed input and lane
// the four nibbles now belong to outputs j, j+32, j+64 and j+96.
// A lane owns the same addresses before and after this permutation.
__global__ void bc_interleave_down_kernel(uint16_t* weights) {
    constexpr int K = 1792, lanes = 8;
    __shared__ uint16_t panel[K][lanes];
    const int first = (blockIdx.x % (32 / lanes)) * lanes;
    weights += (blockIdx.x / (32 / lanes)) * K * 32 + first;
    const int lane = threadIdx.x % lanes;
    for (int i = threadIdx.x / lanes; i < K; i += blockDim.x / lanes) {
        panel[i][lane] = weights[32 * i + lane];
    }
    __syncthreads();
    for (int i = threadIdx.x / lanes; i < K / 4; i += blockDim.x / lanes) {
        uint32_t w[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) w[r] = panel[r * (K / 4) + i][lane];
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            uint32_t packed = 0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) packed |= ((w[r] >> (4 * col)) & 15u) << (4 * r);
            weights[(4 * i + col) * 32 + lane] = packed;
        }
    }
}

// For short prompt batches, most experts receive only a few rows.
// One bit per BF16 input, shared across all rows in this expert tile.
// Store the masks at the unused end of the routing array. One dot
// product group (and its scale) spans exactly one 32-bit mask word.
constexpr int BC_MASK_WORDS = 1792 / 32;
constexpr int BC_MASK_TILES = BC_MOE_MAX_EXPERTS + 1024 * 10 / 32;
constexpr int BC_MASK_BASE = BC_MOE_MAX_PAIRS - BC_MASK_WORDS * BC_MASK_TILES;
static_assert(BC_MASK_BASE >= 1024 * 10);

__global__ void bc_moe_activation_mask(
    const __nv_bfloat16* acts, const int* offsets, int* pairs, const int* groups
) {
    int tile = blockIdx.x;
    if (tile >= *groups) return;
    int first = offsets[tile], count = offsets[tile + 1] - first;
    auto* masks = reinterpret_cast<uint32_t*>(pairs + BC_MASK_BASE) + tile * BC_MASK_WORDS;
    constexpr int max_rows = 8;
    for (int col = threadIdx.x; col < 1792; col += blockDim.x) {
        uint16_t active = 0;
        if (count <= max_rows) {
            #pragma unroll
            for (int r = 0; r < max_rows; ++r) {
                if (r < count) {
                    auto* x = acts + pairs[first + r] * 1792;
                    active |= reinterpret_cast<const uint16_t*>(x)[col];
                }
            }
        } else {
            // Larger groups share their weights across more rows already.
            active = 0xffff;
        }
        uint32_t mask = __ballot_sync(0xffffffff, active != 0);
        if (col % 32 == 0) {
            masks[col / 32] = mask;
        }
    }
}

// A 128-output tile assigns four output channels to each lane. Each
// load retrieves those four weights for one input. A clear mask bit
// skips a load unless a large exponent can produce Inf or NaN (even
// for a zero input). Reverse the interleave before the ordinary MMA.
__device__ __forceinline__ uint4 bc_down_four_rows(
    const uint8_t* weights, int panel, int start, int lane, uint32_t mask, const uint8_t (&scales)[4]
) {
    const auto* w = reinterpret_cast<const uint16_t*>(weights) + (panel * 1792 + start) * 32 + lane;
    uint32_t keep = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (scales[i] > 250) keep |= 0xfu << (4 * i);
    }
    uint32_t pairs[2][2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = 4 * g + k;
            uint32_t bits = (mask & (1u << i)) ? 0xffffu : keep;
            v[k] = bits ? bits & w[i * 32] : 0;
        }
        uint32_t a = v[0] | (v[2] << 16), b = v[1] | (v[3] << 16);
        pairs[g][0] = (a & 0x0f0f0f0fu) | ((b & 0x0f0f0f0fu) << 4);
        pairs[g][1] = ((a >> 4) & 0x0f0f0f0fu) | (b & 0xf0f0f0f0u);
    }
    return make_uint4(__byte_perm(pairs[0][0], pairs[1][0], 0x6420),
                      __byte_perm(pairs[0][1], pairs[1][1], 0x6420),
                      __byte_perm(pairs[0][0], pairs[1][0], 0x7531),
                      __byte_perm(pairs[0][1], pairs[1][1], 0x7531));
}

// A 64-output tile uses one byte of each four-channel packet. A
// projection can begin halfway through a panel, including at a split.
__device__ __forceinline__ uint4 bc_down_two_rows(
    const uint8_t* weights, int row, int start, int lane, uint32_t mask, const uint8_t (&scales)[4]
) {
    const auto* w = weights + ((row / 128) * 1792 + start) * 64 + lane * 2 + ((row / 64) & 1);
    uint32_t keep = (scales[0] > 250 ? 0x0fu : 0) | (scales[1] > 250 ? 0xf0u : 0);
    uint32_t words[2][2] = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t bits = (mask & (1u << i)) ? 0xffu : keep;
        uint32_t v = bits ? bits & w[i * 64] : 0;
        words[0][i / 8] |= (v & 15) << (4 * (i % 8));
        words[1][i / 8] |= (v >> 4) << (4 * (i % 8));
    }
    return make_uint4(words[0][0], words[0][1], words[1][0], words[1][1]);
}

// A lane reads four FP4 weights for one input. If the input is
// positive zero for every active row, all four dot products can
// consume zero there. Signed zero, scales and the reduction tree
// follow the same rules as the original 32-channel projection.
template<int Rows, bool Direct>
__global__ void __launch_bounds__(512) bc_moe_down_sparse_kernel(
    const __nv_bfloat16* __restrict__ acts, const int* __restrict__ experts,
    const int* __restrict__ offsets, const int* __restrict__ indices,
    const int* __restrict__ groups, const uint16_t* __restrict__ weights,
    const uint8_t* __restrict__ scales, float* __restrict__ slots
) {
    constexpr int K = 1792, N = 1536;
    static_assert(Rows == 1 || (!Direct && (Rows == 2 || Rows == 3)));
    int u = blockIdx.y;
    if (!Direct && u >= *groups) return;
    int first = Direct ? u : offsets[u];
    int end = Direct ? u + 1 : offsets[u+1];
    int tid = threadIdx.x;
    int channel = tid % 32;
    int warp = tid / 32;
    int tile = experts[u] * (N / 128) + blockIdx.x;
    __shared__ float partial[Rows][4][32][16];
    auto project = [&](auto width, int start) {
        constexpr int count = decltype(width)::value;
        int pair[count];
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            pair[b] = Direct ? start : indices[start + b];
        }
        float acc[count][4][2] = {};
        #pragma unroll 1
        for (int base = 0; base < K; base += 256) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int k = base + (half * 16 + warp) * 8;
                uint4 x[count];
                #pragma unroll
                for (int b = 0; b < count; ++b) {
                    x[b] = *reinterpret_cast<const uint4*>(acts + pair[b] * K + k);
                }
                const auto* w = weights + (tile * K + k) * 32 + channel;
                uint32_t words[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint16_t active = 0;
                    #pragma unroll
                    for (int b = 0; b < count; ++b) {
                        active |= reinterpret_cast<const uint16_t*>(&x[b])[i];
                    }
                    words[i] = active ? __ldcs(w + i * 32) : 0;
                }
                // Unpack two active inputs across all four channels
                // together. Each channel keeps its original FMA order.
                float values[8][4];
                #pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    float v[8];
                    bc_decode_octet(words[i] | (words[i + 1] << 16), v);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) values[i + j / 4][j % 4] = v[j];
                }
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int block = (tile * 4 + h) * (K / 32) + k / 32;
                    float scale = bc_ue8m0_to_f32(scales[block * 32 + channel]);
                    #pragma unroll
                    for (int b = 0; b < count; ++b) {
                        float dot = 0;
                        const auto* a = reinterpret_cast<const __nv_bfloat162*>(&x[b]);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 v = __bfloat1622float2(a[i]);
                            dot = fmaf(values[2*i][h], v.x, dot);
                            dot = fmaf(values[2*i+1][h], v.y, dot);
                        }
                        acc[b][h][half] = fmaf(dot, scale, acc[b][h][half]);
                    }
                }
            }
        }

        // Transpose the remaining partials. XOR permutes the shared
        // memory banks and is undone before the warp reduction.
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                partial[b][h][channel][warp ^ (channel & 15)] = acc[b][h][0] + acc[b][h][1];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < count; ++b) {
            int row = tid >> 4, lane = tid & 15;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float value = partial[b][h][row][lane ^ (row & 15)];
                #pragma unroll
                for (int delta = 8; delta; delta >>= 1) {
                    value += __shfl_xor_sync(0xffffffff, value, delta, 16);
                }
                if (!lane) {
                    slots[pair[b] * N + blockIdx.x * 128 + h * 32 + row] = value;
                }
            }
        }
    };
    int start = first;
    for (; start + Rows <= end; start += Rows) {
        project(std::integral_constant<int, Rows>{}, start);
        if (start + Rows < end) __syncthreads();
    }
    if constexpr (Rows == 3) {
        if (start + 2 == end) {
            project(std::integral_constant<int, 2>{}, start);
            return;
        }
    }
    if constexpr (Rows > 1) {
        if (start < end) project(std::integral_constant<int, 1>{}, start);
    }
}

// Compute structural zeros from the original down-projection layout.
// Each block covers 256 columns across all 1,536 output rows.
__global__ void bc_find_unused(const uint32_t* raw, const uint8_t* first_scales,
                               const uint8_t* down_scales, uint16_t* rows, uint32_t* skipped) {
    __shared__ uint32_t flags[8][32];
    unsigned e = blockIdx.y, group = blockIdx.x;
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned col = group * 32 + lane;
    uint32_t bits = 0;
    for (int row = warp; row < 1536; row += 8) {
        bits |= raw[(e * 1536 + row) * (1792 / 8) + col];
        // The long path expands weights to BF16 before multiplying.
        // Keep the original row if its block might require special scaling.
        if (down_scales[(e * 1536 + row) * (1792 / 32) + col / 4] > 250) bits |= 0x77777777u;
    }
    flags[warp][lane] = bits;
    __syncthreads();
    unsigned k = threadIdx.x + group * 256;
    unsigned a = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) a |= flags[i][threadIdx.x / 8];
    // Ignore just the sign bit of the E2M1 nibble. A single nonzero
    // magnitude in any output row disqualifies the whole column.
    bool zero = !(a & (7u << (4 * (threadIdx.x % 8))));
    int idx = e * 1792 + k;
    if (zero) {
        // 2^32 is an intentionally loose bound, shared with the input test.
        // Disable skipping for this column if an up-projection scale exceeds it.
        const auto* sc = first_scales + idx * 48;
        uint8_t hi = 0;
        #pragma unroll
        for (int j = 0; j < 48; ++j) if (hi < sc[j]) hi = sc[j];
        zero = hi <= 159;
    }
    rows[idx] = k | (zero ? 0x8000 : 0);
    int n = __syncthreads_count(zero);
    if (!threadIdx.x) atomicAdd(skipped, n);
}

// Move the unused rows to the end, leaving the packed weights untouched.
__global__ void bc_live_first(uint16_t* rows) {
    __shared__ int ends[56];
    const int tid = threadIdx.x;
    const int off = blockIdx.x * 1792;
    uint16_t words[7];
    unsigned keep[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        unsigned row = 256 * j + tid;
        uint16_t word = rows[off + row];
        words[j] = word;
        keep[j] = __ballot_sync(0xffffffff, !(word & 0x8000));
        if (!(tid % 32)) ends[row / 32] = __popc(keep[j]);
    }
    __syncthreads();
    if (!tid) {
        int sum = 0;
        for (int i = 0; i < 56; ++i) {
            sum += ends[i];
            ends[i] = sum;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        unsigned row = 256 * j + tid;
        // Count the live rows strictly before this one. All of the
        // original entries are in registers before we write in place.
        int index = ends[row / 32] - __popc(keep[j] & (0xffffffffu << (tid % 32)));
        if (words[j] & 0x8000) index = ends[55] + row - index;
        rows[off + index] = words[j];
    }
}

// The guard and a preclear of the private activations share a launch.
// Short steps use a single CTA for the input bound. On a long prompt,
// each input block can veto the whole step.
template<bool Prompt>
__global__ void bc_moe_bound(const uint4* in, uint4* act, int* enable, int m) {
    int units = Prompt ? m : 1;
    if (blockIdx.x >= units) {
        if (threadIdx.x < 1792 / 8)
            act[(blockIdx.x - units) * (1792 / 8) + threadIdx.x] = make_uint4(0, 0, 0, 0);
        return;
    }
    // If |x| <= 2^32, even the absolute sum of 1,536 products with
    // FP4 values <= 6 and scales <= 2^32 stays below 2^78. Our finite
    // clamp of 16 bounds the activation before rounding to BF16.
    uint32_t flags = 0;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < m * (1536 / 8); i += blockDim.x * units) {
        uint4 a = in[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned v = reinterpret_cast<const uint32_t*>(&a)[j] & 0x7fff7fffu;
            flags |= unsigned((v & 0xffff) > 0x4f80 || (v >> 16) > 0x4f80);
        }
    }
    int blocked = __syncthreads_or(flags);
    if constexpr (Prompt) {
        if (blocked && !threadIdx.x) atomicExch(enable, 0);
    } else if (!threadIdx.x) *enable = !blocked;
}
