// Bitwise oracle for the packed single-token and grouped expert kernels.
// Compile with the CUDA memory unit. Test one panel of 128 channels.
#include "../cuda/bc_moe.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int inputs = 1792, stride = 1536, channels = 128, pairs = 11;

void checked(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

template<typename T> T* upload(const std::vector<T>& data) {
    T* ptr;
    checked(cudaMalloc(&ptr, data.size() * sizeof(T)));
    checked(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

unsigned mix(unsigned x) {
    x += 0x36D1D68F;
    x = (x ^ (x >> 15)) * 0xCE2D8C2B;
    return x ^ (x >> 13);
}

float reference(int channel, const __nv_bfloat16* a, const uint16_t* w, const uint8_t* sf) {
    constexpr float table[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float lane[32] = {};
    for (int k = 0; k < inputs; k += 8) {
        float dot = 0;
        for (int j = 0; j < 8; ++j) {
            int i = k + j;
            unsigned q = w[channel * (inputs / 4) + i / 4] >> (4 * (i % 4)) & 15;
            float v = (q & 8) ? -table[q & 7] : table[q & 7];
            dot = std::fma(v, __bfloat162float(a[i]), dot);
        }
        int power = int(sf[channel * (inputs / 32) + k / 32]) - 127;
        int l = k / 8 % 32;
        lane[l] = std::fma(dot, std::ldexp(1.0f, power), lane[l]);
    }
    for (int d = 16; d; d /= 2) {
        for (int i = 0; i < d; ++i) lane[i] += lane[i + d];
    }
    return lane[0];
}

int mismatch(const std::vector<float>& expected, const std::vector<float>& actual) {
    int count = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(float))) ++count;
    }
    return count;
}
}  // namespace

int main() {
    std::vector<uint16_t> w(channels * inputs / 4);
    std::vector<uint8_t> sf(channels * inputs / 32);
    std::vector<__nv_bfloat16> x(pairs * inputs);
    for (unsigned i = 0; i < w.size(); ++i) w[i] = mix(i);
    for (unsigned i = 0; i < sf.size(); ++i) sf[i] = mix(i + 89) % 255;
    for (int k = 0; k < inputs; ++k) {
        // Positive zero, negative zero, isolated active groups, sparse and dense.
        x[k] = __float2bfloat16(0.f);
        x[inputs + k] = __float2bfloat16(-0.f);
        x[2 * inputs + k] = __float2bfloat16(k % 33 == 2 ? 0.001f : 0.f);
        x[3 * inputs + k] = __float2bfloat16(mix(k) % 7 == 0 ? 0.000013f * (k % 317) : 0.f);
        x[4 * inputs + k] = __float2bfloat16(0.000017f * (k % 239));
        for (int p = 5; p < pairs; ++p) {
            x[p * inputs + k] = __float2bfloat16(k % 91 == p * 4 ? 0.0001f * p : 0.f);
        }
    }
    // One expert with nonconsecutive assignments. Move the group
    // boundary below to exercise singleton, even, odd and empty groups.
    std::vector<int> expert(pairs, 0), offsets{0, 0, pairs}, indices{3, 1, 2, 4, 0, 10, 6, 9, 8, 7, 5}, groups{2};
    auto d_w = upload(w);
    auto d_sf = upload(sf);
    auto d_x = upload(x);
    auto d_experts = upload(expert);
    auto d_offsets = upload(offsets);
    auto d_indices = upload(indices);
    auto d_groups = upload(groups);
    std::vector<float> out(stride * pairs + 2, -417.0f);
    float* d_out = upload(out);
    auto expected = out;
    for (int p = 0; p < pairs; ++p) {
        for (int c = 0; c < channels; ++c) {
            expected[1 + p * stride + c] = reference(c, x.data() + p * inputs, w.data(), sf.data());
        }
    }
    bc_pack_down_kernel<<<channels / 32, 256>>>(d_w, d_sf);
    checked(cudaGetLastError());
    bc_interleave_down_kernel<<<channels / 32, 256>>>(d_w);
    checked(cudaGetLastError());
    auto check_decode = [&](int mode) {
        auto actual = out;
        checked(cudaMemcpy(d_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
        dim3 grid(channels / 128, pairs);
        auto check = [&](auto width, auto direct) {
            bc_moe_down_sparse_kernel<decltype(width)::value, decltype(direct)::value>
                <<<grid, 512>>>(d_x, d_experts, d_offsets, d_indices, d_groups, d_w, d_sf, d_out + 1);
        };
        if (mode == 0) check(std::integral_constant<int, 1>{}, std::true_type{});
        if (mode == 1) check(std::integral_constant<int, 1>{}, std::false_type{});
        if (mode == 2) check(std::integral_constant<int, 2>{}, std::false_type{});
        if (mode == 3) check(std::integral_constant<int, 3>{}, std::false_type{});
        checked(cudaGetLastError());
        checked(cudaMemcpy(actual.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = mismatch(expected, actual);
        unsigned char* bytes = reinterpret_cast<unsigned char*>(actual.data());
        bytes[sizeof(float) * (1 + mode * stride)] ^= 1;
        bytes[sizeof(float) * (channels + 1)] ^= 2;
        int planted = mismatch(expected, actual);
        if (bad || planted != 2) {
            std::fprintf(stderr, "Decode mode %d, split %d, %d mismatches, %d of 2 planted faults caught\n",
                         mode, offsets[1], bad, planted);
            return false;
        }
        return true;
    };
    if (!check_decode(0)) return 1;
    for (int split = 0; split <= pairs; ++split) {
        offsets[1] = split;
        checked(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (!check_decode(1) || !check_decode(2) || !check_decode(3)) return 1;
    }
    std::puts("Decode FP32 slots, guards and planted faults checked at every group boundary");
    // The prompt path uses the same fine-grained mask across the rows
    // sharing an expert. Compare every FP32 slot to a full tensor-core
    // pass, including scales that can make an individual weight infinite.
    using Narrow = ExpertTile<32, 64, 128, 16, 16>;
    using Wide = ExpertTile<32, 128, 64, 16, 32>;
    for (int split : {0, 1, 2, 3, 6, 7, 8, 10}) {
        int count = split ? 2 : 1;
        std::vector<int> ranges{0, split ? split : pairs, pairs};
        std::vector<int> ids(BC_MOE_MAX_PAIRS, -1);
        // The second group has only sparse or zero rows for split >= 2.
        // Put negative zero and the dense input first to exercise both
        // sides of the row cutoff with nontrivial masks.
        for (int p = 0; p < pairs; ++p) ids[p] = p;
        ids[0] = 4;
        ids[4] = 0;
        auto d_ids = upload(ids);
        checked(cudaMemcpy(d_groups, &count, sizeof(int), cudaMemcpyHostToDevice));
        checked(cudaMemcpy(d_offsets, ranges.data(), ranges.size() * sizeof(int), cudaMemcpyHostToDevice));
        bc_moe_activation_mask<<<pairs, inputs / 4>>>(d_x, d_offsets, d_ids, d_groups);
        checked(cudaGetLastError());
        auto found = ids;
        checked(cudaMemcpy(found.data(), d_ids, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int t = 0; t < count; ++t) {
            for (int i = 0; i < BC_MASK_WORDS; ++i) {
                unsigned mask = 0;
                for (int r = ranges[t]; r < ranges[t + 1]; ++r) {
                    for (int j = 0; j < 32; ++j) {
                        unsigned short bits;
                        std::memcpy(&bits, &x[ids[r] * inputs + 32 * i + j], sizeof(bits));
                        if (bits) mask |= 1u << j;
                    }
                }
                if (ranges[t + 1] - ranges[t] > 8) mask = ~0u;
                ids[BC_MASK_BASE + t * BC_MASK_WORDS + i] = int(mask);
            }
        }
        if (found != ids) {
            std::fprintf(stderr, "Activity bits or routing address mismatch, split %d\n", split);
            return 1;
        }
        auto run = [&](auto tile, auto masked) {
            using Tile = decltype(tile);
            auto actual = out;
            checked(cudaMemcpy(d_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
            bc_moe_mxfp4_mma_grouped_kernel<false, Tile, 0, true, decltype(masked)::value, false>
                <<<dim3(channels / Tile::cols, pairs), Tile::threads>>>(d_x, d_experts, d_offsets, d_ids, d_groups,
                    reinterpret_cast<const uint8_t*>(d_w), d_sf, d_out + 1, 10, stride, inputs, 0.f, 0.f);
            checked(cudaGetLastError());
            checked(cudaMemcpy(actual.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            return actual;
        };
        auto dense = run(Narrow{}, std::false_type{});
        if (mismatch(dense, run(Narrow{}, std::true_type{})) ||
            mismatch(dense, run(Wide{}, std::true_type{})) || !mismatch(dense, out)) {
            std::fprintf(stderr, "Masked projection mismatch or missing results, split %d\n", split);
            return 1;
        }
        if (split != 0) {
            checked(cudaMemset(d_ids + BC_MASK_BASE, 0, BC_MASK_WORDS * count * sizeof(int)));
            if (!mismatch(dense, run(Narrow{}, std::true_type{})) ||
                !mismatch(dense, run(Wide{}, std::true_type{}))) {
                std::fprintf(stderr, "Missing weights went undetected, split %d\n", split);
                return 1;
            }
        }
        checked(cudaFree(d_ids));
    }
    std::puts("Prompt masks, FP32 slots, guards and deliberately empty masks on both layouts checked");
    checked(cudaFree(d_out));
    checked(cudaFree(d_groups));
    checked(cudaFree(d_indices));
    checked(cudaFree(d_offsets));
    checked(cudaFree(d_experts));
    checked(cudaFree(d_x));
    checked(cudaFree(d_sf));
    checked(cudaFree(d_w));
    return 0;
}
