// Bitwise oracle for the packed single-token and grouped expert kernels.
// Compile with the CUDA memory unit. Only two channel blocks are needed.
#include "../cuda/bc_moe.cu"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int inputs = 1792, stride = 1536, channels = 64, pairs = 5;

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
    }
    // Two groups for one expert. The second group has an odd-sized tail.
    std::vector<int> expert(pairs, 0), offsets{0, 2, 5}, indices{3, 1, 2, 4, 0}, groups{2};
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
    for (int mode = 0; mode < 3; ++mode) {
        auto actual = out;
        checked(cudaMemcpy(d_out, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice));
        dim3 grid(channels / 32, pairs);
        auto check = [&](auto width, auto direct) {
            bc_moe_down_sparse_kernel<decltype(width)::value, decltype(direct)::value>
                <<<grid, 512>>>(d_x, d_experts, d_offsets, d_indices, d_groups, d_w, d_sf, d_out + 1);
        };
        if (mode == 0) check(std::integral_constant<int, 1>{}, std::true_type{});
        if (mode == 1) check(std::integral_constant<int, 1>{}, std::false_type{});
        if (mode == 2) check(std::integral_constant<int, 2>{}, std::false_type{});
        checked(cudaGetLastError());
        checked(cudaMemcpy(actual.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad = mismatch(expected, actual);
        unsigned char* bytes = reinterpret_cast<unsigned char*>(actual.data());
        bytes[sizeof(float) * (1 + mode * stride)] ^= 1;
        bytes[sizeof(float) * (channels + 1)] ^= 2;
        int planted = mismatch(expected, actual);
        std::printf("Kernel %d checked %d channels, %d mismatches, %d of 2 planted faults caught\n",
                    mode, pairs * channels, bad, planted);
        if (bad != 0 || planted != 2) return 1;
    }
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
