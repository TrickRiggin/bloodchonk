// Compile this separately with the same target and toolkit as the engine.
// Compare bits through the actual conversion helpers, including signs of zero.
#include "../cuda/bc_unpack.cuh"
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

// Compute expected E4M3 bits without using either CUDA FP8 conversion.
// Subnormals are exact multiples of 2^-9. The two NaN inputs both
// convert to the canonical BF16 NaN.
__device__ unsigned expected_fp8(unsigned byte) {
    unsigned mantissa = byte & 7u;
    unsigned exponent = (byte >> 3) & 15u;
    unsigned sign = (byte & 128u) << 8;
    if (!exponent) {
        unsigned mag = __bfloat16_as_ushort(__float2bfloat16_rn(mantissa * 0x1p-9f));
        return sign | mag;
    }
    if (exponent == 15 && mantissa == 7) return 0x7fffu;
    return sign | ((exponent + 120u) << 7) | (mantissa << 4);
}

__global__ void check_pairs(unsigned* wrong, bool inject) {
    uint16_t packed = blockIdx.x * blockDim.x + threadIdx.x;
    auto value = bc_fp8_to_bf16_pair(packed);
    unsigned hi = __bfloat16_as_ushort(value.y);
    if (inject && packed == 0x8000u) hi ^= 0x8000u;
    if (__bfloat16_as_ushort(value.x) != expected_fp8(packed & 255u) ||
        hi != expected_fp8(packed >> 8)) {
        atomicAdd(wrong, 1u);
    }
}

__global__ void check_blocks(unsigned* wrong, bool inject) {
    uint32_t bits = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t exponent = blockIdx.y;
    uint32_t x = bits | ((bits ^ 0xa5a5u) << 16);
    // Vary every nibble in every word. Shuffle their high halves to
    // expose lane, sign, word and eight-element swizzle errors.
    uint4 raw = make_uint4(x, x ^ 0x1248a53cu, ~x, x ^ 0x56bc8124u);
    unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    __align__(16) __nv_bfloat16 out[32];
    int base = ((bits >> 5) & 3u) * 8;
    bc_unpack_mx_block(raw, exponent, out, base);
    for (int j = 0; j < 32; ++j) {
        unsigned code = (words[j / 8] >> ((j & 7) * 4)) & 15;
        unsigned want;
        if (exponent >= 2 && exponent <= 250) {
            want = bc_e2m1_ue8m0_to_bf16_fast(code, (exponent - 1) << 7);
        } else {
            want = __bfloat16_as_ushort(__float2bfloat16_rn(
                bc_e2m1_to_f32(code) * bc_ue8m0_to_f32(exponent)));
        }
        unsigned got = __bfloat16_as_ushort(out[base ^ j]);
        if (inject && bits == 0 && j == 0) got ^= 1;
        if (want != got) atomicAdd(wrong, 1u);
    }
}

// Reuse one shared tile in an unrolled loop. A load treated as a pure
// function of its address will read the previous iteration's data.
__global__ void test_repeated_tile(unsigned* errors, int steps) {
    __shared__ __align__(16) __nv_bfloat16 tile[16][64];
    int lane = threadIdx.x;
    for (int step = 0; step < steps; ++step) {
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            unsigned generation = 2 * step + iter;
            #pragma unroll
            for (int i = lane; i < 256; i += 32) {
                int row = i / 16, col = i % 16;
                unsigned val = generation * 256 + i;
                if (blockIdx.x == 1 && generation == 1 && i == 87) val -= 256;
                tile[row][bc_tile_col<64>(row, col)] = __ushort_as_bfloat16(val);
            }
            __syncthreads();
            uint4 words = bc_load_tile(tile, 0, 0, lane);
            unsigned got[4] = {words.x, words.y, words.z, words.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int row = (lane >> 2) + (j & 1) * 8;
                int col = (lane & 3) * 2 + (j >> 1) * 8;
                unsigned lo = generation * 256 + row * 16 + col;
                if (got[j] != (lo | ((lo + 1) << 16))) atomicAdd(errors + blockIdx.x, 1u);
            }
            __syncthreads();
        }
    }
}

int main() {
    unsigned* bad;
    unsigned result[6];
    check(cudaMalloc(&bad, sizeof(result)));
    check(cudaMemset(bad, 0, sizeof(result)));
    check_pairs<<<256, 256>>>(bad, false);
    check(cudaGetLastError());
    check_pairs<<<256, 256>>>(bad + 3, true);
    check(cudaGetLastError());
    check_blocks<<<dim3(256, 256), 256>>>(bad + 1, false);
    check(cudaGetLastError());
    check_blocks<<<dim3(1, 3), 256>>>(bad + 2, true);
    check(cudaGetLastError());
    test_repeated_tile<<<2, 32>>>(bad + 4, 16);
    check(cudaGetLastError());
    check(cudaMemcpy(result, bad, sizeof(result), cudaMemcpyDeviceToHost));
    check(cudaFree(bad));
    std::printf("FP8 pair errors %u/65536, MXFP4 errors %u/536870912, planted errors found %u/4\n",
                result[0], result[1], result[2] + result[3]);
    std::printf("Shared tile errors %u/4096, planted stale read found %u/1\n", result[4], result[5]);
    return (result[0] || result[1] || result[2] != 3 || result[3] != 1 ||
            result[4] || result[5] != 1) ? 1 : 0;
}
