#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Exact OCP MXFP4 (E2M1 x UE8M0) -> BF16 bit pattern (zero-LUT, branchless!).
// Valid for all e_sf in [2, 250] (exact power-of-2 exponent shift; 100% bit-exact!).
__device__ __forceinline__ uint16_t bc_e2m1_ue8m0_to_bf16_fast(uint32_t nib, uint32_t base_exp) {
    uint32_t m = nib & 7u;
    uint32_t sign = (nib & 8u) << 12;
    uint32_t adj = (m == 1u) ? 0u : (m << 6);
    uint32_t mag = (m == 0u) ? 0u : (base_exp + adj);
    return (uint16_t)(sign | mag);
}

// Exact OCP MXFP4 E2M1 decode (zero constant-cache LUT, pure register ALU!)
__device__ __forceinline__ float bc_e2m1_to_f32(uint32_t nib) {
    uint32_t bf16 = bc_e2m1_ue8m0_to_bf16_fast(nib, 0x3F00u);
    return __uint_as_float(bf16 << 16);
}

__device__ __forceinline__ float2 bc_fp8x2_to_f32x2(uint16_t packed2) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(packed2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
}

// Exact UE8M0 exponent byte -> float32 power-of-two scale (OCP MX spec)
__device__ __forceinline__ float bc_ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f; // 2^-127
    return __uint_as_float(((uint32_t)e) << 23);
}

// Exact upward power-of-two scale matching vLLM sparse_mqa_fp8_cache.py & indexer.py:
// scale = next_pow2(max(amax, amax_floor) / 448.0f)
__device__ __forceinline__ float bc_ue8m0_pow2_scale(float amax, float amax_floor) {
    float a = fmaxf(amax, amax_floor);
    float s = a * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}

// Exact Mistral 5 clamped squared ReLU (mlp.py):
// y = relu(clamp_scale * tanh(x / clamp_scale))^2
__device__ __forceinline__ float bc_clamped_relu2_f32(float x, float clamp_scale, float inv_clamp_scale) {
    float c = clamp_scale * tanhf(x * inv_clamp_scale);
    float r = (c > 0.0f) ? c : ((c == c) ? 0.0f : c); // propagate NaN
    return r * r;
}

__device__ __forceinline__ float bc_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float bc_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bc_softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float bc_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float bc_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float bc_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return (float)f;
}

__device__ __forceinline__ uint8_t bc_f32_to_fp8_e4m3(float v) {
    float c = fminf(fmaxf(v, -448.0f), 448.0f);
    __nv_fp8_e4m3 f(c);
    return f.__x;
}

// Permute whole 16-byte vectors inside a shared-memory row. Each
// ldmatrix group sees eight different banks of four words. A 128-wide
// tile also spreads four unpackers writing the same row across banks.
template<int STRIDE>
__device__ __forceinline__ int bc_tile_col(int row, int col) {
    if constexpr (STRIDE == 128) return col ^ ((row & 7) * 8) ^ ((col / 64) * 16);
    if constexpr (STRIDE == 64) return col ^ ((row & 7) * 8);
    if constexpr (STRIDE == 32) return col ^ (((row / 2) & 3) * 8);
    return col;
}

// Load a 16x16 BF16 tile in TL, BL, TR, BR register order for m16n8k16.
template<int STRIDE>
__device__ __forceinline__ uint4 bc_load_tile(const __nv_bfloat16 (*tile)[STRIDE],
                                              int row, int col, int lane) {
    int r = row + (lane & 15);
    const auto* p = &tile[r][bc_tile_col<STRIDE>(r, col + (lane >> 4) * 8)];
    unsigned addr = (unsigned)__cvta_generic_to_shared(p);
    uint4 result;
    // The same shared address holds different data in successive K tiles.
    // Mark the read as a memory access even when the compiler unrolls the loop.
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
        : "r"(addr) : "memory");
    return result;
}

__device__ __forceinline__ void bc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Host dispatch only. A resumed <=8-row suffix can belong to a wider prefill
// matrix. This engine drives one stream per CPU worker.
extern thread_local bool bc_wide_suffix;
// Verification is a batch of independent single-row dots. A long
// literal match can span several register tiles without using prefill MMA.
extern thread_local bool bc_verifying;
