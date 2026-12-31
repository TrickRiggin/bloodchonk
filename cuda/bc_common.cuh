#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Exact OCP MXFP4 E2M1 decode (branchless register lookup)
__device__ __forceinline__ float bc_e2m1_to_f32(uint32_t nib) {
    // nib & 0x7: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 0xFu];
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
