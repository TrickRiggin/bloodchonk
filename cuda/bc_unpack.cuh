#pragma once

#include "bc_common.cuh"

__device__ __forceinline__ __nv_bfloat162 bc_fp8_to_bf16_pair(uint16_t bytes) {
    return __float22bfloat162_rn(bc_fp8x2_to_f32x2(bytes));
}

// Each nibble addresses an exact BF16 magnitude. Restore the four
// sign bits with a separate byte permutation, including negative zero.
__device__ __forceinline__ uint2 bc_e2m1_quad(uint32_t packed) {
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, packed);
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, packed);
    hi |= __byte_perm(0x00008000u, 0u, (packed >> 3) & 0x1111u);
    unsigned a = __byte_perm(lo, hi, 0x5140u);
    unsigned b = __byte_perm(lo, hi, 0x7362u);
    return make_uint2(a, b);
}

// Applying the power-of-two BF16 scale is exact for normal exponents.
__device__ __forceinline__ uint2 bc_mxfp4_quad(uint32_t packed, __nv_bfloat162 scale) {
    uint2 raw = bc_e2m1_quad(packed);
    unsigned a = raw.x, b = raw.y;
    __nv_bfloat162 f = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a), scale);
    __nv_bfloat162 g = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b), scale);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&f), *reinterpret_cast<const uint32_t*>(&g));
}

template<int Words = 4>
__device__ __forceinline__ void bc_unpack_mx_block(uint4 wv, uint8_t e_sf, __nv_bfloat16* dst, int base) {
    static_assert(Words == 1 || Words == 2 || Words == 4);
    uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    if (e_sf >= 2u && e_sf <= 250u) {
        const __nv_bfloat162 scale = __float2bfloat162_rn(bc_ue8m0_to_f32(e_sf));
        #pragma unroll
        for (int w = 0; w < Words; ++w) {
            uint2 a = bc_mxfp4_quad(words[w], scale);
            uint2 b = bc_mxfp4_quad(words[w] >> 16, scale);
            *reinterpret_cast<uint4*>(&dst[base ^ (w * 8)]) = make_uint4(a.x, a.y, b.x, b.y);
        }
    } else {
        float sc = bc_ue8m0_to_f32(e_sf);
        #pragma unroll
        for (int w = 0; w < Words; ++w) {
            uint32_t p = words[w];
            __nv_bfloat162 out[4];
            out[0] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p) * sc,       bc_e2m1_to_f32(p >> 4) * sc));
            out[1] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 8) * sc,  bc_e2m1_to_f32(p >> 12) * sc));
            out[2] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 16) * sc, bc_e2m1_to_f32(p >> 20) * sc));
            out[3] = __float22bfloat162_rn(make_float2(bc_e2m1_to_f32(p >> 24) * sc, bc_e2m1_to_f32(p >> 28) * sc));
            *reinterpret_cast<uint4*>(&dst[base ^ (w * 8)]) = *reinterpret_cast<const uint4*>(out);
        }
    }
}
