// BloodChonk — Mistral 5 Wide Residuals (3 streams, max_forget=0.1), RMSNorm, LayerNorm, Embed.
// Exact equations verified against vLLM wide_residual.py & layernorm.py.

#include "bc_common.cuh"

extern "C" cudaStream_t bc_get_stream();

// Embed tokens [M] -> replicate into 3 wide residual streams [M, 3, H] BF16
__global__ void bc_embed_wide_init_kernel(
    const int64_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ streams,
    int32_t m,
    int32_t h
) {
    int32_t tok_i = (int32_t)blockIdx.y;
    if (tok_i >= m) return;
    int64_t tid = tokens[tok_i];
    const __nv_bfloat16* src = embed + tid * h;
    __nv_bfloat16* dst_base = streams + (int64_t)tok_i * 3 * h;
    for (int32_t c = (int32_t)blockIdx.x * blockDim.x + threadIdx.x; c < h; c += (int32_t)gridDim.x * blockDim.x) {
        __nv_bfloat16 v = src[c];
        dst_base[c]         = v;
        dst_base[h + c]     = v;
        dst_base[2 * h + c] = v;
    }
}

// Embed tokens [M] -> single stream [M, H] BF16 (used by MTP drafter)
__global__ void bc_embed_single_kernel(
    const int64_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t h
) {
    int32_t tok_i = (int32_t)blockIdx.y;
    if (tok_i >= m) return;
    int64_t tid = tokens[tok_i];
    const __nv_bfloat16* src = embed + tid * h;
    __nv_bfloat16* dst = out + (int64_t)tok_i * h;
    for (int32_t c = (int32_t)blockIdx.x * blockDim.x + threadIdx.x; c < h; c += (int32_t)gridDim.x * blockDim.x) {
        dst[c] = src[c];
    }
}

// Exact Mistral 5 WideResidualConnection write (in-place on streams [M, 3, H] BF16)
// w[s] = 2 * sigmoid(write_logit[s])
// r[s] = 1 - max_forget * sigmoid(-retention_logit[s])
// x[s] = bf16(r[s] * x[s] + w[s] * (update + extra))
__global__ void bc_wide_write_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    int32_t m,
    int32_t h
) {
    int32_t tok_i = (int32_t)blockIdx.y;
    if (tok_i >= m) return;

    float w0 = 2.0f * bc_sigmoid_f32(write_logit[0]);
    float w1 = 2.0f * bc_sigmoid_f32(write_logit[1]);
    float w2 = 2.0f * bc_sigmoid_f32(write_logit[2]);
    float r0 = 1.0f - max_forget * bc_sigmoid_f32(-retention_logit[0]);
    float r1 = 1.0f - max_forget * bc_sigmoid_f32(-retention_logit[1]);
    float r2 = 1.0f - max_forget * bc_sigmoid_f32(-retention_logit[2]);

    __nv_bfloat16* sbase = streams + (int64_t)tok_i * 3 * h;
    const __nv_bfloat16* urow = update + (int64_t)tok_i * h;
    const __nv_bfloat16* erow = extra ? (extra + (int64_t)tok_i * h) : nullptr;

    for (int32_t c = ((int32_t)blockIdx.x * blockDim.x + threadIdx.x) * 4; c + 3 < h; c += (int32_t)gridDim.x * blockDim.x * 4) {
        uint2 uv = *reinterpret_cast<const uint2*>(urow + c);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        float2 u0 = __bfloat1622float2(up[0]);
        float2 u1 = __bfloat1622float2(up[1]);
        if (erow) {
            uint2 ev = *reinterpret_cast<const uint2*>(erow + c);
            const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&ev);
            float2 e0 = __bfloat1622float2(ep[0]);
            float2 e1 = __bfloat1622float2(ep[1]);
            u0.x += e0.x; u0.y += e0.y;
            u1.x += e1.x; u1.y += e1.y;
        }
        uint2 v0 = *reinterpret_cast<const uint2*>(sbase + c);
        uint2 v1 = *reinterpret_cast<const uint2*>(sbase + h + c);
        uint2 v2 = *reinterpret_cast<const uint2*>(sbase + 2 * h + c);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        float2 x00 = __bfloat1622float2(p0[0]), x01 = __bfloat1622float2(p0[1]);
        float2 x10 = __bfloat1622float2(p1[0]), x11 = __bfloat1622float2(p1[1]);
        float2 x20 = __bfloat1622float2(p2[0]), x21 = __bfloat1622float2(p2[1]);
        *reinterpret_cast<__nv_bfloat162*>(sbase + c)             = __float22bfloat162_rn(make_float2(fmaf(u0.x, w0, x00.x * r0), fmaf(u0.y, w0, x00.y * r0)));
        *reinterpret_cast<__nv_bfloat162*>(sbase + c + 2)         = __float22bfloat162_rn(make_float2(fmaf(u1.x, w0, x01.x * r0), fmaf(u1.y, w0, x01.y * r0)));
        *reinterpret_cast<__nv_bfloat162*>(sbase + h + c)         = __float22bfloat162_rn(make_float2(fmaf(u0.x, w1, x10.x * r1), fmaf(u0.y, w1, x10.y * r1)));
        *reinterpret_cast<__nv_bfloat162*>(sbase + h + c + 2)     = __float22bfloat162_rn(make_float2(fmaf(u1.x, w1, x11.x * r1), fmaf(u1.y, w1, x11.y * r1)));
        *reinterpret_cast<__nv_bfloat162*>(sbase + 2 * h + c)     = __float22bfloat162_rn(make_float2(fmaf(u0.x, w2, x20.x * r2), fmaf(u0.y, w2, x20.y * r2)));
        *reinterpret_cast<__nv_bfloat162*>(sbase + 2 * h + c + 2) = __float22bfloat162_rn(make_float2(fmaf(u1.x, w2, x21.x * r2), fmaf(u1.y, w2, x21.y * r2)));
    }
}

// Exact WideResidualReadout + RMSNorm (one block per token, 256 threads)
// Matches wide_residual.py: factor_s = bf16(sigmoid(read_logit[s])) -> mix = sum_s factor_s * x[s]
// -> mix_bf16 = bf16(mix) -> RMSNorm(mix_bf16, norm_w, eps) -> bf16
__global__ void bc_wide_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    int32_t m,
    int32_t h,
    __nv_bfloat16* __restrict__ out
) {
    int32_t tok_i = (int32_t)blockIdx.x;
    if (tok_i >= m) return;

    float f0 = __bfloat162float(__float2bfloat16_rn(bc_sigmoid_f32(read_logit[0])));
    float f1 = __bfloat162float(__float2bfloat16_rn(bc_sigmoid_f32(read_logit[1])));
    float f2 = __bfloat162float(__float2bfloat16_rn(bc_sigmoid_f32(read_logit[2])));

    const __nv_bfloat16* sbase = streams + (int64_t)tok_i * 3 * h;
    __nv_bfloat16* orow = out + (int64_t)tok_i * h;

    __shared__ float smem[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float sum_sq = 0.0f;
    for (int32_t c = tid * 4; c + 3 < h; c += blockDim.x * 4) {
        uint2 v0 = *reinterpret_cast<const uint2*>(sbase + c);
        uint2 v1 = *reinterpret_cast<const uint2*>(sbase + h + c);
        uint2 v2 = *reinterpret_cast<const uint2*>(sbase + 2 * h + c);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 a = __bfloat1622float2(p0[j]);
            float2 b = __bfloat1622float2(p1[j]);
            float2 d = __bfloat1622float2(p2[j]);
            float mx = __bfloat162float(__float2bfloat16_rn(f0 * a.x + f1 * b.x + f2 * d.x));
            float my = __bfloat162float(__float2bfloat16_rn(f0 * a.y + f1 * b.y + f2 * d.y));
            sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
        }
    }
    sum_sq = bc_warp_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = bc_warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int32_t c = tid * 4; c + 3 < h; c += blockDim.x * 4) {
        uint2 v0 = *reinterpret_cast<const uint2*>(sbase + c);
        uint2 v1 = *reinterpret_cast<const uint2*>(sbase + h + c);
        uint2 v2 = *reinterpret_cast<const uint2*>(sbase + 2 * h + c);
        uint2 wv = *reinterpret_cast<const uint2*>(norm_w + c);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 a = __bfloat1622float2(p0[j]);
            float2 b = __bfloat1622float2(p1[j]);
            float2 d = __bfloat1622float2(p2[j]);
            float2 wn = __bfloat1622float2(pw[j]);
            float mx = __bfloat162float(__float2bfloat16_rn(f0 * a.x + f1 * b.x + f2 * d.x));
            float my = __bfloat162float(__float2bfloat16_rn(f0 * a.y + f1 * b.y + f2 * d.y));
            *reinterpret_cast<__nv_bfloat162*>(orow + c + j * 2) =
                __float22bfloat162_rn(make_float2(mx * inv_rms * wn.x, my * inv_rms * wn.y));
        }
    }
}

// Standard RMSNorm (with optional residual add: if res != null, res += x in-place then RMSNorm(res))
__global__ void bc_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ norm_w,
    float eps,
    int32_t m,
    int32_t h,
    __nv_bfloat16* __restrict__ out
) {
    int32_t tok_i = (int32_t)blockIdx.x;
    if (tok_i >= m) return;
    const __nv_bfloat16* xrow = x + (int64_t)tok_i * h;
    __nv_bfloat16* rrow = res ? (res + (int64_t)tok_i * h) : nullptr;
    __nv_bfloat16* orow = out + (int64_t)tok_i * h;

    __shared__ float smem[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float sum_sq = 0.0f;
    for (int32_t c = tid; c < h; c += blockDim.x) {
        float v = __bfloat162float(xrow[c]);
        if (rrow) {
            v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(rrow[c])));
            rrow[c] = __float2bfloat16_rn(v);
        }
        sum_sq += v * v;
    }
    sum_sq = bc_warp_sum(sum_sq);
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = bc_warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    const __nv_bfloat16* src = rrow ? rrow : xrow;
    for (int32_t c = tid; c < h; c += blockDim.x) {
        float v = __bfloat162float(src[c]);
        float w = __bfloat162float(norm_w[c]);
        orow[c] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

// Standard LayerNorm with weight + bias (used by DSA Indexer q_input_norm [5632] & k_norm [128], eps=1e-6)
__global__ void bc_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    float eps,
    int32_t m,
    int32_t h,
    __nv_bfloat16* __restrict__ out
) {
    int32_t tok_i = (int32_t)blockIdx.x;
    if (tok_i >= m) return;
    const __nv_bfloat16* xrow = x + (int64_t)tok_i * h;
    __nv_bfloat16* orow = out + (int64_t)tok_i * h;

    __shared__ float smem_sum[8];
    __shared__ float smem_var[8];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    float s = 0.0f;
    for (int32_t c = tid; c < h; c += blockDim.x) {
        s += __bfloat162float(xrow[c]);
    }
    s = bc_warp_sum(s);
    if (lane == 0) smem_sum[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_sum[lane] : 0.0f;
        v = bc_warp_sum(v);
        if (lane == 0) smem_sum[0] = v / (float)h;
    }
    __syncthreads();
    float mean = smem_sum[0];

    float sq = 0.0f;
    for (int32_t c = tid; c < h; c += blockDim.x) {
        float d = __bfloat162float(xrow[c]) - mean;
        sq += d * d;
    }
    sq = bc_warp_sum(sq);
    if (lane == 0) smem_var[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_var[lane] : 0.0f;
        v = bc_warp_sum(v);
        if (lane == 0) smem_var[0] = rsqrtf(v / (float)h + eps);
    }
    __syncthreads();
    float rstd = smem_var[0];

    for (int32_t c = tid; c < h; c += blockDim.x) {
        float v = (__bfloat162float(xrow[c]) - mean) * rstd;
        float ww = __bfloat162float(w[c]);
        float bb = b ? __bfloat162float(b[c]) : 0.0f;
        orow[c] = __float2bfloat16_rn(fmaf(v, ww, bb));
    }
}

// Elementwise BF16 add: out = a + b
__global__ void bc_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

// Concat [a, b] along last dim: a [M, H], b [M, H] -> out [M, 2*H] (for MTP input projection)
__global__ void bc_concat2_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t h
) {
    int32_t tok_i = (int32_t)blockIdx.y;
    if (tok_i >= m) return;
    const __nv_bfloat16* arow = a + (int64_t)tok_i * h;
    const __nv_bfloat16* brow = b + (int64_t)tok_i * h;
    __nv_bfloat16* orow = out + (int64_t)tok_i * (2 * h);
    for (int32_t c = (int32_t)blockIdx.x * blockDim.x + threadIdx.x; c < h; c += (int32_t)gridDim.x * blockDim.x) {
        orow[c]     = arow[c];
        orow[h + c] = brow[c];
    }
}

extern "C" {

int32_t bc_embed_wide_init(uint64_t d_tokens_i64, int32_t m, int32_t h, uint64_t d_embed_bf16, uint64_t d_streams_bf16) {
    dim3 grid((h + 255) / 256, m);
    bc_embed_wide_init_kernel<<<grid, 256, 0, bc_get_stream()>>>(
        (const int64_t*)d_tokens_i64, (const __nv_bfloat16*)d_embed_bf16, (__nv_bfloat16*)d_streams_bf16, m, h);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_embed_single(uint64_t d_tokens_i64, int32_t m, int32_t h, uint64_t d_embed_bf16, uint64_t d_out_bf16) {
    dim3 grid((h + 255) / 256, m);
    bc_embed_single_kernel<<<grid, 256, 0, bc_get_stream()>>>(
        (const int64_t*)d_tokens_i64, (const __nv_bfloat16*)d_embed_bf16, (__nv_bfloat16*)d_out_bf16, m, h);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_wide_write(
    uint64_t d_streams_bf16, uint64_t d_update_bf16, uint64_t d_extra_bf16,
    uint64_t d_write_logit_f32, uint64_t d_ret_logit_f32, float max_forget, int32_t m, int32_t h
) {
    dim3 grid(((h / 4) + 255) / 256, m);
    bc_wide_write_kernel<<<grid, 256, 0, bc_get_stream()>>>(
        (__nv_bfloat16*)d_streams_bf16,
        (const __nv_bfloat16*)d_update_bf16,
        (const __nv_bfloat16*)d_extra_bf16,
        (const float*)d_write_logit_f32,
        (const float*)d_ret_logit_f32,
        max_forget, m, h);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_wide_read_rmsnorm(
    uint64_t d_streams_bf16, uint64_t d_read_logit_f32, uint64_t d_norm_w_bf16,
    float eps, int32_t m, int32_t h, uint64_t d_out_bf16
) {
    bc_wide_read_rmsnorm_kernel<<<m, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_streams_bf16,
        (const float*)d_read_logit_f32,
        (const __nv_bfloat16*)d_norm_w_bf16,
        eps, m, h, (__nv_bfloat16*)d_out_bf16);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_rmsnorm(uint64_t d_x_bf16, uint64_t d_res_bf16, uint64_t d_w_bf16, float eps, int32_t m, int32_t h, uint64_t d_out_bf16) {
    bc_rmsnorm_kernel<<<m, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_x_bf16, (__nv_bfloat16*)d_res_bf16,
        (const __nv_bfloat16*)d_w_bf16, eps, m, h, (__nv_bfloat16*)d_out_bf16);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_layernorm(uint64_t d_x_bf16, uint64_t d_w_bf16, uint64_t d_b_bf16, float eps, int32_t m, int32_t h, uint64_t d_out_bf16) {
    bc_layernorm_kernel<<<m, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_x_bf16, (const __nv_bfloat16*)d_w_bf16,
        (const __nv_bfloat16*)d_b_bf16, eps, m, h, (__nv_bfloat16*)d_out_bf16);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_add_bf16(uint64_t d_a, uint64_t d_b, uint64_t d_out, int64_t n) {
    int blocks = (int)((n + 255) / 256);
    bc_add_bf16_kernel<<<blocks, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_a, (const __nv_bfloat16*)d_b, (__nv_bfloat16*)d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_concat2_bf16(uint64_t d_a, uint64_t d_b, uint64_t d_out, int32_t m, int32_t h) {
    dim3 grid((h + 255) / 256, m);
    bc_concat2_bf16_kernel<<<grid, 256, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_a, (const __nv_bfloat16*)d_b, (__nv_bfloat16*)d_out, m, h);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

} // extern "C"
