#include <type_traits>
// BloodChonk — Mistral 5 Gated Delta Product (GDP, num_householder=3) sm_121a CUDA kernels.
// Exact equations verified against vLLM gdp.py, gdp_log_decay.py, fused_recurrent.py, layernorm.py.

#include "bc_common.cuh"

extern "C" cudaStream_t bc_get_stream();

// ============================================================================
// 1. Causal Depthwise Conv1d (width=4) + SiLU
//    Operates in-place on the first `conv_dim` columns of `qkv_buf [M, row_stride]`.
//    conv_state: [3, conv_dim] BF16 (holds last 3 raw pre-conv inputs: row 0=t-3, 1=t-2, 2=t-1).
//    conv_w:     [conv_dim, 4] BF16 (weights for [t-3, t-2, t-1, t]).
// ============================================================================

__global__ void bc_gdp_conv1d_silu_kernel(
    __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    int32_t M,
    int32_t conv_dim,
    int32_t row_stride
) {
    int32_t c = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    float s0 = __bfloat162float(conv_state[0 * (int64_t)conv_dim + c]);
    float s1 = __bfloat162float(conv_state[1 * (int64_t)conv_dim + c]);
    float s2 = __bfloat162float(conv_state[2 * (int64_t)conv_dim + c]);

    for (int32_t t = 0; t < M; ++t) {
        int64_t off = (int64_t)t * row_stride + c;
        float x = __bfloat162float(qkv_buf[off]);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_buf[off] = __float2bfloat16_rn(bc_silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s0);
    conv_state[1 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s1);
    conv_state[2 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s2);
}

// Same causal conv1d + SiLU, additionally saving post-token conv state into conv_snap[t, 3, conv_dim]
template<bool Siblings>
__global__ void bc_gdp_conv1d_silu_snap_kernel(
    __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snap,
    int32_t M,
    int32_t conv_dim,
    int32_t row_stride
) {
    int32_t c = (int32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = __bfloat162float(w[0]);
    float w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]);
    float w3 = __bfloat162float(w[3]);

    float s0 = __bfloat162float(conv_state[0 * (int64_t)conv_dim + c]);
    float s1 = __bfloat162float(conv_state[1 * (int64_t)conv_dim + c]);
    float s2 = __bfloat162float(conv_state[2 * (int64_t)conv_dim + c]);

    for (int32_t t = 0; t < M; ++t) {
        const float parent0 = s0, parent1 = s1, parent2 = s2;
        int64_t off = (int64_t)t * row_stride + c;
        float x = __bfloat162float(qkv_buf[off]);
        float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        qkv_buf[off] = __float2bfloat16_rn(bc_silu_f32(acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snap) {
            int64_t base = (int64_t)t * 3 * conv_dim;
            conv_snap[base + 0 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s0);
            conv_snap[base + 1 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s1);
            conv_snap[base + 2 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s2);
        }
        // Both last rows descend from the same prefix. Keep the first
        // child's snapshot but start the second from the original state.
        if (Siblings && t == M - 2) {
            s0 = parent0;
            s1 = parent1;
            s2 = parent2;
        }
    }

    conv_state[0 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s0);
    conv_state[1 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s1);
    conv_state[2 * (int64_t)conv_dim + c] = __float2bfloat16_rn(s2);
}

// ============================================================================
// 2. Register-Resident 3-Householder Gated Delta Product Recurrence (K=128, V=64)
//    Grid: (n_heads, 16), Block: 128 threads (4 warps = 4 v-rows per block).
//    Each warp owns ONE entire 128-element row S[h, v_row, 0..127] in 4 FP32 regs!
//    State layout: ssm_state [n_heads, 64, 128] FP32.
//
//    Matches vLLM fused_recurrent_gated_delta_rule + _expand_householder_updates:
//      q_n = q / sqrt(sum(q^2) + 1e-6) * (128^-0.5)
//      g   = max(-exp(A_log[h]) * softplus(decay[t, h] + dt_bias[h]), lower_bound)
//      S  *= exp(g)
//      for u in 0..2:
//        k_n = k[u] / sqrt(sum(k[u]^2) + 1e-6)
//        v_pred = sum_k(S[v, k] * k_n[k])
//        beta_u = sigmoid(beta_logit[t, h, u])
//        S[v, k] += ((v[u, v_row] - v_pred) * beta_u) * k_n[k]
//      out[t, h, v_row] = sum_k(S[v, k] * q_n[k])
// ============================================================================

__global__ void bc_gdp_delta_rule_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ decay_beta_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out_buf,
    int32_t M,
    int32_t n_heads,
    int32_t qkv_row_stride,
    int32_t db_row_stride,
    float decay_lower_bound
) {
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 64;
    constexpr int NUM_H = 3;
    constexpr float Q_SCALE = 0.08838834764831845f; // 128^-0.5

    const int h = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int v_row = (int)blockIdx.y * 4 + warp;
    if (h >= n_heads || v_row >= V_DIM) return;

    // Offsets inside qkv_buf row: [q(H*128) | k(H*3*128) | v(H*3*64) | gate(H*64)]
    const int q_base = h * K_DIM;
    const int k_base = n_heads * K_DIM + h * (NUM_H * K_DIM);
    const int v_base = n_heads * K_DIM + n_heads * (NUM_H * K_DIM) + h * (NUM_H * V_DIM);

    // Load 4 state floats for S[h, v_row, lane*4 .. lane*4+3]
    float* s_ptr = ssm_state + ((int64_t)h * V_DIM + v_row) * K_DIM + lane * 4;
    float4 sv = *reinterpret_cast<const float4*>(s_ptr);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    const float neg_exp_a = -expf(a_log[h]);
    const float bias_h = dt_bias[h];

    for (int32_t t = 0; t < M; ++t) {
        const __nv_bfloat16* row = qkv_buf + (int64_t)t * qkv_row_stride;
        const __nv_bfloat16* db  = decay_beta_buf + (int64_t)t * db_row_stride;

        // 1. Decay on Householder step 0 only
        float d_logit = __bfloat162float(db[h]);
        float g = neg_exp_a * bc_softplus_f32(d_logit + bias_h);
        if (g < decay_lower_bound) g = decay_lower_bound;
        float eg = expf(g);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;

        // 2. Three sequential Householder delta-rule updates
        #pragma unroll
        for (int u = 0; u < NUM_H; ++u) {
            const __nv_bfloat16* kp = row + k_base + u * K_DIM + lane * 4;
            float k0 = __bfloat162float(kp[0]);
            float k1 = __bfloat162float(kp[1]);
            float k2 = __bfloat162float(kp[2]);
            float k3 = __bfloat162float(kp[3]);

            float k_sq = bc_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float inv_kn = rsqrtf(k_sq + 1e-6f);
            k0 *= inv_kn; k1 *= inv_kn; k2 *= inv_kn; k3 *= inv_kn;

            float v_pred = bc_warp_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            float v_cur = __bfloat162float(row[v_base + u * V_DIM + v_row]);
            float beta_logit = __bfloat162float(db[n_heads + h * NUM_H + u]);
            float beta_u = bc_sigmoid_f32(beta_logit);
            float delta = (v_cur - v_pred) * beta_u;

            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);
        }

        // 3. Query readout after final Householder update
        const __nv_bfloat16* qp = row + q_base + lane * 4;
        float q0 = __bfloat162float(qp[0]);
        float q1 = __bfloat162float(qp[1]);
        float q2 = __bfloat162float(qp[2]);
        float q3 = __bfloat162float(qp[3]);
        float q_sq = bc_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_mult = rsqrtf(q_sq + 1e-6f) * Q_SCALE;
        q0 *= q_mult; q1 *= q_mult; q2 *= q_mult; q3 *= q_mult;

        float o_val = bc_warp_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
        if (lane == 0) {
            out_buf[(int64_t)t * (n_heads * V_DIM) + h * V_DIM + v_row] = __float2bfloat16_rn(o_val);
        }
    }

    // Store updated FP32 state back once per chunk
    *reinterpret_cast<float4*>(s_ptr) = make_float4(s0, s1, s2, s3);
}

// Same 3-Householder GDP recurrence, additionally writing post-token FP32 state into ssm_snap[t, n_heads, 64, 128]
template<bool Siblings>
__global__ void bc_gdp_delta_rule_snap_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ decay_beta_buf,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snap,
    __nv_bfloat16* __restrict__ out_buf,
    int32_t M,
    int32_t n_heads,
    int32_t qkv_row_stride,
    int32_t db_row_stride,
    float decay_lower_bound
) {
    constexpr int K_DIM = 128;
    constexpr int V_DIM = 64;
    constexpr int NUM_H = 3;
    constexpr float Q_SCALE = 0.08838834764831845f;

    const int h = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int v_row = (int)blockIdx.y * 4 + warp;
    if (h >= n_heads || v_row >= V_DIM) return;

    const int q_base = h * K_DIM;
    const int k_base = n_heads * K_DIM + h * (NUM_H * K_DIM);
    const int v_base = n_heads * K_DIM + n_heads * (NUM_H * K_DIM) + h * (NUM_H * V_DIM);

    const int64_t state_stride = (int64_t)n_heads * V_DIM * K_DIM;
    const int64_t elem_off = ((int64_t)h * V_DIM + v_row) * K_DIM + lane * 4;
    float* s_ptr = ssm_state + elem_off;
    float4 sv = *reinterpret_cast<const float4*>(s_ptr);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    const float neg_exp_a = -expf(a_log[h]);
    const float bias_h = dt_bias[h];

    for (int32_t t = 0; t < M; ++t) {
        const float4 parent = make_float4(s0, s1, s2, s3);
        const __nv_bfloat16* row = qkv_buf + (int64_t)t * qkv_row_stride;
        const __nv_bfloat16* db  = decay_beta_buf + (int64_t)t * db_row_stride;

        float d_logit = __bfloat162float(db[h]);
        float g = neg_exp_a * bc_softplus_f32(d_logit + bias_h);
        if (g < decay_lower_bound) g = decay_lower_bound;
        float eg = expf(g);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;

        #pragma unroll
        for (int u = 0; u < NUM_H; ++u) {
            const __nv_bfloat16* kp = row + k_base + u * K_DIM + lane * 4;
            float k0 = __bfloat162float(kp[0]);
            float k1 = __bfloat162float(kp[1]);
            float k2 = __bfloat162float(kp[2]);
            float k3 = __bfloat162float(kp[3]);

            float k_sq = bc_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            float inv_kn = rsqrtf(k_sq + 1e-6f);
            k0 *= inv_kn; k1 *= inv_kn; k2 *= inv_kn; k3 *= inv_kn;

            float v_pred = bc_warp_sum(fmaf(s0, k0, fmaf(s1, k1, fmaf(s2, k2, s3 * k3))));
            float v_cur = __bfloat162float(row[v_base + u * V_DIM + v_row]);
            float beta_logit = __bfloat162float(db[n_heads + h * NUM_H + u]);
            float beta_u = bc_sigmoid_f32(beta_logit);
            float delta = (v_cur - v_pred) * beta_u;

            s0 = fmaf(delta, k0, s0);
            s1 = fmaf(delta, k1, s1);
            s2 = fmaf(delta, k2, s2);
            s3 = fmaf(delta, k3, s3);
        }

        if (ssm_snap) {
            *reinterpret_cast<float4*>(ssm_snap + (int64_t)t * state_stride + elem_off) = make_float4(s0, s1, s2, s3);
        }

        const __nv_bfloat16* qp = row + q_base + lane * 4;
        float q0 = __bfloat162float(qp[0]);
        float q1 = __bfloat162float(qp[1]);
        float q2 = __bfloat162float(qp[2]);
        float q3 = __bfloat162float(qp[3]);
        float q_sq = bc_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float q_mult = rsqrtf(q_sq + 1e-6f) * Q_SCALE;
        q0 *= q_mult; q1 *= q_mult; q2 *= q_mult; q3 *= q_mult;

        float o_val = bc_warp_sum(fmaf(s0, q0, fmaf(s1, q1, fmaf(s2, q2, s3 * q3))));
        if (lane == 0) {
            out_buf[(int64_t)t * (n_heads * V_DIM) + h * V_DIM + v_row] = __float2bfloat16_rn(o_val);
        }
        if (Siblings && t == M - 2) {
            s0 = parent.x;
            s1 = parent.y;
            s2 = parent.z;
            s3 = parent.w;
        }
    }

    *reinterpret_cast<float4*>(s_ptr) = make_float4(s0, s1, s2, s3);
}

// ============================================================================
// 3. Exact RMSNormGated (norm_before_gate=False, activation="silu", group_size=64)
//    Matches vLLM MistralGDPAttention o_norm:
//      xg = x * silu(gate)
//      out = rms_norm_per_group_64(xg, weight, eps)
//    Reads gate directly from qkv_buf at offset `gate_offset` with `qkv_row_stride`!
// ============================================================================

__global__ void bc_rmsnorm_gated_kernel(
    const __nv_bfloat16* __restrict__ x_buf,
    const __nv_bfloat16* __restrict__ gate_buf,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_buf,
    int32_t M,
    int32_t n_heads,
    int32_t head_v_dim,
    int32_t gate_offset,
    int32_t gate_row_stride,
    float eps
) {
    // 1 warp handles 1 (token, head) group of 64 elements (2 elems/lane)
    const int32_t flat_group = (int32_t)blockIdx.x * 4 + (int32_t)(threadIdx.x >> 5);
    const int32_t lane = threadIdx.x & 31;
    if (flat_group >= M * n_heads) return;

    const int32_t t = flat_group / n_heads;
    const int32_t h = flat_group % n_heads;
    const int32_t out_dim = n_heads * head_v_dim;
    const int32_t h_off = h * head_v_dim;

    const __nv_bfloat16* xp = x_buf + (int64_t)t * out_dim + h_off;
    const __nv_bfloat16* gp = gate_buf + (int64_t)t * gate_row_stride + gate_offset + h_off;
    const __nv_bfloat16* wp = weight + h_off;
    __nv_bfloat16* op = out_buf + (int64_t)t * out_dim + h_off;

    // head_v_dim == 64 -> each lane holds 2 elements
    int c0 = lane;
    int c1 = lane + 32;
    float v0 = (c0 < head_v_dim) ? (__bfloat162float(xp[c0]) * bc_silu_f32(__bfloat162float(gp[c0]))) : 0.0f;
    float v1 = (c1 < head_v_dim) ? (__bfloat162float(xp[c1]) * bc_silu_f32(__bfloat162float(gp[c1]))) : 0.0f;

    float sq = bc_warp_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrtf(sq / (float)head_v_dim + eps);

    if (c0 < head_v_dim) op[c0] = __float2bfloat16_rn(v0 * inv_rms * __bfloat162float(wp[c0]));
    if (c1 < head_v_dim) op[c1] = __float2bfloat16_rn(v1 * inv_rms * __bfloat162float(wp[c1]));
}

// Long prompt path. A recurrent state has 64 value rows, but the same
// normalized query, three keys, decay and beta apply to all of them.
// Materialize those inputs once, in parallel across positions. Preserve
// the BF16 rounding boundary immediately after the causal convolution.
struct alignas(16) BcDeltaInput {
    float q[128], k[3][128], v[3][64];
    float4 gates;
};

// Each of the six warps prepares an independent part of a head.
// The initial launch handles a complete head in one block. Subsequent
// launches split the same work over smaller blocks alongside the scan.
struct BcDeltaSource {
    const __nv_bfloat16 *qkv, *weights, *state, *db;
    const float *a_log, *bias;
    int heads, stride;
    float floor;

    __device__ __forceinline__ void prepare(BcDeltaInput* dst, int begin, int local, int h, int tid) const {
        const int t = begin + local, lane = tid & 31, warp = tid >> 5;
        const int dim = heads * 704;
        BcDeltaInput* out = dst + (int64_t)local * heads + h;
        if (tid == 176) {
            const __nv_bfloat16* row = db + (int64_t)t * heads * 4;
            const __nv_bfloat16* beta = row + heads + 3 * h;
            float g = -expf(a_log[h]) * bc_softplus_f32(__bfloat162float(row[h]) + bias[h]);
            if (g < floor) g = floor;
            out->gates = make_float4(expf(g), bc_sigmoid_f32(__bfloat162float(beta[0])),
                                    bc_sigmoid_f32(__bfloat162float(beta[1])),
                                    bc_sigmoid_f32(__bfloat162float(beta[2])));
        }
        if (tid >= 176) return;
        const int c = (warp == 0 ? h * 128 + lane * 4 :
                       warp < 4 ? heads * 128 + h * 384 + (tid - 32) * 4 :
                                  heads * 512 + h * 192 + (tid - 128) * 4);

        uint2 window[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src = t - 3 + j;
            const __nv_bfloat16* r = src < 0 ? state + (src + 3) * dim : qkv + (int64_t)src * stride;
            window[j] = *reinterpret_cast<const uint2*>(r + c);
        }
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 wc = *reinterpret_cast<const uint2*>(weights + (c + j) * 4);
            const auto* w = reinterpret_cast<const __nv_bfloat16*>(&wc);
            float s0 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&window[0])[j]);
            float s1 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&window[1])[j]);
            float s2 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&window[2])[j]);
            float x  = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&window[3])[j]);
            float a = fmaf(s0, __bfloat162float(w[0]), fmaf(s1, __bfloat162float(w[1]),
                      fmaf(s2, __bfloat162float(w[2]), x * __bfloat162float(w[3]))));
            v[j] = __bfloat162float(__float2bfloat16_rn(bc_silu_f32(a)));
        }
        if (warp < 4) {
            float sq = bc_warp_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
            float scale = rsqrtf(sq + 1e-6f);
            if (!warp) scale *= 0.08838834764831845f;
            float* base = !warp ? out->q : out->k[warp-1];
            reinterpret_cast<float4*>(base)[lane] =
                make_float4(v[0]*scale, v[1]*scale, v[2]*scale, v[3]*scale);
        } else {
            int col = (tid - 128) * 4;
            *reinterpret_cast<float4*>(out->v[col / 64] + col % 64) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
};

__global__ void bc_gdp_prepare_kernel(BcDeltaSource src, BcDeltaInput* dst) {
    src.prepare(dst, 0, blockIdx.x, blockIdx.y, threadIdx.x);
}

__global__ void bc_gdp_roll_kernel(const __nv_bfloat16* __restrict__ qkv,
                                    __nv_bfloat16* __restrict__ state,
                                    int dim, int stride) {
    int c = threadIdx.x + blockDim.x * blockIdx.x;
    int row = blockIdx.y;
    if (c < dim) state[row * dim + c] = __float2bfloat16_rn(__bfloat162float(qkv[row * stride + c]));
}

// One sorted entry per retained interior checkpoint. The two pointers
// address layer zero of their slot. The same list serves all GDP layers.
struct BcGdpCut {
    int64_t end;
    __nv_bfloat16* conv;
    float* ssm;
};
static_assert(sizeof(BcGdpCut) == 3 * sizeof(int64_t));

// Copy the last three *raw* convolution inputs before rolling the active
// history. A checkpoint at input 1 or 2 needs rows from the prior chunk.
__global__ void bc_capture_convs(const __nv_bfloat16* qkv, const __nv_bfloat16* history,
                                 const BcGdpCut* cuts, int layer, int dim, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * dim) return;
    const BcGdpCut& cut = cuts[blockIdx.y];
    int t = (int)cut.end - 3 + i / dim;
    auto* row = t < 0 ? history + (t + 3) * dim : qkv + (int64_t)t * stride;
    cut.conv[layer * 3 * dim + i] = __float2bfloat16_rn(__bfloat162float(row[i % dim]));
}

// Two independent state rows per warp. Each lane holds the two original
// four-element fragments 16 lanes apart. Add those partial dot products
// before the remaining XOR steps, exactly as in the 32-lane reduction.
__device__ __forceinline__ float bc_gdp_dot(const float4 (&s)[2], const float4 (&x)[2]) {
    float pair[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float4 a = s[j], b = x[j];
        pair[j] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
    }
    float sum = pair[0] + pair[1];
    #pragma unroll
    for (int off = 8; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    return sum;
}

static constexpr int BC_SCAN_WARPS = 2;
static_assert(32 % BC_SCAN_WARPS == 0 && 6 % BC_SCAN_WARPS == 0);

template<bool CAPTURE>
__global__ void bc_gdp_scan_kernel(
    const BcDeltaInput* __restrict__ in, float* __restrict__ ssm,
    __nv_bfloat16* __restrict__ out, int m, int heads,
    const BcGdpCut* __restrict__ cuts, int count, int layer, int begin,
    BcDeltaSource src, BcDeltaInput* next_tile
) {
    // The two ranges of blocks are independent. Neither relies on
    // launch order. The next kernel observes both completed writes.
    constexpr int SCANS = 32 / BC_SCAN_WARPS, PARTS = 6 / BC_SCAN_WARPS;
    const int h = blockIdx.x;
    if (blockIdx.y >= SCANS) {
        int part = blockIdx.y - SCANS;
        int tid = (part % PARTS) * (BC_SCAN_WARPS * 32) + threadIdx.x;
        src.prepare(next_tile, begin + m, part / PARTS, h, tid);
        return;
    }
    const int lane = threadIdx.x & 15, row = blockIdx.y * (2 * BC_SCAN_WARPS) + (threadIdx.x >> 4);
    auto* state = reinterpret_cast<float4*>(ssm + (h * 64 + row) * 128);
    float4 s[2] = {state[lane], state[lane + 16]};
    int next = 0;
    if (CAPTURE) while (next < count && cuts[next].end <= begin) ++next;
    int boundary = CAPTURE && next < count ? (int)cuts[next].end - begin : m + 1;
    // Each step depends on the preceding state. The next input does
    // not, so fetch it before starting the current warp reductions.
    struct Parts { float4 gate, query[2], keys[3][2]; float value[3]; };
    auto load = [&](int t) {
        const BcDeltaInput& d = in[(int64_t)t * heads + h];
        Parts p;
        p.gate = d.gates;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            p.query[j] = reinterpret_cast<const float4*>(d.q)[lane + 16 * j];
            #pragma unroll
            for (int u = 0; u < 3; ++u)
                p.keys[u][j] = reinterpret_cast<const float4*>(d.k[u])[lane + 16 * j];
        }
        #pragma unroll
        for (int u = 0; u < 3; ++u) p.value[u] = d.v[u][row];
        return p;
    };
    Parts ahead = load(0);
    #pragma unroll 1
    for (int t = 0; t < m; ++t) {
        Parts p = ahead;
        if (t + 1 < m) ahead = load(t + 1);
        const float4 gate = p.gate;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto& a = s[j];
            a.x *= gate.x; a.y *= gate.x; a.z *= gate.x; a.w *= gate.x;
        }
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            float beta = u == 0 ? gate.y : (u == 1 ? gate.z : gate.w);
            float delta = (p.value[u] - bc_gdp_dot(s, p.keys[u])) * beta;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto& a = s[j];
                float4 k = p.keys[u][j];
                a.x = fmaf(delta, k.x, a.x); a.y = fmaf(delta, k.y, a.y);
                a.z = fmaf(delta, k.z, a.z); a.w = fmaf(delta, k.w, a.w);
            }
        }
        float y = bc_gdp_dot(s, p.query);
        if (!lane) out[((int64_t)t * heads + h) * 64 + row] = __float2bfloat16_rn(y);
        if (CAPTURE && t + 1 == boundary) {
            int offset = ((layer * heads + h) * 64 + row) * 32 + lane;
            auto* dst = reinterpret_cast<float4*>(cuts[next].ssm) + offset;
            dst[0] = s[0];
            dst[16] = s[1];
            ++next;
            boundary = next < count ? (int)cuts[next].end - begin : m + 1;
        }
    }
    state[lane] = s[0];
    state[lane + 16] = s[1];
}

extern "C" int32_t bc_gdp_prefill_cuts(
    uint64_t qkv, uint64_t conv_w, uint64_t conv_state, uint64_t db,
    uint64_t a_log, uint64_t bias, uint64_t ssm, uint64_t out, uint64_t scratch,
    uint64_t bytes, int m, int heads, int stride, float lower,
    uint64_t checkpoints, int count, int layer
) {
    if (count < 0 || count >= m || (count && (!checkpoints || layer < 0))) return -1;
    if (m < 3 || heads < 1 || stride < heads * 704 || stride % 4 ||
        (size_t)m * heads * sizeof(BcDeltaInput) > bytes) return -1;
    auto st = bc_get_stream();
    const int dim = heads * 704;
    auto* input = (const __nv_bfloat16*)qkv;
    auto* history = (__nv_bfloat16*)conv_state;
    auto* tmp = (BcDeltaInput*)scratch;
    const auto* cuts = (const BcGdpCut*)checkpoints;
    if (count) {
        bc_capture_convs<<<dim3((3 * dim + 255) / 256, count), 256, 0, st>>>(
            input, history, cuts, layer, dim, stride);
    }
    const BcDeltaSource src{input, (const __nv_bfloat16*)conv_w, history,
                            (const __nv_bfloat16*)db, (const float*)a_log,
                            (const float*)bias, heads, stride, lower};
    constexpr int TILE = 256;
    // Alternate two disjoint tiles inside the existing m-row scratch.
    // A partial second tile needs only m - TILE rows. Do not form its
    // pointer when the entire request fits in the first tile.
    bc_gdp_prepare_kernel<<<dim3(min(m, TILE), heads), 192, 0, st>>>(src, tmp);
    auto* current = tmp;
    for (int begin = 0; begin < m; begin += TILE) {
        int rows = min(TILE, m - begin);
        int next_rows = min(TILE, m - begin - rows);
        auto* next_tile = (next_rows && current == tmp) ? tmp + TILE * heads : tmp;
        dim3 blocks(heads, 32 / BC_SCAN_WARPS + next_rows * (6 / BC_SCAN_WARPS));
        auto scan = [&](auto capture) {
            bc_gdp_scan_kernel<decltype(capture)::value><<<blocks, 32 * BC_SCAN_WARPS, 0, st>>>(
                current, (float*)ssm, (__nv_bfloat16*)out + (int64_t)begin * heads * 64,
                rows, heads, cuts, count, layer, begin, src, next_tile);
        };
        if (count) scan(std::true_type{});
        else scan(std::false_type{});
        current = next_tile;
    }
    bc_gdp_roll_kernel<<<dim3((dim + 255) / 256, 3), 256, 0, st>>>(
        input + (int64_t)(m - 3) * stride, history, dim, stride);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int32_t bc_gdp_prefill(
    uint64_t qkv, uint64_t conv_w, uint64_t conv_state, uint64_t db,
    uint64_t a_log, uint64_t bias, uint64_t ssm, uint64_t out, uint64_t scratch,
    uint64_t bytes, int m, int heads, int stride, float lower
) {
    return bc_gdp_prefill_cuts(qkv, conv_w, conv_state, db, a_log, bias, ssm, out,
                               scratch, bytes, m, heads, stride, lower, 0, 0, 0);
}

extern "C" {

int32_t bc_gdp_conv1d_silu(
    uint64_t d_qkv_bf16, uint64_t d_conv_w_bf16, uint64_t d_conv_state_bf16,
    int32_t m, int32_t conv_dim, int32_t row_stride
) {
    int blocks = (conv_dim + 255) / 256;
    bc_gdp_conv1d_silu_kernel<<<blocks, 256, 0, bc_get_stream()>>>(
        (__nv_bfloat16*)d_qkv_bf16,
        (const __nv_bfloat16*)d_conv_w_bf16,
        (__nv_bfloat16*)d_conv_state_bf16,
        m, conv_dim, row_stride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_gdp_delta_rule(
    uint64_t d_qkv_bf16, uint64_t d_decay_beta_bf16,
    uint64_t d_a_log_f32, uint64_t d_dt_bias_f32,
    uint64_t d_ssm_state_f32, uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t qkv_row_stride, int32_t db_row_stride, float lower_bound
) {
    dim3 grid(n_heads, 16); // 16 * 4 warps = 64 v_rows per head
    bc_gdp_delta_rule_kernel<<<grid, 128, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_qkv_bf16,
        (const __nv_bfloat16*)d_decay_beta_bf16,
        (const float*)d_a_log_f32,
        (const float*)d_dt_bias_f32,
        (float*)d_ssm_state_f32,
        (__nv_bfloat16*)d_out_bf16,
        m, n_heads, qkv_row_stride, db_row_stride, lower_bound);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_rmsnorm_gated(
    uint64_t d_x_bf16, uint64_t d_gate_bf16, uint64_t d_w_bf16, uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t head_v_dim, int32_t gate_offset, int32_t gate_row_stride, float eps
) {
    int total_groups = m * n_heads;
    int blocks = (total_groups + 3) / 4;
    bc_rmsnorm_gated_kernel<<<blocks, 128, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_x_bf16,
        (const __nv_bfloat16*)d_gate_bf16,
        (const __nv_bfloat16*)d_w_bf16,
        (__nv_bfloat16*)d_out_bf16,
        m, n_heads, head_v_dim, gate_offset, gate_row_stride, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_gdp_conv1d_silu_snap(
    uint64_t d_qkv_bf16, uint64_t d_conv_w_bf16, uint64_t d_conv_state_bf16, uint64_t d_conv_snap_bf16,
    int32_t m, int32_t conv_dim, int32_t row_stride
) {
    int blocks = (conv_dim + 255) / 256;
    bc_gdp_conv1d_silu_snap_kernel<false><<<blocks, 256, 0, bc_get_stream()>>>(
        (__nv_bfloat16*)d_qkv_bf16,
        (const __nv_bfloat16*)d_conv_w_bf16,
        (__nv_bfloat16*)d_conv_state_bf16,
        (__nv_bfloat16*)d_conv_snap_bf16,
        m, conv_dim, row_stride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_gdp_delta_rule_snap(
    uint64_t d_qkv_bf16, uint64_t d_decay_beta_bf16,
    uint64_t d_a_log_f32, uint64_t d_dt_bias_f32,
    uint64_t d_ssm_state_f32, uint64_t d_ssm_snap_f32, uint64_t d_out_bf16,
    int32_t m, int32_t n_heads, int32_t qkv_row_stride, int32_t db_row_stride, float lower_bound
) {
    dim3 grid(n_heads, 16);
    bc_gdp_delta_rule_snap_kernel<false><<<grid, 128, 0, bc_get_stream()>>>(
        (const __nv_bfloat16*)d_qkv_bf16,
        (const __nv_bfloat16*)d_decay_beta_bf16,
        (const float*)d_a_log_f32,
        (const float*)d_dt_bias_f32,
        (float*)d_ssm_state_f32,
        (float*)d_ssm_snap_f32,
        (__nv_bfloat16*)d_out_bf16,
        m, n_heads, qkv_row_stride, db_row_stride, lower_bound);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}


int32_t bc_gdp_siblings(
    uint64_t qkv, uint64_t weights, uint64_t conv, uint64_t conv_snap,
    uint64_t db, uint64_t a, uint64_t bias,
    uint64_t ssm, uint64_t ssm_snap, uint64_t out,
    int rows, int heads, int stride, float lower
) {
    if ((rows != 3 && rows != 4) || heads < 1 || stride < 704 * heads ||
        !qkv || !weights || !conv || !conv_snap || !db || !a || !bias || !ssm || !ssm_snap || !out)
        return -1;
    int dim = heads * 704;
    cudaStream_t stream = bc_get_stream();
    bc_gdp_conv1d_silu_snap_kernel<true><<<(dim + 255) / 256, 256, 0, stream>>>(
        (__nv_bfloat16*)qkv, (const __nv_bfloat16*)weights, (__nv_bfloat16*)conv,
        (__nv_bfloat16*)conv_snap, rows, dim, stride);
    if (cudaGetLastError() != cudaSuccess) return -1;
    bc_gdp_delta_rule_snap_kernel<true><<<dim3(heads, 16), 128, 0, stream>>>(
        (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)db, (const float*)a, (const float*)bias,
        (float*)ssm, (float*)ssm_snap, (__nv_bfloat16*)out, rows, heads, stride, heads * 4, lower);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"

// Keep the complete projection and hidden row so that an edit can stop
// anywhere inside a saved question. The marker occupies the next row.
template<bool Restore>
__global__ void bc_tail_rows(uint32_t* saved, uint32_t* qkv, uint32_t* db, int stride, int pitch) {
    constexpr int width = 7040/2, gates = 40/2;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= width + gates) return;
    uint32_t* live = col < width ? qkv + row * stride + col : db + row * gates + col - width;
    if constexpr (Restore) *live = saved[row * pitch + col];
    else saved[row * pitch + col] = *live;
}

extern "C" int32_t bc_tail_inputs(uint64_t archive, uint64_t qkv, uint64_t db, int32_t n,
                                   int32_t stride, int32_t pitch, int32_t restore) {
    if (!archive || !qkv || !db || (archive | qkv | db) % 4 || stride < 7040 ||
        stride % 2 || pitch < 7080*2 || pitch % 4 || n < 1) return -1;
    dim3 grid(((7040 + 40) / 2 + 255) / 256, n);
    auto run = [&](auto kernel) {
        kernel<<<grid, 256, 0, bc_get_stream()>>>((uint32_t*)archive, (uint32_t*)qkv, (uint32_t*)db,
                                                 stride/2, pitch/4);
    };
    if (restore) run(bc_tail_rows<true>);
    else run(bc_tail_rows<false>);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Lossless BF16 storage. A warp keeps 256 sign/mantissa bytes, 128
// exponent-code bytes and 48 bytes for a base and exceptional exponents.
// Codes 0 and 15 mean zero exponent and literal exponent respectively.
// An outlier-heavy block declines this format for the entire record.
static constexpr unsigned BC_RETRY_BLOCK = 432;
static constexpr unsigned BC_RETRY_LITERALS = 385;
static_assert(BC_RETRY_BLOCK % 8 == 0);

extern "C" uint64_t bc_retry_size(uint64_t bytes) {
    if ((bytes & 1) || bytes > UINT32_MAX) return 0;
    return ((bytes + 511) / 512) * BC_RETRY_BLOCK;
}

template<bool Read>
__global__ void bc_retry_blocks(uint16_t* raw, uint8_t* packed, unsigned* overflow, unsigned count) {
    unsigned tile = blockIdx.x * (blockDim.x/32) + threadIdx.x/32;
    unsigned lane = threadIdx.x & 31;
    if (tile * 256 >= count) return;
    auto* dest = packed + tile * BC_RETRY_BLOCK;
    unsigned off = tile * 256 + lane * 8;
    uint64_t signs = 0;
    unsigned codes = 0;
    unsigned base = 0, escapes = 0;
    unsigned exp[8];
    if constexpr (!Read) {
        int sum = 0, valid = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned x = off+j < count ? raw[off + j] : 0;
            signs |= uint64_t((x & 127) | ((x >> 8) & 128)) << (8*j);
            exp[j] = (x >> 7) & 255;
            sum += exp[j];
            valid += exp[j] != 0;
        }
        sum = __reduce_add_sync(0xffffffff, sum);
        valid = __reduce_add_sync(0xffffffff, valid);
        // A block may straddle channels at different scales. Reserve
        // five codes below the mean and eight above it, with literals
        // on either side. This choice only affects whether a record fits.
        base = min(242, max(1, sum / max(1, valid) - 5));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned e = exp[j];
            unsigned id = e == 0 ? 0 : e - base < 14 ? e - base + 1 : 15;
            codes |= id << (j*4);
            escapes += id == 15;
        }
    } else {
        signs = reinterpret_cast<const uint64_t*>(dest)[lane];
        codes = reinterpret_cast<const unsigned*>(dest + 256)[lane];
        base = dest[384];
        #pragma unroll
        for (int j = 0; j < 8; ++j) escapes += ((codes >> (4*j)) & 15) == 15;
    }
    unsigned upto = escapes;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        unsigned u = __shfl_up_sync(0xffffffff, upto, d);
        if (lane >= d) upto += u;
    }
    if (__shfl_sync(0xffffffff, upto, 31) > BC_RETRY_BLOCK - BC_RETRY_LITERALS) {
        if (!lane) atomicExch(overflow, 0x3f80u);  // 1.0 BF16, then 0.0
        return;
    }
    unsigned at = BC_RETRY_LITERALS + upto - escapes;
    if constexpr (!Read) {
        reinterpret_cast<uint64_t*>(dest)[lane] = signs;
        reinterpret_cast<unsigned*>(dest + 256)[lane] = codes;
        if (!lane) dest[384] = base;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned id = (codes >> (4*j)) & 15;
        if constexpr (Read) {
            unsigned e = !id ? 0 : id == 15 ? dest[at++] : base + id - 1;
            unsigned x = (signs >> (j*8)) & 255;
            if (off+j < count) raw[off + j] = (x & 127) | ((x & 128) << 8) | (e << 7);
        } else if (id == 15) {
            dest[at++] = exp[j];
        }
    }
}

extern "C" int32_t bc_retry_code(uint64_t raw, uint64_t packed, uint64_t bytes, uint64_t overflow, int32_t read) {
    if (!raw || !packed || !overflow || !bc_retry_size(bytes) ||
        raw % 2 || packed % 8 || overflow % 4) return -1;
    auto st = bc_get_stream();
    if (cudaMemsetAsync((void*)overflow, 0, 8, st) != cudaSuccess) return -1;
    auto run = [&](auto kernel) {
        kernel<<<(bytes + 4095)/4096, 256, 0, st>>>((uint16_t*)raw, (uint8_t*)packed, (unsigned*)overflow, bytes/2);
    };
    if (read) run(bc_retry_blocks<true>);
    else run(bc_retry_blocks<false>);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
