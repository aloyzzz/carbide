// ============================================================================
// File: src/kernels/cpu/cpu_kernels.cpp
// Exact-layout portable C++20 reference backend for all Arc Pro B60 VNNI-2 /
// VNNI-4 quantized formats (Q4_K_G32, W4_G128, Q6_K, Q8_0, W4A8) and Qwen
// fused operators (RMSNorm, QK-Norm+RoPE+PagedKV, GQA FlashDecoding, MoE,
// Qwen4 Hyper-Connections, GDN, QSA).
//
// Serves as both:
//   1. Portable build/test backend on macOS/Linux without an Arc Pro B60 GPU.
//   2. Built-in FP32/reference verification oracle on B60 (intel/llvm#21741).
// ============================================================================

#ifndef CARBIDE_USE_SYCL

#include "carbide/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace carbide::kernels {

namespace {

// Exact VNNI-2 factored group dequantization for W4_B60_VNNI2_G32 & G128
void w4_vnni2_linear_cpu(
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    const int N       = W.N;
    const int K       = W.K;
    const int G       = W.group_size;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const int g_tiles = K / G;
    const int tiles_per_g = G / 16;

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = A + static_cast<size_t>(m) * K;
        half_t*       y_row = C_out + static_cast<size_t>(m) * N;
        const half_t* r_row = Residual ? (Residual + static_cast<size_t>(m) * N) : nullptr;

        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc_total[16] = {};

            for (int g = 0; g < g_tiles; ++g) {
                const half_t* sc_ptr  = W.scales + (static_cast<size_t>(nt) * g_tiles + g) * 16;
                const half_t* szp_ptr = W.szps   + (static_cast<size_t>(nt) * g_tiles + g) * 16;

                float acc_q[16] = {};
                float x_sum = 0.0f;

                for (int kt_in_g = 0; kt_in_g < tiles_per_g; ++kt_in_g) {
                    const int kt = g * tiles_per_g + kt_in_g;
                    const int k_off = kt * 16;
                    float x_vec[16];
                    for (int i = 0; i < 16; ++i) {
                        x_vec[i] = x_row[k_off + i].to_float();
                        x_sum += x_vec[i];
                    }

                    const uint8_t* raw = W.data + (static_cast<size_t>(nt) * k_tiles + kt) * 128;
                    for (int d = 0; d < 8; ++d) {
                        const float x_even = x_vec[2 * d];
                        const float x_odd  = x_vec[2 * d + 1];
                        const uint8_t* slice = raw + d * 16;
                        for (int lane = 0; lane < 16; ++lane) {
                            acc_q[lane] += x_even * static_cast<float>(slice[lane] & 0x0F);
                            acc_q[lane] += x_odd  * static_cast<float>(slice[lane] >> 4);
                        }
                    }
                }

                // Factored group dequantization: exact match to ESIMD kernel
                for (int lane = 0; lane < 16; ++lane) {
                    acc_total[lane] += acc_q[lane] * sc_ptr[lane].to_float()
                                     + x_sum * szp_ptr[lane].to_float();
                }
            }

            for (int lane = 0; lane < 16; ++lane) {
                int col = nt * 16 + lane;
                float val = acc_total[lane];
                if (W.bias) val += W.bias[col].to_float();
                if (r_row)  val += r_row[col].to_float();
                y_row[col] = half_t::from_float(val);
            }
        }
    }
}

// Exact lossless Q6_K VNNI-2 linear (4b-lo + 2b-hi planes, G=16)
void q6_k_vnni2_linear_cpu(
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    const int N       = W.N;
    const int K       = W.K;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = A + static_cast<size_t>(m) * K;
        half_t*       y_row = C_out + static_cast<size_t>(m) * N;
        const half_t* r_row = Residual ? (Residual + static_cast<size_t>(m) * N) : nullptr;

        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc_total[16] = {};

            for (int kt = 0; kt < k_tiles; ++kt) {
                const half_t* sc_ptr  = W.scales  + (static_cast<size_t>(nt) * k_tiles + kt) * 16;
                const uint8_t* raw_lo = W.data    + (static_cast<size_t>(nt) * k_tiles + kt) * 128;
                const uint8_t* raw_hi = W.data_hi + (static_cast<size_t>(nt) * k_tiles + kt) * 64;

                float x_vec[16];
                float x_sum = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    x_vec[i] = x_row[kt * 16 + i].to_float();
                    x_sum += x_vec[i];
                }

                float acc_q[16] = {};
                for (int q_slice = 0; q_slice < 4; ++q_slice) {
                    const uint8_t* hi_byte = raw_hi + q_slice * 16;
                    const uint8_t* lo0     = raw_lo + (2 * q_slice + 0) * 16;
                    const uint8_t* lo1     = raw_lo + (2 * q_slice + 1) * 16;

                    for (int lane = 0; lane < 16; ++lane) {
                        uint8_t hb = hi_byte[lane];
                        uint8_t u0 = (lo0[lane] & 0x0F) | ((hb & 0x03) << 4);
                        uint8_t u1 = (lo0[lane] >> 4)   | (((hb >> 2) & 0x03) << 4);
                        uint8_t u2 = (lo1[lane] & 0x0F) | (((hb >> 4) & 0x03) << 4);
                        uint8_t u3 = (lo1[lane] >> 4)   | (((hb >> 6) & 0x03) << 4);

                        acc_q[lane] += x_vec[4 * q_slice + 0] * static_cast<float>(u0);
                        acc_q[lane] += x_vec[4 * q_slice + 1] * static_cast<float>(u1);
                        acc_q[lane] += x_vec[4 * q_slice + 2] * static_cast<float>(u2);
                        acc_q[lane] += x_vec[4 * q_slice + 3] * static_cast<float>(u3);
                    }
                }

                for (int lane = 0; lane < 16; ++lane) {
                    acc_total[lane] += (acc_q[lane] - 32.0f * x_sum) * sc_ptr[lane].to_float();
                }
            }

            for (int lane = 0; lane < 16; ++lane) {
                int col = nt * 16 + lane;
                float val = acc_total[lane];
                if (W.bias) val += W.bias[col].to_float();
                if (r_row)  val += r_row[col].to_float();
                y_row[col] = half_t::from_float(val);
            }
        }
    }
}

// Exact lossless Q8_0 VNNI-2 linear (G=32)
void q8_0_vnni2_linear_cpu(
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    const int N       = W.N;
    const int K       = W.K;
    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const int g_tiles = K / 32;
    const auto* W_i8  = reinterpret_cast<const int8_t*>(W.data);

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = A + static_cast<size_t>(m) * K;
        half_t*       y_row = C_out + static_cast<size_t>(m) * N;
        const half_t* r_row = Residual ? (Residual + static_cast<size_t>(m) * N) : nullptr;

        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc_total[16] = {};
            for (int g = 0; g < g_tiles; ++g) {
                const half_t* sc_ptr = W.scales + (static_cast<size_t>(nt) * g_tiles + g) * 16;
                float acc_q[16] = {};
                for (int sub = 0; sub < 2; ++sub) {
                    int kt = g * 2 + sub;
                    const int8_t* tile_ptr = W_i8 + (static_cast<size_t>(nt) * k_tiles + kt) * 256;
                    for (int k_in = 0; k_in < 16; ++k_in) {
                        float xv = x_row[kt * 16 + k_in].to_float();
                        const int8_t* w_row = tile_ptr + k_in * 16;
                        for (int lane = 0; lane < 16; ++lane) {
                            acc_q[lane] += xv * static_cast<float>(w_row[lane]);
                        }
                    }
                }
                for (int lane = 0; lane < 16; ++lane) {
                    acc_total[lane] += acc_q[lane] * sc_ptr[lane].to_float();
                }
            }
            for (int lane = 0; lane < 16; ++lane) {
                int col = nt * 16 + lane;
                float val = acc_total[lane];
                if (W.bias) val += W.bias[col].to_float();
                if (r_row)  val += r_row[col].to_float();
                y_row[col] = half_t::from_float(val);
            }
        }
    }
}

// Exact W4A8 VNNI-4 s8 DPAS reference
void w4a8_vnni4_linear_cpu(
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    const int N       = W.N;
    const int K       = W.K;
    const int G       = W.group_size;
    const int n_tiles = N / 16;
    const int k_tiles = K / 32;
    const int g_tiles = K / G;
    const int tiles_per_g = G / 32;

    std::vector<int8_t> a_i8(K);

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = A + static_cast<size_t>(m) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(x_row[k].to_float()));
        float a_sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_a = 1.0f / a_sc;
        for (int k = 0; k < K; ++k) {
            a_i8[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(x_row[k].to_float() * inv_a)), -127, 127));
        }

        half_t*       y_row = C_out + static_cast<size_t>(m) * N;
        const half_t* r_row = Residual ? (Residual + static_cast<size_t>(m) * N) : nullptr;

        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc_f32[16] = {};
            for (int g = 0; g < g_tiles; ++g) {
                const half_t* sc_ptr = W.scales + (static_cast<size_t>(nt) * g_tiles + g) * 16;
                int32_t acc_i32[16] = {};

                for (int kt_in_g = 0; kt_in_g < tiles_per_g; ++kt_in_g) {
                    int kt = g * tiles_per_g + kt_in_g;
                    const uint8_t* raw = W.data + (static_cast<size_t>(nt) * k_tiles + kt) * 256;
                    for (int d_slice = 0; d_slice < 8; ++d_slice) {
                        for (int lane = 0; lane < 16; ++lane) {
                            uint8_t b0 = raw[(d_slice * 16 + lane) * 2 + 0];
                            uint8_t b1 = raw[(d_slice * 16 + lane) * 2 + 1];
                            auto sext4 = [](uint8_t nib) -> int8_t {
                                int8_t v = static_cast<int8_t>(nib & 0x0F);
                                return (v & 0x08) ? static_cast<int8_t>(v | 0xF0) : v;
                            };
                            int8_t w0 = sext4(b0 & 0x0F);
                            int8_t w1 = sext4(b0 >> 4);
                            int8_t w2 = sext4(b1 & 0x0F);
                            int8_t w3 = sext4(b1 >> 4);
                            int k_base = kt * 32 + d_slice * 4;
                            acc_i32[lane] += static_cast<int32_t>(a_i8[k_base + 0]) * w0
                                           + static_cast<int32_t>(a_i8[k_base + 1]) * w1
                                           + static_cast<int32_t>(a_i8[k_base + 2]) * w2
                                           + static_cast<int32_t>(a_i8[k_base + 3]) * w3;
                        }
                    }
                }
                for (int lane = 0; lane < 16; ++lane) {
                    acc_f32[lane] += static_cast<float>(acc_i32[lane]) * (a_sc * sc_ptr[lane].to_float());
                }
            }
            for (int lane = 0; lane < 16; ++lane) {
                int col = nt * 16 + lane;
                float val = acc_f32[lane];
                if (W.bias) val += W.bias[col].to_float();
                if (r_row)  val += r_row[col].to_float();
                y_row[col] = half_t::from_float(val);
            }
        }
    }
}

} // namespace

void linear_forward(
    ExecContext& /*ctx*/,
    const half_t* A,
    const PackedWeightMatrix& W,
    const half_t* Residual,
    half_t* C_out,
    int M) {

    switch (W.format) {
        case QuantFormat::W4_B60_VNNI2_G32:
        case QuantFormat::W4_B60_VNNI2_G128:
            w4_vnni2_linear_cpu(A, W, Residual, C_out, M);
            return;
        case QuantFormat::Q6_K_B60_VNNI2:
            q6_k_vnni2_linear_cpu(A, W, Residual, C_out, M);
            return;
        case QuantFormat::Q8_0_B60_VNNI2:
            q8_0_vnni2_linear_cpu(A, W, Residual, C_out, M);
            return;
        case QuantFormat::W4A8_B60_VNNI4_G32:
        case QuantFormat::W4A8_B60_VNNI4_G128:
            w4a8_vnni4_linear_cpu(A, W, Residual, C_out, M);
            return;
        case QuantFormat::F16: {
            const auto* W_h = reinterpret_cast<const half_t*>(W.data);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < W.N; ++n) {
                    float acc = 0.0f;
                    for (int k = 0; k < W.K; ++k) {
                        acc += A[m * W.K + k].to_float() * W_h[static_cast<size_t>(n) * W.K + k].to_float();
                    }
                    if (W.bias) acc += W.bias[n].to_float();
                    if (Residual) acc += Residual[m * W.N + n].to_float();
                    C_out[m * W.N + n] = half_t::from_float(acc);
                }
            }
            return;
        }
        default:
            break;
    }
}

void fused_swiglu_forward(
    ExecContext& /*ctx*/,
    const half_t* X,
    const PackedWeightMatrix& W_gu,
    half_t* Y_out,
    int M) {

    const int N_ff    = W_gu.N;
    const int K       = W_gu.K;
    const int G       = W_gu.group_size;
    const int n_tiles = N_ff / 16;
    const int k_tiles = K / 16;
    const int g_tiles = K / G;
    const int tiles_per_g = G / 16;

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = X + static_cast<size_t>(m) * K;
        half_t*       y_row = Y_out + static_cast<size_t>(m) * N_ff;

        for (int nt = 0; nt < n_tiles; ++nt) {
            float acc_gate[16] = {};
            float acc_up[16]   = {};

            for (int g = 0; g < g_tiles; ++g) {
                const size_t meta_off = (static_cast<size_t>(nt) * g_tiles + g) * 32;
                const half_t* sc_g  = W_gu.scales + meta_off;
                const half_t* sc_u  = W_gu.scales + meta_off + 16;
                const half_t* szp_g = W_gu.szps   + meta_off;
                const half_t* szp_u = W_gu.szps   + meta_off + 16;

                float acc_qg[16] = {};
                float acc_qu[16] = {};
                float x_sum = 0.0f;

                for (int kt_in_g = 0; kt_in_g < tiles_per_g; ++kt_in_g) {
                    int kt = g * tiles_per_g + kt_in_g;
                    float x_vec[16];
                    for (int i = 0; i < 16; ++i) {
                        x_vec[i] = x_row[kt * 16 + i].to_float();
                        x_sum += x_vec[i];
                    }

                    const uint8_t* raw_g = W_gu.data + (static_cast<size_t>(nt) * k_tiles + kt) * 256;
                    const uint8_t* raw_u = raw_g + 128;

                    for (int d = 0; d < 8; ++d) {
                        float x_even = x_vec[2 * d];
                        float x_odd  = x_vec[2 * d + 1];
                        const uint8_t* pg = raw_g + d * 16;
                        const uint8_t* pu = raw_u + d * 16;
                        for (int lane = 0; lane < 16; ++lane) {
                            acc_qg[lane] += x_even * static_cast<float>(pg[lane] & 0x0F);
                            acc_qg[lane] += x_odd  * static_cast<float>(pg[lane] >> 4);
                            acc_qu[lane] += x_even * static_cast<float>(pu[lane] & 0x0F);
                            acc_qu[lane] += x_odd  * static_cast<float>(pu[lane] >> 4);
                        }
                    }
                }

                for (int lane = 0; lane < 16; ++lane) {
                    acc_gate[lane] += acc_qg[lane] * sc_g[lane].to_float() + x_sum * szp_g[lane].to_float();
                    acc_up[lane]   += acc_qu[lane] * sc_u[lane].to_float() + x_sum * szp_u[lane].to_float();
                }
            }

            for (int lane = 0; lane < 16; ++lane) {
                float silu_g = acc_gate[lane] / (1.0f + std::exp(-acc_gate[lane]));
                y_row[nt * 16 + lane] = half_t::from_float(silu_g * acc_up[lane]);
            }
        }
    }
}

void fused_rmsnorm(
    ExecContext& /*ctx*/,
    const half_t* X,
    const half_t* Weight,
    half_t* Y_out,
    int8_t* Y_i8_out,
    float*  Y_scale_out,
    int M, int H, float eps, bool zero_centered) {

    for (int m = 0; m < M; ++m) {
        const half_t* x_row = X + static_cast<size_t>(m) * H;
        half_t*       y_row = Y_out + static_cast<size_t>(m) * H;
        float sum_sq = 0.0f;
        for (int k = 0; k < H; ++k) {
            float v = x_row[k].to_float();
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);

        float amax = 0.0f;
        for (int k = 0; k < H; ++k) {
            float w = Weight ? Weight[k].to_float() : 1.0f;
            if (zero_centered) w += 1.0f;
            float y = x_row[k].to_float() * inv_rms * w;
            y_row[k] = half_t::from_float(y);
            amax = std::max(amax, std::fabs(y));
        }

        if (Y_i8_out && Y_scale_out) {
            float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            Y_scale_out[m] = sc;
            int8_t* y_i8 = Y_i8_out + static_cast<size_t>(m) * H;
            for (int k = 0; k < H; ++k) {
                int q = static_cast<int>(std::nearbyint(y_row[k].to_float() * inv_sc));
                y_i8[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    }
}

void fused_qknorm_rope_kv_write(
    ExecContext& /*ctx*/,
    half_t* QKV,
    const half_t* Q_norm_w,
    const half_t* K_norm_w,
    PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    const QwenModelConfig& cfg) {

    const int H_q   = cfg.num_q_heads;
    const int H_kv  = cfg.num_kv_heads;
    const int D     = cfg.head_dim;
    const int q_dim = H_q * D;
    const int k_dim = H_kv * D;
    const int stride = q_dim + 2 * k_dim;
    const int rot_dim = static_cast<int>(D * cfg.partial_rotary_factor);
    const int half_rot = rot_dim / 2;

    auto apply_head_rmsnorm = [&](half_t* vec, const half_t* w) {
        if (!w) return;
        float sum_sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = vec[d].to_float();
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + cfg.rms_norm_eps);
        for (int d = 0; d < D; ++d) {
            float weight = w[d].to_float() + (cfg.zero_centered_norm ? 1.0f : 0.0f);
            vec[d] = half_t::from_float(vec[d].to_float() * inv_rms * weight);
        }
    };

    auto apply_rope = [&](half_t* vec, int pos) {
        float scale_pos = static_cast<float>(pos);
        if (pos >= cfg.yarn_orig_ctx && cfg.yarn_factor > 1.0f) {
            scale_pos /= cfg.yarn_factor;
        }
        for (int i = 0; i < half_rot; ++i) {
            float freq  = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(rot_dim));
            float angle = scale_pos * freq;
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x0 = vec[i].to_float();
            float x1 = vec[i + half_rot].to_float();
            vec[i]            = half_t::from_float(x0 * c - x1 * s);
            vec[i + half_rot] = half_t::from_float(x0 * s + x1 * c);
        }
    };

    for (int m = 0; m < M; ++m) {
        int pos = start_pos + m;
        half_t* row = QKV + static_cast<size_t>(m) * stride;
        half_t* Q   = row;
        half_t* K   = row + q_dim;
        half_t* V   = row + q_dim + k_dim;

        for (int h = 0; h < H_q; ++h) {
            if (cfg.has_qk_norm) apply_head_rmsnorm(Q + h * D, Q_norm_w);
            apply_rope(Q + h * D, pos);
        }
        for (int h = 0; h < H_kv; ++h) {
            if (cfg.has_qk_norm) apply_head_rmsnorm(K + h * D, K_norm_w);
            apply_rope(K + h * D, pos);
        }
        kv_cache.write_token(kv_layer_idx, pos, K, V);
    }
}

void gqa_attention_forward(
    ExecContext& /*ctx*/,
    const half_t* Q,
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int start_pos,
    int M,
    half_t* O_out,
    const QwenModelConfig& cfg) {

    const int H_q     = cfg.num_q_heads;
    const int H_kv    = cfg.num_kv_heads;
    const int D       = cfg.head_dim;
    const int g_ratio = cfg.gqa_ratio();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> k_buf(D);
    std::vector<float> v_buf(D);

    // Group-shared KV streaming: mirrors B60 GQA FlashDecoding
    for (int m = 0; m < M; ++m) {
        const int cur_pos = start_pos + m;
        const int total_kv = cur_pos + 1;
        const half_t* q_row = Q + static_cast<size_t>(m) * H_q * D;
        half_t*       o_row = O_out + static_cast<size_t>(m) * H_q * D;

        for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
            // Online softmax state for all g_ratio query heads sharing this KV head
            std::vector<float> m_stat(g_ratio, -1e30f);
            std::vector<float> l_stat(g_ratio, 0.0f);
            std::vector<float> o_acc(g_ratio * D, 0.0f);

            for (int t = 0; t < total_kv; ++t) {
                // Load K and V ONCE per KV head and reuse across all g_ratio queries
                kv_cache.read_head_k(kv_layer_idx, t, h_kv, k_buf.data());
                kv_cache.read_head_v(kv_layer_idx, t, h_kv, v_buf.data());

                for (int g = 0; g < g_ratio; ++g) {
                    const int h_q = h_kv * g_ratio + g;
                    const half_t* q_vec = q_row + h_q * D;

                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += q_vec[d].to_float() * k_buf[d];
                    float score = dot * inv_sqrt_d;

                    float m_new = std::max(m_stat[g], score);
                    float exp_old = std::exp(m_stat[g] - m_new);
                    float exp_cur = std::exp(score - m_new);
                    float l_new = l_stat[g] * exp_old + exp_cur;

                    float* o_g = o_acc.data() + g * D;
                    for (int d = 0; d < D; ++d) {
                        o_g[d] = o_g[d] * exp_old + exp_cur * v_buf[d];
                    }
                    m_stat[g] = m_new;
                    l_stat[g] = l_new;
                }
            }

            for (int g = 0; g < g_ratio; ++g) {
                const int h_q = h_kv * g_ratio + g;
                half_t* o_dst = o_row + h_q * D;
                const float inv_l = (l_stat[g] > 0.0f) ? (1.0f / l_stat[g]) : 0.0f;
                const float* o_g = o_acc.data() + g * D;
                for (int d = 0; d < D; ++d) {
                    o_dst[d] = half_t::from_float(o_g[d] * inv_l);
                }
            }
        }
    }
}

void moe_router_topk(
    ExecContext& /*ctx*/,
    const half_t* Router_logits,
    int32_t* topk_ids,
    float*   topk_weights,
    int M, int num_experts, int k_top, bool norm_topk_prob) {

    std::vector<float> probs(num_experts);
    std::vector<int32_t> indices(num_experts);

    for (int m = 0; m < M; ++m) {
        const half_t* logits = Router_logits + static_cast<size_t>(m) * num_experts;
        float max_l = logits[0].to_float();
        for (int e = 1; e < num_experts; ++e) max_l = std::max(max_l, logits[e].to_float());

        float sum_e = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(logits[e].to_float() - max_l);
            sum_e += probs[e];
            indices[e] = e;
        }
        float inv_s = 1.0f / sum_e;
        for (int e = 0; e < num_experts; ++e) probs[e] *= inv_s;

        std::partial_sort(indices.begin(), indices.begin() + k_top, indices.end(),
                          [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });

        float top_sum = 0.0f;
        for (int k = 0; k < k_top; ++k) {
            topk_ids[m * k_top + k]     = indices[k];
            topk_weights[m * k_top + k] = probs[indices[k]];
            top_sum += probs[indices[k]];
        }
        if (norm_topk_prob && top_sum > 0.0f) {
            float inv_top = 1.0f / top_sum;
            for (int k = 0; k < k_top; ++k) topk_weights[m * k_top + k] *= inv_top;
        }
    }
}

void qwen4_fused_hyperconn_rmsnorm(
    ExecContext& /*ctx*/,
    const fp8_e4m3fn_t* H_branches,
    const float* alpha_weights,
    const half_t* norm_weight,
    half_t* x_norm_out,
    int M, int H, float eps) {

    for (int m = 0; m < M; ++m) {
        std::vector<float> mixed(H, 0.0f);
        float sum_sq = 0.0f;
        for (int k = 0; k < H; ++k) {
            float v = 0.0f;
            for (int b = 0; b < 4; ++b) {
                v += alpha_weights[b] * H_branches[(static_cast<size_t>(m) * 4 + b) * H + k].to_float();
            }
            mixed[k] = v;
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
        half_t* dst = x_norm_out + static_cast<size_t>(m) * H;
        for (int k = 0; k < H; ++k) {
            float w = 1.0f + (norm_weight ? norm_weight[k].to_float() : 0.0f); // zero-centered RMSNorm
            dst[k] = half_t::from_float(mixed[k] * inv_rms * w);
        }
    }
}

void qwen4_gdn_decode_step(
    ExecContext& /*ctx*/,
    const half_t* q_in,
    const half_t* k_in,
    const half_t* v_in,
    const float*  alpha_decay,
    const float*  beta_update,
    const half_t* z_out_gate,
    float* state_s,
    half_t* o_out,
    int num_v_heads, int head_dim) {

    for (int h = 0; h < num_v_heads; ++h) {
        float* S_head = state_s + static_cast<size_t>(h) * head_dim * head_dim;
        const half_t* qv = q_in + h * head_dim;
        const half_t* kv = k_in + h * head_dim;
        const half_t* vv = v_in + h * head_dim;
        const half_t* zv = z_out_gate + h * head_dim;
        half_t*       ov = o_out + h * head_dim;
        const float alpha = alpha_decay[h];
        const float beta  = beta_update[h];

        for (int r = 0; r < head_dim; ++r) {
            float* s_row = S_head + r * head_dim;
            float sk = 0.0f;
            for (int c = 0; c < head_dim; ++c) sk += s_row[c] * kv[c].to_float();
            float delta = beta * (vv[r].to_float() - sk);

            float out_r = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                s_row[c] = alpha * s_row[c] + delta * kv[c].to_float();
                out_r += s_row[c] * qv[c].to_float();
            }
            float sig_z = 1.0f / (1.0f + std::exp(-zv[r].to_float()));
            ov[r] = half_t::from_float(out_r * sig_z);
        }
    }
}

void qwen4_qsa_indexer_topk(
    ExecContext& /*ctx*/,
    const half_t* idx_q,
    const int8_t* idx_k_blocks,
    const half_t* idx_k_scales,
    int num_blocks,
    int top_k_blocks,
    int32_t* selected_blocks) {

    const int k_select = std::min(num_blocks, top_k_blocks);
    std::vector<std::pair<float, int32_t>> scores(num_blocks);

    for (int b = 0; b < num_blocks; ++b) {
        const int8_t* kb = idx_k_blocks + static_cast<size_t>(b) * 128;
        const float sc = idx_k_scales[b].to_float();
        float max_head_score = -1e30f;
        for (int h = 0; h < 4; ++h) {
            const half_t* qh = idx_q + h * 128;
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += qh[d].to_float() * static_cast<float>(kb[d]);
            max_head_score = std::max(max_head_score, dot * sc);
        }
        scores[b] = {max_head_score, b};
    }

    std::partial_sort(scores.begin(), scores.begin() + k_select, scores.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int i = 0; i < k_select; ++i) {
        selected_blocks[i] = scores[i].second;
    }
}

void embedding_lookup(
    ExecContext& /*ctx*/,
    const PackedWeightMatrix& embd,
    const int32_t* token_ids,
    int M,
    half_t* out_hidden) {

    const int H = embd.orig_K;
    for (int m = 0; m < M; ++m) {
        int tok = std::clamp(token_ids[m], 0, embd.orig_N - 1);
        half_t* dst = out_hidden + static_cast<size_t>(m) * H;

        if (embd.format == QuantFormat::F16) {
            const auto* src = reinterpret_cast<const half_t*>(embd.data) + static_cast<size_t>(tok) * H;
            std::memcpy(dst, src, H * sizeof(half_t));
        } else if (embd.format == QuantFormat::Q8_0_B60_VNNI2) {
            // Q4_K_L embeddings in lossless Q8_0_B60_VNNI2
            const int nt      = tok / 16;
            const int lane    = tok % 16;
            const int k_tiles = embd.K / 16;
            const int g_tiles = embd.K / 32;
            const auto* W_i8  = reinterpret_cast<const int8_t*>(embd.data);
            for (int k = 0; k < H; ++k) {
                int kt = k / 16;
                int k_in = k % 16;
                int g = k / 32;
                float sc = embd.scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                int8_t q = W_i8[(static_cast<size_t>(nt) * k_tiles + kt) * 256 + k_in * 16 + lane];
                dst[k] = half_t::from_float(static_cast<float>(q) * sc);
            }
        } else if (embd.format == QuantFormat::Q6_K_B60_VNNI2) {
            // Q4_K_M embeddings in lossless Q6_K_B60_VNNI2
            const int nt      = tok / 16;
            const int lane    = tok % 16;
            const int k_tiles = embd.K / 16;
            for (int k = 0; k < H; ++k) {
                int kt     = k / 16;
                int k_in   = k % 16;
                int d_s    = k_in / 2;
                int q_s    = k_in / 4;
                float sc   = embd.scales[(static_cast<size_t>(nt) * k_tiles + kt) * 16 + lane].to_float();
                uint8_t lo = embd.data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + d_s * 16 + lane];
                uint8_t hi = embd.data_hi[(static_cast<size_t>(nt) * k_tiles + kt) * 64 + q_s * 16 + lane];
                uint8_t l4 = (k_in & 1) ? (lo >> 4) : (lo & 0x0F);
                uint8_t h2 = (hi >> (2 * (k_in & 3))) & 0x03;
                int q = static_cast<int>(l4 | (h2 << 4)) - 32;
                dst[k] = half_t::from_float(static_cast<float>(q) * sc);
            }
        } else if (embd.format == QuantFormat::W4_B60_VNNI2_G32 || embd.format == QuantFormat::W4_B60_VNNI2_G128) {
            const int nt      = tok / 16;
            const int lane    = tok % 16;
            const int k_tiles = embd.K / 16;
            const int g_tiles = embd.K / embd.group_size;
            for (int k = 0; k < H; ++k) {
                int kt   = k / 16;
                int k_in = k % 16;
                int d_s  = k_in / 2;
                int g    = k / embd.group_size;
                float sc  = embd.scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                float szp = embd.szps[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                uint8_t b = embd.data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + d_s * 16 + lane];
                uint8_t q = (k_in & 1) ? (b >> 4) : (b & 0x0F);
                dst[k] = half_t::from_float(static_cast<float>(q) * sc + szp);
            }
        }
    }
}

} // namespace carbide::kernels

#endif // !CARBIDE_USE_SYCL
