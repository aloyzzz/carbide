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

            const bool compact_meta = (W.data_hi != nullptr && G == 32);
            const int sb_tiles = K / 256;

            for (int g = 0; g < g_tiles; ++g) {
                float sc_lane[16], szp_lane[16];
                if (compact_meta) {
                    const int sb = g >> 3;
                    const half_t* d_ptr    = W.scales  + (static_cast<size_t>(nt) * sb_tiles + sb) * 16;
                    const half_t* dmin_ptr = W.szps    + (static_cast<size_t>(nt) * sb_tiles + sb) * 16;
                    const uint8_t* m_ptr   = W.data_hi + (static_cast<size_t>(nt) * g_tiles  + g)  * 32;
                    for (int lane = 0; lane < 16; ++lane) {
                        sc_lane[lane]  = d_ptr[lane].to_float()    * static_cast<float>(m_ptr[lane]);
                        szp_lane[lane] = dmin_ptr[lane].to_float() * static_cast<float>(m_ptr[16 + lane]);
                    }
                } else {
                    const half_t* sc_ptr  = W.scales + (static_cast<size_t>(nt) * g_tiles + g) * 16;
                    const half_t* szp_ptr = W.szps   + (static_cast<size_t>(nt) * g_tiles + g) * 16;
                    for (int lane = 0; lane < 16; ++lane) {
                        sc_lane[lane]  = sc_ptr[lane].to_float();
                        szp_lane[lane] = szp_ptr[lane].to_float();
                    }
                }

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
                    acc_total[lane] += acc_q[lane] * sc_lane[lane] + x_sum * szp_lane[lane];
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

            const bool compact_meta = (W_gu.data_hi != nullptr && G == 32);
            const int sb_tiles = K / 256;

            for (int g = 0; g < g_tiles; ++g) {
                float sc_g_l[16], sc_u_l[16], szp_g_l[16], szp_u_l[16];
                if (compact_meta) {
                    const int sb = g >> 3;
                    const size_t sb_off = (static_cast<size_t>(nt) * sb_tiles + sb) * 32;
                    const half_t* d_g    = W_gu.scales + sb_off;
                    const half_t* d_u    = W_gu.scales + sb_off + 16;
                    const half_t* dmin_g = W_gu.szps   + sb_off;
                    const half_t* dmin_u = W_gu.szps   + sb_off + 16;
                    const uint8_t* mp    = W_gu.data_hi + (static_cast<size_t>(nt) * g_tiles + g) * 64;
                    for (int lane = 0; lane < 16; ++lane) {
                        sc_g_l[lane]  = d_g[lane].to_float()    * static_cast<float>(mp[lane]);
                        szp_g_l[lane] = dmin_g[lane].to_float() * static_cast<float>(mp[16 + lane]);
                        sc_u_l[lane]  = d_u[lane].to_float()    * static_cast<float>(mp[32 + lane]);
                        szp_u_l[lane] = dmin_u[lane].to_float() * static_cast<float>(mp[48 + lane]);
                    }
                } else {
                    const size_t meta_off = (static_cast<size_t>(nt) * g_tiles + g) * 32;
                    const half_t* sc_g  = W_gu.scales + meta_off;
                    const half_t* sc_u  = W_gu.scales + meta_off + 16;
                    const half_t* szp_g = W_gu.szps   + meta_off;
                    const half_t* szp_u = W_gu.szps   + meta_off + 16;
                    for (int lane = 0; lane < 16; ++lane) {
                        sc_g_l[lane]  = sc_g[lane].to_float();
                        sc_u_l[lane]  = sc_u[lane].to_float();
                        szp_g_l[lane] = szp_g[lane].to_float();
                        szp_u_l[lane] = szp_u[lane].to_float();
                    }
                }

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
                    acc_gate[lane] += acc_qg[lane] * sc_g_l[lane] + x_sum * szp_g_l[lane];
                    acc_up[lane]   += acc_qu[lane] * sc_u_l[lane] + x_sum * szp_u_l[lane];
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
    const QwenModelConfig& cfg,
    const int32_t* dev_start_pos) {

    const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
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
        int pos = base_pos + m;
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
    const QwenModelConfig& cfg,
    int q_row_stride,
    const int32_t* dev_start_pos,
    const int32_t* sparse_blocks,
    int num_sparse_blocks,
    int sparse_block_size) {

    const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
    const int H_q     = cfg.num_q_heads;
    const int H_kv    = cfg.num_kv_heads;
    const int D       = cfg.head_dim;
    const int g_ratio = cfg.gqa_ratio();
    const int stride  = (q_row_stride > 0) ? q_row_stride : (H_q * D);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    const bool use_sparse  = (sparse_blocks != nullptr && num_sparse_blocks > 0 && sparse_block_size > 0);

    std::vector<float> k_buf(D);
    std::vector<float> v_buf(D);

    // Group-shared KV streaming: mirrors B60 GQA FlashDecoding
    for (int m = 0; m < M; ++m) {
        const int cur_pos = base_pos + m;
        const int total_kv = cur_pos + 1;
        const half_t* q_row = Q + static_cast<size_t>(m) * stride;
        half_t*       o_row = O_out + static_cast<size_t>(m) * H_q * D;

        for (int h_kv = 0; h_kv < H_kv; ++h_kv) {
            // Online softmax state for all g_ratio query heads sharing this KV head
            std::vector<float> m_stat(g_ratio, -1e30f);
            std::vector<float> l_stat(g_ratio, 0.0f);
            std::vector<float> o_acc(g_ratio * D, 0.0f);

            auto attend_token = [&](int t) {
                if (t < 0 || t >= total_kv) return;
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
            };

            if (use_sparse) {
                for (int bi = 0; bi < num_sparse_blocks; ++bi) {
                    int b_start = sparse_blocks[bi] * sparse_block_size;
                    for (int sub = 0; sub < sparse_block_size; ++sub) {
                        attend_token(b_start + sub);
                    }
                }
            } else {
                for (int t = 0; t < total_kv; ++t) {
                    attend_token(t);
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

void moe_router_gemv_topk(
    ExecContext& ctx,
    const half_t* X_norm,
    const PackedWeightMatrix& W_router,
    half_t* Router_logits_scratch,
    int32_t* topk_ids,
    float*   topk_weights,
    int M, int num_experts, int k_top, bool norm_topk_prob,
    const half_t* shared_gate_inp,
    int H) {
    linear_forward(ctx, X_norm, W_router, nullptr, Router_logits_scratch, M);
    moe_router_topk(ctx, Router_logits_scratch, topk_ids, topk_weights,
                    M, num_experts, k_top, norm_topk_prob,
                    shared_gate_inp ? X_norm : nullptr, shared_gate_inp, H);
}

void moe_router_topk(
    ExecContext& /*ctx*/,
    const half_t* Router_logits,
    int32_t* topk_ids,
    float*   topk_weights,
    int M, int num_experts, int k_top, bool norm_topk_prob,
    const half_t* x_norm,
    const half_t* shared_gate_inp,
    int H) {

    const bool has_sh_gate = (x_norm != nullptr && shared_gate_inp != nullptr && H > 0);
    const int w_stride = has_sh_gate ? (k_top + 1) : k_top;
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
            topk_ids[m * k_top + k]        = indices[k];
            topk_weights[m * w_stride + k] = probs[indices[k]];
            top_sum += probs[indices[k]];
        }
        if (norm_topk_prob && top_sum > 0.0f) {
            float inv_top = 1.0f / top_sum;
            for (int k = 0; k < k_top; ++k) topk_weights[m * w_stride + k] *= inv_top;
        }
        if (has_sh_gate) {
            const half_t* xm = x_norm + static_cast<size_t>(m) * H;
            float dot = 0.0f;
            for (int d = 0; d < H; ++d) dot += xm[d].to_float() * shared_gate_inp[d].to_float();
            topk_weights[m * w_stride + k_top] = 1.0f / (1.0f + std::exp(-dot));
        }
    }
}

void moe_grouped_decode_forward(
    ExecContext& ctx,
    const half_t* X_norm,
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,
    const float*   topk_weights,
    half_t*        Y_mid_scratch,
    half_t*        X_res_inout,
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual) {

    const int num_active = top_k + (table.shared_bundled ? 1 : 0);

    // 1. Grouped Gate+Up+SwiGLU for all active slots
    for (int slot = 0; slot < num_active; ++slot) {
        int expert_id = (slot < top_k) ? topk_ids[slot] : num_experts;
        PackedWeightMatrix gu;
        gu.format     = table.gu_format;
        gu.N          = N_ff;
        gu.K          = H;
        gu.orig_N     = N_ff;
        gu.orig_K     = H;
        gu.group_size = table.group_size;
        gu.data       = table.gu_data[expert_id];
        gu.data_hi    = table.gu_hi ? table.gu_hi[expert_id] : nullptr;
        gu.scales     = table.gu_scales[expert_id];
        gu.szps       = table.gu_szps[expert_id];
        fused_swiglu_forward(ctx, X_norm, gu, Y_mid_scratch + static_cast<size_t>(slot) * N_ff, 1);
    }

    // 2. Grouped Down-Proj + Weighted Sum + Residual Add
    std::vector<float> acc_h(H, 0.0f);
    std::vector<half_t> tmp_out(H);
    for (int slot = 0; slot < num_active; ++slot) {
        const bool is_shared = (slot >= top_k);
        int expert_id = is_shared ? num_experts : topk_ids[slot];
        float route_w = is_shared ? (table.shared_gated ? topk_weights[top_k] : 1.0f) : topk_weights[slot];

        PackedWeightMatrix dn;
        dn.format     = table.down_format;
        dn.N          = H;
        dn.K          = N_ff;
        dn.orig_N     = H;
        dn.orig_K     = N_ff;
        dn.group_size = (table.down_format == QuantFormat::Q6_K_B60_VNNI2) ? 16 : table.group_size;
        dn.data       = table.dn_data[expert_id];
        dn.data_hi    = table.dn_hi ? table.dn_hi[expert_id] : nullptr;
        dn.scales     = table.dn_scales[expert_id];
        dn.szps       = table.dn_szps ? table.dn_szps[expert_id] : nullptr;

        linear_forward(ctx, Y_mid_scratch + static_cast<size_t>(slot) * N_ff, dn, nullptr, tmp_out.data(), 1);
        for (int i = 0; i < H; ++i) {
            acc_h[i] += route_w * tmp_out[i].to_float();
        }
    }

    for (int i = 0; i < H; ++i) {
        float base = add_residual ? X_res_inout[i].to_float() : 0.0f;
        X_res_inout[i] = half_t::from_float(base + acc_h[i]);
    }
}

void moe_grouped_batched_forward(
    ExecContext& ctx,
    const half_t* X_norm,
    const MoELayerDeviceTable& table,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const MoEBatchedScratch& scratch,
    half_t*        X_res_inout,
    int M,
    int num_experts,
    int top_k,
    int H,
    int N_ff,
    bool add_residual,
    half_t* hc_R_inout,
    const half_t* hc_inject,
    int hc_count,
    int hc_inj_stride,
    half_t* tap_out,
    int tap_row_stride) {

    const int total_pairs = M * top_k;
    const int w_stride = table.shared_gated ? (top_k + 1) : top_k;

    // 1. Histogram + prefix sum + active expert compaction + pair bucketing
    std::vector<int32_t> local_counts(num_experts, 0);
    std::vector<int32_t> local_offsets(num_experts + 1, 0);
    std::vector<int32_t> local_active;
    std::vector<int32_t> local_pairs(total_pairs, 0);

    int32_t* counts  = scratch.expert_counts  ? scratch.expert_counts  : local_counts.data();
    int32_t* offsets = scratch.expert_offsets ? scratch.expert_offsets : local_offsets.data();
    int32_t* pairs   = scratch.sorted_pair_idx ? scratch.sorted_pair_idx : local_pairs.data();

    for (int e = 0; e < num_experts; ++e) counts[e] = 0;
    for (int p = 0; p < total_pairs; ++p) {
        int e = topk_ids[p];
        if (e >= 0 && e < num_experts) counts[e]++;
    }
    int32_t run = 0;
    int32_t e_act = 0;
    for (int e = 0; e < num_experts; ++e) {
        offsets[e] = run;
        run += counts[e];
        if (counts[e] > 0) {
            if (scratch.active_experts) scratch.active_experts[e_act] = e;
            else local_active.push_back(e);
            ++e_act;
        }
    }
    offsets[num_experts] = run;
    if (scratch.num_active_experts) scratch.num_active_experts[0] = e_act;
    const int32_t* active = scratch.active_experts ? scratch.active_experts : local_active.data();

    std::vector<int32_t> cursor(offsets, offsets + num_experts);
    for (int p = 0; p < total_pairs; ++p) {
        int e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            pairs[cursor[e]++] = p;
        }
    }

    const int total_slots = total_pairs + (table.shared_bundled ? M : 0);
    std::vector<half_t> local_inter;
    std::vector<half_t> local_pout;
    half_t* inter_buf = scratch.inter_buf;
    half_t* pair_out  = scratch.pair_out;
    if (!inter_buf) {
        local_inter.resize(static_cast<size_t>(total_slots) * N_ff);
        inter_buf = local_inter.data();
    }
    if (!pair_out) {
        local_pout.resize(static_cast<size_t>(total_slots) * H);
        pair_out = local_pout.data();
    }

    // 2. Expert-grouped SwiGLU + Down projection
    std::vector<half_t> x_gather;
    std::vector<half_t> dn_tmp;
    for (int ai = 0; ai < e_act; ++ai) {
        const int e = active[ai];
        const int start = offsets[e];
        const int cnt = counts[e];
        if (cnt <= 0) continue;

        x_gather.resize(static_cast<size_t>(cnt) * H);
        for (int i = 0; i < cnt; ++i) {
            int tok = pairs[start + i] / top_k;
            std::memcpy(x_gather.data() + static_cast<size_t>(i) * H,
                        X_norm + static_cast<size_t>(tok) * H,
                        static_cast<size_t>(H) * sizeof(half_t));
        }

        PackedWeightMatrix gu;
        gu.format     = table.gu_format;
        gu.N          = N_ff;
        gu.K          = H;
        gu.orig_N     = N_ff;
        gu.orig_K     = H;
        gu.group_size = table.group_size;
        gu.data       = table.gu_data[e];
        gu.data_hi    = table.gu_hi ? table.gu_hi[e] : nullptr;
        gu.scales     = table.gu_scales[e];
        gu.szps       = table.gu_szps[e];
        fused_swiglu_forward(ctx, x_gather.data(), gu, inter_buf + static_cast<size_t>(start) * N_ff, cnt);

        PackedWeightMatrix dn;
        dn.format     = table.down_format;
        dn.N          = H;
        dn.K          = N_ff;
        dn.orig_N     = H;
        dn.orig_K     = N_ff;
        dn.group_size = (table.down_format == QuantFormat::Q6_K_B60_VNNI2) ? 16 : table.group_size;
        dn.data       = table.dn_data[e];
        dn.data_hi    = table.dn_hi ? table.dn_hi[e] : nullptr;
        dn.scales     = table.dn_scales[e];
        dn.szps       = table.dn_szps ? table.dn_szps[e] : nullptr;

        dn_tmp.resize(static_cast<size_t>(cnt) * H);
        linear_forward(ctx, inter_buf + static_cast<size_t>(start) * N_ff, dn, nullptr, dn_tmp.data(), cnt);

        for (int i = 0; i < cnt; ++i) {
            int pair_idx = pairs[start + i];
            std::memcpy(pair_out + static_cast<size_t>(pair_idx) * H,
                        dn_tmp.data() + static_cast<size_t>(i) * H,
                        static_cast<size_t>(H) * sizeof(half_t));
        }
    }

    // Virtual shared expert e = num_experts
    if (table.shared_bundled) {
        const int e = num_experts;
        PackedWeightMatrix gu;
        gu.format     = table.gu_format;
        gu.N          = N_ff;
        gu.K          = H;
        gu.orig_N     = N_ff;
        gu.orig_K     = H;
        gu.group_size = table.group_size;
        gu.data       = table.gu_data[e];
        gu.data_hi    = table.gu_hi ? table.gu_hi[e] : nullptr;
        gu.scales     = table.gu_scales[e];
        gu.szps       = table.gu_szps[e];
        half_t* sh_inter = inter_buf + static_cast<size_t>(total_pairs) * N_ff;
        fused_swiglu_forward(ctx, X_norm, gu, sh_inter, M);

        PackedWeightMatrix dn;
        dn.format     = table.down_format;
        dn.N          = H;
        dn.K          = N_ff;
        dn.orig_N     = H;
        dn.orig_K     = N_ff;
        dn.group_size = (table.down_format == QuantFormat::Q6_K_B60_VNNI2) ? 16 : table.group_size;
        dn.data       = table.dn_data[e];
        dn.data_hi    = table.dn_hi ? table.dn_hi[e] : nullptr;
        dn.scales     = table.dn_scales[e];
        dn.szps       = table.dn_szps ? table.dn_szps[e] : nullptr;

        linear_forward(ctx, sh_inter, dn, nullptr, pair_out + static_cast<size_t>(total_pairs) * H, M);
    }

    // 3. Coalesced weighted K-way reduction + optional residual add (FP32 accumulation, matches M=1 exactly)
    for (int m = 0; m < M; ++m) {
        half_t* res_m = X_res_inout + static_cast<size_t>(m) * H;
        for (int h = 0; h < H; ++h) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                float rw = topk_weights[m * w_stride + k];
                acc += rw * pair_out[static_cast<size_t>(m * top_k + k) * H + h].to_float();
            }
            if (table.shared_bundled) {
                float rw = table.shared_gated ? topk_weights[m * w_stride + top_k] : 1.0f;
                acc += rw * pair_out[static_cast<size_t>(total_pairs + m) * H + h].to_float();
            }
            if (hc_R_inout != nullptr && hc_inject != nullptr && hc_count > 0) {
                const float inv_hc = 1.0f / static_cast<float>(hc_count);
                const int eff_inj = (hc_inj_stride > 0) ? hc_inj_stride : hc_count;
                float tap_sum = 0.0f;
                for (int s = 0; s < hc_count; ++s) {
                    float inj = hc_inject[static_cast<size_t>(m) * eff_inj + s].to_float();
                    float g   = 2.0f / (1.0f + std::exp(-inj * inv_hc));
                    half_t& r = hc_R_inout[(static_cast<size_t>(m) * hc_count + s) * H + h];
                    r = half_t::from_float(r.to_float() + acc * g);
                    tap_sum += r.to_float();
                }
                if (tap_out) tap_out[static_cast<size_t>(m) * tap_row_stride + h] = half_t::from_float(tap_sum * inv_hc);
            } else {
                float base = add_residual ? res_m[h].to_float() : 0.0f;
                res_m[h] = half_t::from_float(base + acc);
            }
        }
    }
}

void pack_qkv_rows(
    ExecContext& /*ctx*/,
    const half_t* Q_in, const half_t* K_in, const half_t* V_in,
    half_t* QKV_out,
    int M, int q_dim, int kv_dim) {

    const int qkv_d = q_dim + 2 * kv_dim;
    for (int m = 0; m < M; ++m) {
        half_t* dst = QKV_out + static_cast<size_t>(m) * qkv_d;
        std::memcpy(dst,                  Q_in + static_cast<size_t>(m) * q_dim,  q_dim  * sizeof(half_t));
        std::memcpy(dst + q_dim,          K_in + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(half_t));
        std::memcpy(dst + q_dim + kv_dim, V_in + static_cast<size_t>(m) * kv_dim, kv_dim * sizeof(half_t));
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
            // Decay-first standard GDN: S_decayed = alpha * S_{t-1}
            float sk = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                s_row[c] *= alpha;
                sk += s_row[c] * kv[c].to_float();
            }
            float delta = beta * (vv[r].to_float() - sk);

            float out_r = 0.0f;
            for (int c = 0; c < head_dim; ++c) {
                s_row[c] += delta * kv[c].to_float();
                out_r += s_row[c] * qv[c].to_float();
            }
            float sig_z = 1.0f / (1.0f + std::exp(-zv[r].to_float()));
            ov[r] = half_t::from_float(out_r * sig_z);
        }
    }
}

void qwen4_gdn_prefill_chunk(
    ExecContext& ctx,
    const half_t* qkv_in,
    int qkv_stride,
    const float*  alpha_decay,
    const float*  beta_update,
    float* state_s,
    half_t* o_out,
    int out_stride,
    int M, int num_v_heads, int head_dim,
    const uint32_t* src_slots,
    const uint32_t* dst_slots,
    size_t state_slot_stride) {

    const size_t slot_elems = state_slot_stride ? state_slot_stride : (static_cast<size_t>(num_v_heads) * head_dim * head_dim);
    for (int m = 0; m < M; ++m) {
        const half_t* tok = qkv_in + static_cast<size_t>(m) * qkv_stride;
        float* dst_s = state_s;
        if (src_slots && dst_slots) {
            const float* src_s = state_s + static_cast<size_t>(src_slots[m]) * slot_elems;
            dst_s = state_s + static_cast<size_t>(dst_slots[m]) * slot_elems;
            if (dst_s != src_s) {
                std::memcpy(dst_s, src_s, slot_elems * sizeof(float));
            }
        }
        qwen4_gdn_decode_step(
            ctx, tok, tok, tok, alpha_decay, beta_update, tok,
            dst_s, o_out + static_cast<size_t>(m) * out_stride,
            num_v_heads, head_dim);
    }
}

void qwen4_qsa_build_block_summaries(
    ExecContext& /*ctx*/,
    const PagedKVCache& kv_cache,
    int kv_layer_idx,
    int num_blocks,
    int block_size,
    const QwenModelConfig& cfg,
    int8_t* idx_k_blocks,
    half_t* idx_k_scales) {
    const int D = cfg.head_dim;
    const int dim_sum = std::min(128, D);
    const int H_kv = cfg.num_kv_heads;
    std::vector<float> k_buf(D);
    std::vector<float> avg(128, 0.0f);
    for (int b = 0; b < num_blocks; ++b) {
        std::fill(avg.begin(), avg.end(), 0.0f);
        int cnt = 0;
        for (int sub = 0; sub < block_size; ++sub) {
            int t = b * block_size + sub;
            for (int h = 0; h < H_kv; ++h) {
                kv_cache.read_head_k(kv_layer_idx, t, h, k_buf.data());
                for (int d = 0; d < dim_sum; ++d) avg[d] += k_buf[d];
                ++cnt;
            }
        }
        float inv_c = (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 1.0f;
        float amax = 0.0f;
        for (int d = 0; d < 128; ++d) {
            avg[d] *= inv_c;
            amax = std::max(amax, std::fabs(avg[d]));
        }
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        idx_k_scales[b] = half_t::from_float(sc);
        for (int d = 0; d < 128; ++d) {
            int q = static_cast<int>(std::lround(avg[d] * inv_sc));
            idx_k_blocks[static_cast<size_t>(b) * 128 + d] = static_cast<int8_t>(std::clamp(q, -127, 127));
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
            const int sb_tiles = embd.K / 256;
            const bool compact_meta = (embd.data_hi != nullptr && embd.group_size == 32);
            for (int k = 0; k < H; ++k) {
                int kt   = k / 16;
                int k_in = k % 16;
                int d_s  = k_in / 2;
                int g    = k / embd.group_size;
                float sc, szp;
                if (compact_meta) {
                    int sb = g >> 3;
                    float d    = embd.scales[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane].to_float();
                    float dmin = embd.szps[(static_cast<size_t>(nt) * sb_tiles + sb) * 16 + lane].to_float();
                    const uint8_t* mp = embd.data_hi + (static_cast<size_t>(nt) * g_tiles + g) * 32;
                    sc  = d    * static_cast<float>(mp[lane]);
                    szp = dmin * static_cast<float>(mp[16 + lane]);
                } else {
                    sc  = embd.scales[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                    szp = embd.szps[(static_cast<size_t>(nt) * g_tiles + g) * 16 + lane].to_float();
                }
                uint8_t b = embd.data[(static_cast<size_t>(nt) * k_tiles + kt) * 128 + d_s * 16 + lane];
                uint8_t q = (k_in & 1) ? (b >> 4) : (b & 0x0F);
                dst[k] = half_t::from_float(static_cast<float>(q) * sc + szp);
            }
        }
    }
}

void qwen4_hc_broadcast(
    ExecContext& /*ctx*/,
    const half_t* x_embd,
    half_t* R_out,
    int M, int H, int hc) {
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            std::memcpy(R_out + (static_cast<size_t>(m) * hc + c) * H,
                        x_embd + static_cast<size_t>(m) * H,
                        static_cast<size_t>(H) * sizeof(half_t));
        }
    }
}

void qwen4_hc_stream_rmsnorm(
    ExecContext& /*ctx*/,
    const half_t* R_in,
    const half_t* w_norm,
    half_t* xn_out,
    int M, int H, int hc, float eps) {
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            const half_t* src = R_in + (static_cast<size_t>(m) * hc + c) * H;
            const half_t* w   = w_norm + static_cast<size_t>(c) * H;
            half_t*       dst = xn_out + (static_cast<size_t>(m) * hc + c) * H;
            float sum_sq = 0.0f;
            for (int d = 0; d < H; ++d) { float v = src[d].to_float(); sum_sq += v * v; }
            float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                dst[d] = half_t::from_float(src[d].to_float() * inv_rms * w[d].to_float());
            }
        }
    }
}

void qwen4_hc_silu_div(
    ExecContext& /*ctx*/,
    half_t* lo_inout,
    int M, int hc_lr, int hc) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const size_t total = static_cast<size_t>(M) * hc_lr;
    for (size_t i = 0; i < total; ++i) {
        float x = lo_inout[i].to_float() * inv_hc;
        lo_inout[i] = half_t::from_float(x / (1.0f + std::exp(-x)));
    }
}

void qwen4_hc_mix(
    ExecContext& /*ctx*/,
    const half_t* xn,
    const half_t* gate_up,
    half_t* mixed_out,
    int M, int H, int hc) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < H; ++d) {
            float sum = 0.0f;
            for (int c = 0; c < hc; ++c) {
                size_t off = (static_cast<size_t>(m) * hc + c) * H + d;
                float sig = 1.0f / (1.0f + std::exp(-gate_up[off].to_float()));
                sum += xn[off].to_float() * sig;
            }
            mixed_out[static_cast<size_t>(m) * H + d] = half_t::from_float(sum * inv_hc);
        }
    }
}

void linear_hc_write_forward(
    ExecContext& ctx,
    const half_t* A,
    const PackedWeightMatrix& W,
    half_t* tmp_out,
    half_t* R_inout,
    const half_t* inject,
    int M, int H, int hc, int inj_stride) {
    linear_forward(ctx, A, W, nullptr, tmp_out, M);
    qwen4_hc_write(ctx, R_inout, tmp_out, inject, M, H, hc, inj_stride);
}

void qwen4_mtp_eh_concat(
    ExecContext& /*ctx*/,
    const half_t* embd_norm,
    const half_t* h_norm,
    half_t*       eh_out,
    int H, int hc) {
    for (int s = 0; s < hc; ++s) {
        std::memcpy(eh_out + static_cast<size_t>(s) * 2 * H,     embd_norm,                          static_cast<size_t>(H) * sizeof(half_t));
        std::memcpy(eh_out + static_cast<size_t>(s) * 2 * H + H, h_norm + static_cast<size_t>(s) * H, static_cast<size_t>(H) * sizeof(half_t));
    }
}

void copy_half_device(
    ExecContext& /*ctx*/,
    half_t*       dst,
    const half_t* src,
    size_t        count) {
    if (count == 0 || dst == src) return;
    std::memcpy(dst, src, count * sizeof(half_t));
}

void qwen4_hc_write(
    ExecContext& /*ctx*/,
    half_t* R_inout,
    const half_t* block_out,
    const half_t* inject,
    int M, int H, int hc, int inj_stride) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            float w = 2.0f / (1.0f + std::exp(-inject[static_cast<size_t>(m) * inj_stride + c].to_float() * inv_hc));
            half_t* r = R_inout + (static_cast<size_t>(m) * hc + c) * H;
            const half_t* bo = block_out + static_cast<size_t>(m) * H;
            for (int d = 0; d < H; ++d) {
                r[d] = half_t::from_float(r[d].to_float() + bo[d].to_float() * w);
            }
        }
    }
}

void qwen4_hc_silu_up_mix(
    ExecContext& ctx,
    const half_t* xn,
    const half_t* lo,
    const PackedWeightMatrix& W_up,
    half_t* mixed_out,
    half_t* gate_scratch,
    int M, int H, int hc, int hc_lr, int lo_stride) {
    const int stride = (lo_stride > 0) ? lo_stride : hc_lr;
    if (stride == hc_lr) {
        qwen4_hc_silu_div(ctx, const_cast<half_t*>(lo), M, hc_lr, hc);
        linear_forward(ctx, lo, W_up, nullptr, gate_scratch, M);
    } else {
        std::vector<half_t> packed(static_cast<size_t>(M) * hc_lr);
        for (int m = 0; m < M; ++m) {
            std::memcpy(packed.data() + static_cast<size_t>(m) * hc_lr,
                        lo + static_cast<size_t>(m) * stride,
                        static_cast<size_t>(hc_lr) * sizeof(half_t));
        }
        qwen4_hc_silu_div(ctx, packed.data(), M, hc_lr, hc);
        linear_forward(ctx, packed.data(), W_up, nullptr, gate_scratch, M);
    }
    qwen4_hc_mix(ctx, xn, gate_scratch, mixed_out, M, H, hc);
}

void qwen4_hc_pre_mix(
    ExecContext& ctx,
    const half_t* R_in,
    const half_t* w_norm,
    const PackedWeightMatrix& W_down,
    const PackedWeightMatrix& W_up,
    half_t* xn_fallback,
    float*  /*rrms_scratch*/,
    half_t* lo_out,
    half_t* mixed_out,
    half_t* gate_scratch,
    int M, int H, int hc, int hc_lr, float eps) {
    qwen4_hc_stream_rmsnorm(ctx, R_in, w_norm, xn_fallback, M, H, hc, eps);
    linear_forward(ctx, xn_fallback, W_down, nullptr, lo_out, M);
    qwen4_hc_silu_up_mix(ctx, xn_fallback, lo_out, W_up, mixed_out, gate_scratch, M, H, hc, hc_lr, W_down.N);
}

void qwen4_mtp_concat_eh(
    ExecContext& /*ctx*/,
    const half_t* emb_norm,
    const half_t* h_norm,
    half_t*       eh_out,
    int M, int H, int hc) {
    for (int m = 0; m < M; ++m) {
        const half_t* e_m = emb_norm + static_cast<size_t>(m) * H;
        for (int s = 0; s < hc; ++s) {
            const half_t* h_ms = h_norm + (static_cast<size_t>(m) * hc + s) * H;
            half_t* dst = eh_out + (static_cast<size_t>(m) * hc + s) * (2 * H);
            std::memcpy(dst,     e_m,  static_cast<size_t>(H) * sizeof(half_t));
            std::memcpy(dst + H, h_ms, static_cast<size_t>(H) * sizeof(half_t));
        }
    }
}

void argmax_f16(
    ExecContext& /*ctx*/,
    const half_t* logits,
    int vocab_size,
    float* /*partial_vals*/,
    int32_t* /*partial_idxs*/,
    int32_t* out_id) {
    int32_t best_i = 0;
    float best_v = logits[0].to_float();
    for (int i = 1; i < vocab_size; ++i) {
        float v = logits[i].to_float();
        if (v > best_v) { best_v = v; best_i = i; }
    }
    out_id[0] = best_i;
}

void linear_argmax_forward(
    ExecContext& ctx,
    const half_t* A_in,
    const PackedWeightMatrix& W,
    half_t* logits_fallback_scratch,
    int M, int vocab_size,
    float*   partial_vals,
    int32_t* partial_idxs,
    int32_t* out_ids,
    float*   /*partial_sums*/,
    float*   out_max_prob) {
    linear_forward(ctx, A_in, W, nullptr, logits_fallback_scratch, M);
    for (int m = 0; m < M; ++m) {
        const half_t* row = logits_fallback_scratch + static_cast<size_t>(m) * W.N;
        argmax_f16(ctx, row, vocab_size, partial_vals, partial_idxs, out_ids + m);
        if (out_max_prob != nullptr && m == 0) {
            float max_v = row[out_ids[0]].to_float();
            double sum_exp = 0.0;
            for (int i = 0; i < vocab_size; ++i) {
                sum_exp += std::exp(static_cast<double>(row[i].to_float() - max_v));
            }
            out_max_prob[0] = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 1.0f;
        }
    }
}

void sample_token_f16(
    ExecContext& /*ctx*/,
    const half_t* logits,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    uint32_t rng_seed,
    float* /*partial_vals*/,
    int32_t* /*partial_idxs*/,
    int32_t* out_id,
    const float*    dev_temperature,
    const int32_t*  dev_top_k,
    const float*    dev_top_p,
    const uint32_t* dev_rng_seed,
    const uint8_t*  seen_mask,
    float           presence_penalty,
    const float*    dev_presence_penalty) {

    const float temp  = dev_temperature ? *dev_temperature : temperature;
    const int   k_req = dev_top_k ? *dev_top_k : top_k;
    const float p_req = dev_top_p ? *dev_top_p : top_p;
    const float pen   = dev_presence_penalty ? *dev_presence_penalty : presence_penalty;
    uint64_t    rng   = static_cast<uint64_t>(dev_rng_seed ? *dev_rng_seed : rng_seed);
    if (rng == 0) rng = 42;

    auto adj_logit = [&](int i) -> float {
        float v = logits[i].to_float();
        if (seen_mask && pen > 0.0f && seen_mask[i]) v -= pen;
        return v;
    };

    if (temp <= 1e-5f || k_req <= 1) {
        int32_t best_i = 0;
        float best_v = adj_logit(0);
        for (int i = 1; i < vocab_size; ++i) {
            float v = adj_logit(i);
            if (v > best_v) { best_v = v; best_i = i; }
        }
        out_id[0] = best_i;
        return;
    }

    const int K = std::min(vocab_size, std::min(64, std::max(1, k_req)));
    std::vector<int32_t> idx(vocab_size);
    for (int i = 0; i < vocab_size; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return adj_logit(a) > adj_logit(b); });

    float max_l = adj_logit(idx[0]);
    float probs[64];
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp((adj_logit(idx[i]) - max_l) / temp);
        sum += probs[i];
    }
    for (int i = 0; i < K; ++i) probs[i] /= sum;

    float cum = 0.0f;
    int cutoff = K;
    for (int i = 0; i < K; ++i) {
        cum += probs[i];
        if (cum >= p_req) { cutoff = i + 1; break; }
    }
    float renorm = 0.0f;
    for (int i = 0; i < cutoff; ++i) renorm += probs[i];

    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    double r = static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    float acc = 0.0f;
    int32_t chosen = idx[0];
    for (int i = 0; i < cutoff; ++i) {
        acc += probs[i] / renorm;
        if (r <= acc) { chosen = idx[i]; break; }
    }
    out_id[0] = chosen;
}

void mark_seen_tokens(
    ExecContext& /*ctx*/,
    uint8_t* seen_mask,
    int vocab_size,
    const int32_t* dev_tokens,
    int count) {
    if (!seen_mask || !dev_tokens || count <= 0) return;
    for (int i = 0; i < count; ++i) {
        int32_t t = dev_tokens[i];
        if (t >= 0 && t < vocab_size) seen_mask[t] = 1;
    }
}

void qwen4_gdn_step_full(
    ExecContext& ctx,
    const half_t* qkv_in,
    const half_t* z_in,
    const half_t* raw_alpha,
    const half_t* raw_beta,
    const float*  conv_w,
    const float*  dt_bias,
    const float*  ssm_a,
    const float*  ssm_norm,
    float*        conv_state,
    float*        conv_tmp,
    float*        state_s,
    half_t*       o_out,
    int M, int num_k_heads, int num_v_heads, int head_dim, int d_conv, float eps,
    const uint32_t* src_slots,
    const uint32_t* dst_slots,
    size_t state_slot_stride,
    size_t conv_slot_stride,
    int qkv_stride,
    int z_stride,
    float* specla_k,
    float* specla_delta,
    float* specla_dec,
    const int32_t* dev_specla_commit_count,
    const int32_t* dev_specla_bank,
    size_t specla_k_bank_stride,
    int ab_stride) {

    const int D = head_dim, h_k = num_k_heads, h_v = num_v_heads;
    const int qk_d = h_k * D, v_d = h_v * D, C = 2 * qk_d + v_d, hist = d_conv - 1;
    const int eff_qkv_stride = (qkv_stride > 0) ? qkv_stride : C;
    const int eff_z_stride   = (z_stride > 0)   ? z_stride   : v_d;
    const int eff_ab_stride  = (ab_stride > 0)  ? ab_stride  : h_v;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t s_stride = state_slot_stride ? state_slot_stride : (static_cast<size_t>(h_v) * D * D);
    const size_t c_stride = conv_slot_stride  ? conv_slot_stride  : (static_cast<size_t>(C) * std::max(1, hist));
    const bool use_specla = (src_slots && dst_slots && specla_k && specla_delta && specla_dec &&
                             dev_specla_commit_count && dev_specla_bank && specla_k_bank_stride > 0);

    // SpecLA deferred commit of previous step's accepted updates before speculative verify
    std::vector<float> specla_work_s;
    int write_bank = 0;
    if (use_specla) {
        const int commit_cnt = *dev_specla_commit_count;
        write_bank = (*dev_specla_bank) & 1;
        const int read_bank = 1 - write_bank;
        if (commit_cnt > 0) {
            qwen4_gdn_specla_commit(
                ctx, state_s, specla_k, specla_delta, specla_dec,
                commit_cnt, read_bank, specla_k_bank_stride, h_k, h_v, D);
        }
        specla_work_s.assign(state_s, state_s + s_stride);
    }

    for (int m = 0; m < M; ++m) {
        const half_t* qkv_m = qkv_in + static_cast<size_t>(m) * eff_qkv_stride;
        const half_t* z_m   = z_in   + static_cast<size_t>(m) * eff_z_stride;
        const half_t* al_m  = raw_alpha + static_cast<size_t>(m) * eff_ab_stride;
        const half_t* be_m  = raw_beta  + static_cast<size_t>(m) * eff_ab_stride;
        half_t*       out_m = o_out  + static_cast<size_t>(m) * v_d;

        const float* src_cs_base = (src_slots && dst_slots) ? (conv_state + static_cast<size_t>(src_slots[m]) * c_stride) : conv_state;
        float*       dst_cs_base = (src_slots && dst_slots) ? (conv_state + static_cast<size_t>(dst_slots[m]) * c_stride) : conv_state;
        const float* src_s_base  = use_specla ? specla_work_s.data()
                                              : ((src_slots && dst_slots) ? (state_s + static_cast<size_t>(src_slots[m]) * s_stride) : state_s);
        float*       dst_s_base  = use_specla ? specla_work_s.data()
                                              : ((src_slots && dst_slots) ? (state_s + static_cast<size_t>(dst_slots[m]) * s_stride) : state_s);

        for (int c = 0; c < C; ++c) {
            const float* src_cs = src_cs_base + static_cast<size_t>(c) * hist;
            float*       dst_cs = dst_cs_base + static_cast<size_t>(c) * hist;
            const float* kw = conv_w + static_cast<size_t>(c) * d_conv;
            float x_new = qkv_m[c].to_float();
            float acc = 0.0f;
            for (int t = 0; t < hist; ++t) acc += src_cs[t] * kw[t];
            acc += x_new * kw[hist];
            for (int t = 0; t + 1 < hist; ++t) dst_cs[t] = src_cs[t + 1];
            if (hist > 0) dst_cs[hist - 1] = x_new;
            conv_tmp[c] = acc / (1.0f + std::exp(-acc));
        }

        for (int head = 0; head < 2 * h_k; ++head) {
            float* vec = conv_tmp + static_cast<size_t>(head) * D;
            float sum_sq = 0.0f;
            for (int d = 0; d < D; ++d) sum_sq += vec[d] * vec[d];
            float inv = 1.0f / std::sqrt(sum_sq + eps);
            if (head < h_k) inv *= q_scale;
            for (int d = 0; d < D; ++d) vec[d] *= inv;
        }

        for (int h = 0; h < h_v; ++h) {
            int kh = h % h_k;
            float a_in = al_m[h].to_float() + dt_bias[h];
            float sp   = (a_in > 20.0f) ? a_in : std::log(1.0f + std::exp(a_in));
            float dec  = std::exp(sp * ssm_a[h]);
            float beta = 1.0f / (1.0f + std::exp(-be_m[h].to_float()));
            const float* q_vec = conv_tmp + static_cast<size_t>(kh) * D;
            const float* k_vec = conv_tmp + static_cast<size_t>(qk_d + kh * D);
            float* v_vec = conv_tmp + static_cast<size_t>(2 * qk_d) + static_cast<size_t>(h) * D;
            const float* src_S_h = src_s_base + static_cast<size_t>(h) * D * D;
            float*       dst_S_h = dst_s_base + static_cast<size_t>(h) * D * D;
            float sum_sq = 0.0f;
            for (int j = 0; j < D; ++j) {
                float sk = 0.0f;
                for (int i = 0; i < D; ++i) {
                    float s = src_S_h[i * D + j] * dec;
                    dst_S_h[i * D + j] = s;
                    sk += s * k_vec[i];
                }
                float delta = (v_vec[j] - sk) * beta;
                if (use_specla) {
                    specla_delta[(static_cast<size_t>(m) * h_v + h) * D + j] = delta;
                }
                float o_hj = 0.0f;
                for (int i = 0; i < D; ++i) {
                    float s = dst_S_h[i * D + j] + k_vec[i] * delta;
                    dst_S_h[i * D + j] = s;
                    o_hj += s * q_vec[i];
                }
                v_vec[j] = o_hj;
                sum_sq += o_hj * o_hj;
            }
            if (use_specla) {
                specla_dec[static_cast<size_t>(m) * h_v + h] = dec;
                if (h < h_k) {
                    float* dst_k = specla_k + static_cast<size_t>(write_bank) * specla_k_bank_stride +
                                   (static_cast<size_t>(m) * h_k + kh) * D;
                    std::memcpy(dst_k, k_vec, static_cast<size_t>(D) * sizeof(float));
                }
            }
            float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(D) + eps);
            for (int d = 0; d < D; ++d) {
                float zg = 1.0f / (1.0f + std::exp(-z_m[static_cast<size_t>(h) * D + d].to_float()));
                out_m[static_cast<size_t>(h) * D + d] = half_t::from_float(v_vec[d] * inv_rms * ssm_norm[d] * zg);
            }
        }
    }
}

void qwen4_gdn_specla_commit(
    ExecContext& /*ctx*/,
    float* state_s,
    const float* specla_k,
    const float* specla_delta,
    const float* specla_dec,
    int commit_count,
    int read_bank,
    size_t specla_k_bank_stride,
    int num_k_heads, int num_v_heads, int head_dim) {
    if (commit_count <= 0) return;
    const int D = head_dim, h_k = num_k_heads, h_v = num_v_heads;
    const float* k_bank = specla_k + static_cast<size_t>(read_bank & 1) * specla_k_bank_stride;
    for (int p = 0; p < commit_count; ++p) {
        for (int h = 0; h < h_v; ++h) {
            const int kh = h % h_k;
            const float dec = specla_dec[static_cast<size_t>(p) * h_v + h];
            const float* k_vec = k_bank + (static_cast<size_t>(p) * h_k + kh) * D;
            const float* d_vec = specla_delta + (static_cast<size_t>(p) * h_v + h) * D;
            float* S_h = state_s + static_cast<size_t>(h) * D * D;
            for (int j = 0; j < D; ++j) {
                const float dj = d_vec[j];
                for (int i = 0; i < D; ++i) {
                    S_h[i * D + j] = S_h[i * D + j] * dec + k_vec[i] * dj;
                }
            }
        }
    }
}

void qwen4_qsa_unpack_qkv(
    ExecContext& /*ctx*/,
    const half_t* q_full,
    const half_t* k_in,
    const half_t* v_in,
    half_t*       qkv_out,
    int M, int num_q_heads, int num_kv_heads, int head_dim) {
    const int q_dim = num_q_heads * head_dim, kv_dim = num_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    for (int m = 0; m < M; ++m) {
        half_t* dst = qkv_out + static_cast<size_t>(m) * stride;
        for (int h = 0; h < num_q_heads; ++h) {
            std::memcpy(dst + h * head_dim,
                        q_full + (static_cast<size_t>(m) * num_q_heads + h) * (2 * head_dim),
                        static_cast<size_t>(head_dim) * sizeof(half_t));
        }
        std::memcpy(dst + q_dim,          k_in + static_cast<size_t>(m) * kv_dim, static_cast<size_t>(kv_dim) * sizeof(half_t));
        std::memcpy(dst + q_dim + kv_dim, v_in + static_cast<size_t>(m) * kv_dim, static_cast<size_t>(kv_dim) * sizeof(half_t));
    }
}

void qwen4_qsa_apply_gate(
    ExecContext& /*ctx*/,
    half_t*       attn_inout,
    const half_t* q_full,
    int M, int num_q_heads, int head_dim) {
    const int q_dim = num_q_heads * head_dim;
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < num_q_heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                float g = q_full[(static_cast<size_t>(m) * num_q_heads + h) * (2 * head_dim) + head_dim + d].to_float();
                float sig = 1.0f / (1.0f + std::exp(-g));
                size_t off = static_cast<size_t>(m) * q_dim + h * head_dim + d;
                attn_inout[off] = half_t::from_float(attn_inout[off].to_float() * sig);
            }
        }
    }
}

void qwen4_shared_expert_gate_add(
    ExecContext& /*ctx*/,
    const half_t* x_norm,
    const half_t* gate_w,
    const half_t* shared_out,
    half_t*       dst_inout,
    int M, int H) {
    for (int m = 0; m < M; ++m) {
        const half_t* xm = x_norm + static_cast<size_t>(m) * H;
        const half_t* sm = shared_out + static_cast<size_t>(m) * H;
        half_t*       dm = dst_inout + static_cast<size_t>(m) * H;
        float dot = 0.0f;
        for (int i = 0; i < H; ++i) dot += xm[i].to_float() * gate_w[i].to_float();
        float g = 1.0f / (1.0f + std::exp(-dot));
        for (int i = 0; i < H; ++i) {
            dm[i] = half_t::from_float(dm[i].to_float() + sm[i].to_float() * g);
        }
    }
}

void qwen4_ple_postops(
    ExecContext& /*ctx*/,
    half_t*       R_inout,
    const half_t* key_in,
    const half_t* val_in,
    const float*  norm_key,
    const float*  norm_query,
    const float*  norm_conv,
    const float*  conv_w,
    float*        hist_state,
    float*        tmp_buf,
    int M, int H, int hc, int d_conv, int ngram_size, float eps) {

    const int hc_dim    = hc * H;
    const int hist_rows = (d_conv - 1) * ngram_size;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    float* gated_buf  = tmp_buf;
    float* normed_buf = tmp_buf + hc_dim;

    for (int m = 0; m < M; ++m) {
        half_t*       r_m = R_inout + static_cast<size_t>(m) * hc_dim;
        const half_t* k_m = key_in  + static_cast<size_t>(m) * hc_dim;
        const half_t* v_m = val_in  + static_cast<size_t>(m) * H;

        for (int c = 0; c < hc; ++c) {
            int base = c * H;
            float ksq = 0.0f, qsq = 0.0f;
            for (int d = 0; d < H; ++d) {
                float kv = k_m[base + d].to_float();
                float qv = r_m[base + d].to_float();
                ksq += kv * kv;
                qsq += qv * qv;
            }
            float inv_rk = 1.0f / std::sqrt(ksq / static_cast<float>(H) + eps);
            float inv_rq = 1.0f / std::sqrt(qsq / static_cast<float>(H) + eps);
            float dot = 0.0f;
            for (int d = 0; d < H; ++d) {
                dot += (k_m[base + d].to_float() * inv_rk * norm_key[base + d]) *
                       (r_m[base + d].to_float() * inv_rq * norm_query[base + d]);
            }
            float s = dot * inv_sqrt_h;
            float s_srt = (s >= 0.0f ? 1.0f : -1.0f) * std::sqrt(std::max(std::fabs(s), 1e-6f));
            float gate  = 1.0f / (1.0f + std::exp(-s_srt));

            float gsq = 0.0f;
            for (int d = 0; d < H; ++d) {
                float g = v_m[d].to_float() * gate;
                gated_buf[base + d] = g;
                gsq += g * g;
            }
            float inv_rg = 1.0f / std::sqrt(gsq / static_cast<float>(H) + eps);
            for (int d = 0; d < H; ++d) {
                normed_buf[base + d] = gated_buf[base + d] * inv_rg * norm_conv[base + d];
            }
        }
        for (int ch = 0; ch < hc_dim; ++ch) {
            float* hs = hist_state + static_cast<size_t>(ch) * hist_rows;
            const float* kw = conv_w + static_cast<size_t>(ch) * d_conv;
            float cur = normed_buf[ch];
            float conv = 0.0f;
            for (int tap = 0; tap < d_conv - 1; ++tap) conv += hs[tap * ngram_size] * kw[tap];
            conv += cur * kw[d_conv - 1];
            for (int r = 0; r + 1 < hist_rows; ++r) hs[r] = hs[r + 1];
            hs[hist_rows - 1] = cur;
            float silu_c = conv / (1.0f + std::exp(-conv));
            r_m[ch] = half_t::from_float(r_m[ch].to_float() + gated_buf[ch] + silu_c);
        }
    }
}

// ============================================================================
// DFlash2 Parallel Block-Diffusion Draft Kernels (CPU Reference)
// ============================================================================
void dflash2_tap_hc_hidden(
    ExecContext& /*ctx*/,
    const half_t* src_R_or_x,
    half_t*       df_taps,
    int tap_slot, int num_taps, int M, int H, int hc) {
    const float inv_hc = (hc > 1) ? (1.0f / static_cast<float>(hc)) : 1.0f;
    for (int m = 0; m < M; ++m) {
        half_t* dst = df_taps + (static_cast<size_t>(m) * num_taps + tap_slot) * H;
        if (hc <= 1) {
            std::memcpy(dst, src_R_or_x + static_cast<size_t>(m) * H, static_cast<size_t>(H) * sizeof(half_t));
        } else {
            const half_t* r_m = src_R_or_x + static_cast<size_t>(m) * hc * H;
            for (int h = 0; h < H; ++h) {
                float s = 0.0f;
                for (int c = 0; c < hc; ++c) s += r_m[static_cast<size_t>(c) * H + h].to_float();
                dst[h] = half_t::from_float(s * inv_hc);
            }
        }
    }
}

void dflash2_grouped_dynamic_conv_prepare(
    ExecContext& /*ctx*/,
    const half_t* x_norm,
    const float*  conv_base,
    const half_t* conv_proj_out,
    half_t*       y_out,
    int B, int H, int group_size) {
    const int G = H / group_size;
    const float* base_in0 = conv_base + 0 * H;
    const float* base_in1 = conv_base + 1 * H;
    for (int t = 0; t < B; ++t) {
        const half_t* x_cur  = x_norm + static_cast<size_t>(t) * H;
        const half_t* x_prev = (t > 0) ? (x_norm + static_cast<size_t>(t - 1) * H) : nullptr;
        const half_t* proj_t = conv_proj_out + static_cast<size_t>(t) * 4 * G;
        half_t*       y_t    = y_out + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) {
            int g = h / group_size;
            float w0 = base_in0[h] + proj_t[0 * G + g].to_float();
            float w1 = base_in1[h] + proj_t[1 * G + g].to_float();
            float v  = w0 * x_cur[h].to_float();
            if (x_prev) v += w1 * x_prev[h].to_float();
            y_t[h] = half_t::from_float(v);
        }
    }
}

void dflash2_init_block_f32(
    ExecContext& /*ctx*/,
    const half_t* anchor_emb,
    const half_t* mask_emb,
    float*        x_f32_out,
    int B, int H) {
    for (int t = 0; t < B; ++t) {
        const half_t* src = (t == 0) ? anchor_emb : mask_emb;
        float* dst = x_f32_out + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) dst[h] = src[h].to_float();
    }
}

void dflash2_rmsnorm_f32_to_f16(
    ExecContext& /*ctx*/,
    const float*  x_f32,
    const half_t* weight,
    half_t*       y_f16_out,
    int M, int H, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * H;
        half_t*      yr = y_f16_out + static_cast<size_t>(m) * H;
        double sq = 0.0;
        for (int h = 0; h < H; ++h) sq += static_cast<double>(xr[h]) * static_cast<double>(xr[h]);
        float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(H) + static_cast<double>(eps)));
        for (int h = 0; h < H; ++h) {
            yr[h] = half_t::from_float(xr[h] * inv_rms * weight[h].to_float());
        }
    }
}

void dflash2_grouped_dynamic_conv_finish(
    ExecContext& /*ctx*/,
    const half_t* sub_out,
    const float*  conv_base,
    const half_t* conv_proj_out,
    float*        x_res_inout,
    int B, int H, int group_size) {
    const int G = H / group_size;
    const float* base_out0 = conv_base + 2 * H;
    const float* base_out1 = conv_base + 3 * H;
    for (int t = 0; t < B; ++t) {
        const half_t* s_cur  = sub_out + static_cast<size_t>(t) * H;
        const half_t* s_prev = (t > 0) ? (sub_out + static_cast<size_t>(t - 1) * H) : nullptr;
        const half_t* proj_t = conv_proj_out + static_cast<size_t>(t) * 4 * G;
        float*        r_t    = x_res_inout + static_cast<size_t>(t) * H;
        for (int h = 0; h < H; ++h) {
            int g = h / group_size;
            float w0 = base_out0[h] + proj_t[2 * G + g].to_float();
            float w1 = base_out1[h] + proj_t[3 * G + g].to_float();
            float v  = w0 * s_cur[h].to_float();
            if (s_prev) v += w1 * s_prev[h].to_float();
            r_t[h] += v;
        }
    }
}

static void cpu_qk_norm_rope_vec(
    const half_t* src, const half_t* norm_w, float* dst,
    int head_dim, int pos, float rope_theta, float eps) {
    float sq = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
        float v = src[d].to_float();
        dst[d] = v;
        sq += v * v;
    }
    if (norm_w != nullptr) {
        float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(head_dim) + eps);
        for (int d = 0; d < head_dim; ++d) dst[d] = dst[d] * inv_rms * norm_w[d].to_float();
    }
    const int half_d = head_dim / 2;
    for (int d = 0; d < half_d; ++d) {
        float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
        float ang  = static_cast<float>(pos) * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = dst[d], x1 = dst[d + half_d];
        dst[d]          = x0 * c - x1 * s;
        dst[d + half_d] = x0 * s + x1 * c;
    }
}

void dflash2_kv_append_and_rope(
    ExecContext& /*ctx*/,
    const half_t* k_in,
    const half_t* v_in,
    const half_t* k_norm_w,
    half_t*       k_cache_layer,
    half_t*       v_cache_layer,
    int M, int start_pos, const int32_t* dev_start_pos,
    int sliding_window, int num_kv_heads, int head_dim,
    float rope_theta, float eps) {
    const int base_pos = dev_start_pos ? *dev_start_pos : start_pos;
    const int kv_dim   = num_kv_heads * head_dim;
    std::vector<float> tmp(head_dim);
    for (int m = 0; m < M; ++m) {
        const int pos  = base_pos + m;
        const int slot = pos % sliding_window;
        const half_t* km = k_in + static_cast<size_t>(m) * kv_dim;
        const half_t* vm = v_in + static_cast<size_t>(m) * kv_dim;
        half_t* kd = k_cache_layer + static_cast<size_t>(slot) * kv_dim;
        half_t* vd = v_cache_layer + static_cast<size_t>(slot) * kv_dim;
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            cpu_qk_norm_rope_vec(km + kh * head_dim, k_norm_w, tmp.data(), head_dim, pos, rope_theta, eps);
            for (int d = 0; d < head_dim; ++d) kd[kh * head_dim + d] = half_t::from_float(tmp[d]);
        }
        std::memcpy(vd, vm, static_cast<size_t>(kv_dim) * sizeof(half_t));
    }
}

void dflash2_sliding_gqa_attention(
    ExecContext& /*ctx*/,
    const half_t* q_in,
    const half_t* k_blk,
    const half_t* v_blk,
    const half_t* q_norm_w,
    const half_t* k_norm_w,
    const half_t* k_cache_layer,
    const half_t* v_cache_layer,
    half_t*       attn_out,
    int B, int ctx_pos, const int32_t* dev_ctx_pos,
    int sliding_window, int num_q_heads, int num_kv_heads, int head_dim,
    bool causal, float rope_theta, float eps) {
    const int c_pos  = dev_ctx_pos ? *dev_ctx_pos : ctx_pos;
    const int q_dim  = num_q_heads  * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Pre-apply QK-norm + RoPE to ephemeral block K (never written to cache)
    std::vector<float> k_blk_rot(static_cast<size_t>(B) * kv_dim);
    for (int t = 0; t < B; ++t) {
        for (int kh = 0; kh < num_kv_heads; ++kh) {
            cpu_qk_norm_rope_vec(
                k_blk + static_cast<size_t>(t) * kv_dim + kh * head_dim,
                k_norm_w,
                k_blk_rot.data() + static_cast<size_t>(t) * kv_dim + kh * head_dim,
                head_dim, c_pos + t, rope_theta, eps);
        }
    }

    std::vector<float> q_rot(head_dim);
    const int max_ctx_len = std::max(0, std::min(c_pos, sliding_window));
    std::vector<float> scores(static_cast<size_t>(max_ctx_len + B));
    for (int t = 0; t < B; ++t) {
        const int ctx_len = std::max(0, std::min(c_pos, sliding_window - 1 - t));
        const int ctx_start = c_pos - ctx_len;
        const int n_blk = causal ? t + 1 : B;
        const int total_keys = ctx_len + n_blk;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kh = qh / gqa_ratio;
            cpu_qk_norm_rope_vec(
                q_in + static_cast<size_t>(t) * q_dim + qh * head_dim,
                q_norm_w, q_rot.data(), head_dim, c_pos + t, rope_theta, eps);

            float max_s = -1e30f;
            for (int i = 0; i < total_keys; ++i) {
                float dot = 0.0f;
                if (i < ctx_len) {
                    int slot = (ctx_start + i) % sliding_window;
                    const half_t* kp = k_cache_layer + static_cast<size_t>(slot) * kv_dim + kh * head_dim;
                    for (int d = 0; d < head_dim; ++d) dot += q_rot[d] * kp[d].to_float();
                } else {
                    int bt = i - ctx_len;
                    const float* kp = k_blk_rot.data() + static_cast<size_t>(bt) * kv_dim + kh * head_dim;
                    for (int d = 0; d < head_dim; ++d) dot += q_rot[d] * kp[d];
                }
                float s = dot * scale;
                scores[i] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int i = 0; i < total_keys; ++i) {
                scores[i] = std::exp(scores[i] - max_s);
                sum_e += scores[i];
            }
            float inv_sum = 1.0f / sum_e;
            std::vector<float> out_acc(head_dim, 0.0f);
            for (int i = 0; i < total_keys; ++i) {
                float p = scores[i] * inv_sum;
                const half_t* vp = (i < ctx_len)
                    ? (v_cache_layer + static_cast<size_t>((ctx_start + i) % sliding_window) * kv_dim + kh * head_dim)
                    : (v_blk + static_cast<size_t>(i - ctx_len) * kv_dim + kh * head_dim);
                for (int d = 0; d < head_dim; ++d) out_acc[d] += p * vp[d].to_float();
            }
            half_t* dst = attn_out + static_cast<size_t>(t) * q_dim + qh * head_dim;
            for (int d = 0; d < head_dim; ++d) dst[d] = half_t::from_float(out_acc[d]);
        }
    }
}

void dflash2_lm_head_topk(
    ExecContext& ctx,
    const half_t* x_norm,
    const PackedWeightMatrix& lm_head,
    half_t*       logits_scratch,
    float*        /*partial_vals*/,
    int32_t*      /*partial_idxs*/,
    int32_t*      topk_ids_out,
    float*        topk_vals_out,
    int M, int vocab_size, int top_k) {
    linear_forward(ctx, x_norm, lm_head, nullptr, logits_scratch, M);
    for (int m = 0; m < M; ++m) {
        const half_t* row = logits_scratch + static_cast<size_t>(m) * vocab_size;
        std::vector<std::pair<float, int32_t>> top(static_cast<size_t>(top_k), {-1e30f, 0});
        for (int v = 0; v < vocab_size; ++v) {
            float val = row[v].to_float();
            if (val > top.back().first) {
                top.back() = {val, v};
                for (int j = top_k - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                    std::swap(top[j], top[j - 1]);
                }
            }
        }
        for (int k = 0; k < top_k; ++k) {
            topk_vals_out[m * top_k + k] = top[k].first;
            topk_ids_out [m * top_k + k] = top[k].second;
        }
    }
}

static void cpu_load_cb_row(const uint8_t* data, bool is_q8, int tok, int vocab_size, int rank, float* out) {
    int idx = std::clamp(tok, 0, vocab_size - 1);
    if (is_q8) {
        const int nb = rank / 32;
        const uint8_t* row = data + static_cast<size_t>(idx) * nb * 34;
        for (int b = 0; b < nb; ++b) {
            half_t dh;
            std::memcpy(&dh, row + b * 34, 2);
            float d = dh.to_float();
            const int8_t* qs = reinterpret_cast<const int8_t*>(row + b * 34 + 2);
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
        }
    } else {
        const half_t* row = reinterpret_cast<const half_t*>(data) + static_cast<size_t>(idx) * rank;
        for (int r = 0; r < rank; ++r) out[r] = row[r].to_float();
    }
}

void dflash2_candidate_selector(
    ExecContext& /*ctx*/,
    const int32_t* topk_ids,
    const float*   topk_vals,
    const half_t*  sel_h,
    const uint8_t* pred_cb_data,
    bool           pred_is_q8,
    const uint8_t* succ_cb_data,
    bool           succ_is_q8,
    const int32_t* anchor_id_dev,
    int32_t*       draft_ids_out,
    float*         draft_confs_out,
    int num_pos, int top_k, int vocab_size, int rank) {
    std::vector<float> a_vec(rank), b_vec(rank), u_vec(rank);
    std::vector<float> scores(top_k);
    int32_t prev_id = *anchor_id_dev;
    for (int t = 0; t < num_pos; ++t) {
        cpu_load_cb_row(pred_cb_data, pred_is_q8, prev_id, vocab_size, rank, a_vec.data());
        const half_t* ht = sel_h + static_cast<size_t>(t) * rank;
        for (int r = 0; r < rank; ++r) u_vec[r] = a_vec[r] * ht[r].to_float();

        float best_s = -1e30f;
        int best_c = 0;
        for (int c = 0; c < top_k; ++c) {
            int32_t cand = topk_ids[t * top_k + c];
            cpu_load_cb_row(succ_cb_data, succ_is_q8, cand, vocab_size, rank, b_vec.data());
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) dot += u_vec[r] * b_vec[r];
            float s = topk_vals[t * top_k + c] + dot;
            scores[c] = s;
            if (s > best_s) { best_s = s; best_c = c; }
        }
        float sum_e = 0.0f;
        for (int c = 0; c < top_k; ++c) sum_e += std::exp(scores[c] - best_s);
        int32_t chosen = topk_ids[t * top_k + best_c];
        draft_ids_out[t]   = chosen;
        draft_confs_out[t] = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
        prev_id = chosen;
    }
}

} // namespace carbide::kernels

#endif // !CARBIDE_USE_SYCL
