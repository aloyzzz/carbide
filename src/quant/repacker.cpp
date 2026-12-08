#include "carbide/repacker.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace carbide {

namespace {

inline int pad_up(int v, int mult) {
    return ((v + mult - 1) / mult) * mult;
}

} // namespace

PackedWeightMatrix RepackedTensorHost::upload_to_arena(StaticArena& arena, const half_t* bias) const {
    PackedWeightMatrix m;
    m.format        = format;
    m.N             = N;
    m.K             = K;
    m.orig_N        = orig_N;
    m.orig_K        = orig_K;
    m.group_size    = group_size;
    m.bias          = bias;
    m.data_bytes    = data.size();
    m.data_hi_bytes = data_hi.size();
    m.scales_bytes  = scales.size() * sizeof(half_t);
    m.szps_bytes    = szps.size() * sizeof(half_t);

    if (!data.empty()) {
        uint8_t* dst = arena.alloc<uint8_t>(data.size());
        std::memcpy(dst, data.data(), data.size());
        m.data = dst;
    }
    if (!data_hi.empty()) {
        uint8_t* dst = arena.alloc<uint8_t>(data_hi.size());
        std::memcpy(dst, data_hi.data(), data_hi.size());
        m.data_hi = dst;
    }
    if (!scales.empty()) {
        half_t* dst = arena.alloc<half_t>(scales.size());
        std::memcpy(dst, scales.data(), scales.size() * sizeof(half_t));
        m.scales = dst;
    }
    if (!szps.empty()) {
        half_t* dst = arena.alloc<half_t>(szps.size());
        std::memcpy(dst, szps.data(), szps.size() * sizeof(half_t));
        m.szps = dst;
    }
    return m;
}

// ============================================================================
// 1. Lossless GGUF Q4_K -> W4_B60_VNNI2_G32
// ============================================================================
RepackedTensorHost repack_q4_k_to_b60_vnni2_g32(const BlockQ4K* src, int N, int K, const std::string& name) {
    if (K % 256 != 0) {
        throw std::invalid_argument("repack_q4_k_to_b60_vnni2_g32: K must be a multiple of 256");
    }
    const int N_pad = pad_up(N, 16);
    const int K_pad = K;
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 16;
    const int g_tiles = K_pad / 32; // 8 sub-blocks of 32 per 256-superblock
    const int nb_row  = K / 256;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::W4_B60_VNNI2_G32;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 32;

    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 128, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));
    out.szps.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    std::vector<uint8_t> row_q(K);

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        const BlockQ4K* row_blocks = src + static_cast<size_t>(r) * nb_row;

        for (int b_idx = 0; b_idx < nb_row; ++b_idx) {
            const BlockQ4K& b = row_blocks[b_idx];
            const float d    = b.d.to_float();
            const float dmin = b.dmin.to_float();
            const uint8_t* qs = b.qs;

            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, b.scales, sc1, m1);
                get_scale_min_k4(is + 1, b.scales, sc2, m2);

                int g0 = b_idx * 8 + is;
                int g1 = b_idx * 8 + is + 1;
                out.scales[(nt * g_tiles + g0) * 16 + lane] = half_t::from_float(d * sc1);
                out.szps  [(nt * g_tiles + g0) * 16 + lane] = half_t::from_float(-dmin * m1);
                out.scales[(nt * g_tiles + g1) * 16 + lane] = half_t::from_float(d * sc2);
                out.szps  [(nt * g_tiles + g1) * 16 + lane] = half_t::from_float(-dmin * m2);

                const int k_base = b_idx * 256 + j;
                for (int l = 0; l < 32; ++l) {
                    row_q[k_base + l]      = qs[l] & 0x0F;
                    row_q[k_base + 32 + l] = qs[l] >> 4;
                }
                qs += 32;
                is += 2;
            }
        }

        // Pack into zero-shuffle Xe2 VNNI-2 [N/16, K/16, 8(d), 16(n)]
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint8_t* tile_ptr = out.data.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            for (int d_slice = 0; d_slice < 8; ++d_slice) {
                uint8_t q_even = row_q[kt * 16 + 2 * d_slice + 0] & 0x0F;
                uint8_t q_odd  = row_q[kt * 16 + 2 * d_slice + 1] & 0x0F;
                tile_ptr[d_slice * 16 + lane] = static_cast<uint8_t>(q_even | (q_odd << 4));
            }
        }
    }

    return out;
}

// ============================================================================
// 2. Interleaved Gate + Up Lossless Q4_K -> W4_B60_SWIGLU_VNNI2_G32
// ============================================================================
RepackedTensorHost repack_q4_k_swiglu_b60_vnni2_g32(
    const BlockQ4K* gate_src, const BlockQ4K* up_src, int N_ff, int K, const std::string& name) {

    RepackedTensorHost g = repack_q4_k_to_b60_vnni2_g32(gate_src, N_ff, K);
    RepackedTensorHost u = repack_q4_k_to_b60_vnni2_g32(up_src,   N_ff, K);

    const int n_tiles = g.N / 16;
    const int k_tiles = g.K / 16;
    const int g_tiles = g.K / 32;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::W4_B60_SWIGLU_VNNI2_G32;
    out.N          = g.N;
    out.K          = g.K;
    out.orig_N     = N_ff;
    out.orig_K     = K;
    out.group_size = 32;

    out.data.resize(static_cast<size_t>(n_tiles) * k_tiles * 256);
    out.scales.resize(static_cast<size_t>(n_tiles) * g_tiles * 32);
    out.szps.resize(static_cast<size_t>(n_tiles) * g_tiles * 32);

    // Interleave [0..127] = Gate tile, [128..255] = Up tile
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            size_t src_off = (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            size_t dst_off = (static_cast<size_t>(nt) * k_tiles + kt) * 256;
            std::memcpy(out.data.data() + dst_off,       g.data.data() + src_off, 128);
            std::memcpy(out.data.data() + dst_off + 128, u.data.data() + src_off, 128);
        }
        for (int gt = 0; gt < g_tiles; ++gt) {
            size_t src_off = (static_cast<size_t>(nt) * g_tiles + gt) * 16;
            size_t dst_off = (static_cast<size_t>(nt) * g_tiles + gt) * 32;
            std::memcpy(out.scales.data() + dst_off,      g.scales.data() + src_off, 16 * sizeof(half_t));
            std::memcpy(out.scales.data() + dst_off + 16, u.scales.data() + src_off, 16 * sizeof(half_t));
            std::memcpy(out.szps.data()   + dst_off,      g.szps.data()   + src_off, 16 * sizeof(half_t));
            std::memcpy(out.szps.data()   + dst_off + 16, u.szps.data()   + src_off, 16 * sizeof(half_t));
        }
    }

    return out;
}

RepackedTensorHost repack_q4_k_fused_qkv_b60_vnni2_g32(
    const BlockQ4K* q_src, int N_q,
    const BlockQ4K* k_src, int N_k,
    const BlockQ4K* v_src, int N_v,
    int K, const std::string& name) {

    const int nb_row = K / 256;
    const int N_tot  = N_q + N_k + N_v;
    std::vector<BlockQ4K> concat(static_cast<size_t>(N_tot) * nb_row);
    std::memcpy(concat.data(), q_src, static_cast<size_t>(N_q) * nb_row * sizeof(BlockQ4K));
    std::memcpy(concat.data() + static_cast<size_t>(N_q) * nb_row, k_src, static_cast<size_t>(N_k) * nb_row * sizeof(BlockQ4K));
    std::memcpy(concat.data() + static_cast<size_t>(N_q + N_k) * nb_row, v_src, static_cast<size_t>(N_v) * nb_row * sizeof(BlockQ4K));
    return repack_q4_k_to_b60_vnni2_g32(concat.data(), N_tot, K, name);
}

// ============================================================================
// 3. Lossless GGUF Q6_K -> Q6_K_B60_VNNI2 (G = 16, 4b-lo + 2b-hi planes)
// ============================================================================
RepackedTensorHost repack_q6_k_to_b60_vnni2(const BlockQ6K* src, int N, int K, const std::string& name) {
    if (K % 256 != 0) {
        throw std::invalid_argument("repack_q6_k_to_b60_vnni2: K must be a multiple of 256");
    }
    const int N_pad   = pad_up(N, 16);
    const int K_pad   = K;
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 16;
    const int g_tiles = K_pad / 16; // Q6_K has 16 sub-blocks of 16 per 256-superblock
    const int nb_row  = K / 256;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::Q6_K_B60_VNNI2;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 16;

    // Low 4-bit plane:  [N/16, K/16, 8(d), 16(n)] = 128B per 16x16 tile
    // High 2-bit plane: [N/16, K/16, 4(q), 16(n)] =  64B per 16x16 tile (4 x 2-bit values per byte)
    // Scales (SoA):     [N/16, K/16, 16(n)] FP16  =  32B per 16x16 tile
    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 128, 0);
    out.data_hi.assign(static_cast<size_t>(n_tiles) * k_tiles * 64, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    std::vector<uint8_t> row_u6(K); // unsigned [0, 63] representing signed [-32, 31]

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        const BlockQ6K* row_blocks = src + static_cast<size_t>(r) * nb_row;

        for (int b_idx = 0; b_idx < nb_row; ++b_idx) {
            const BlockQ6K& b = row_blocks[b_idx];
            const float d = b.d.to_float();
            const uint8_t* ql = b.ql;
            const uint8_t* qh = b.qh;
            const int8_t*  sc = b.scales;

            for (int g = 0; g < 16; ++g) {
                int gt = b_idx * 16 + g;
                out.scales[(nt * g_tiles + gt) * 16 + lane] = half_t::from_float(d * sc[g]);
            }

            for (int half = 0; half < 2; ++half) {
                const int k_base = b_idx * 256 + half * 128;
                for (int l = 0; l < 32; ++l) {
                    row_u6[k_base + l +  0] = static_cast<uint8_t>((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4));
                    row_u6[k_base + l + 32] = static_cast<uint8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4));
                    row_u6[k_base + l + 64] = static_cast<uint8_t>((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4));
                    row_u6[k_base + l + 96] = static_cast<uint8_t>((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4));
                }
                ql += 64;
                qh += 32;
            }
        }

        // Pack into zero-shuffle VNNI-2 planes
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint8_t* lo_ptr = out.data.data()    + (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            uint8_t* hi_ptr = out.data_hi.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 64;

            for (int d_slice = 0; d_slice < 8; ++d_slice) {
                uint8_t u_even = row_u6[kt * 16 + 2 * d_slice + 0];
                uint8_t u_odd  = row_u6[kt * 16 + 2 * d_slice + 1];
                lo_ptr[d_slice * 16 + lane] = static_cast<uint8_t>((u_even & 0x0F) | ((u_odd & 0x0F) << 4));
            }
            for (int q_slice = 0; q_slice < 4; ++q_slice) {
                uint8_t h0 = (row_u6[kt * 16 + 4 * q_slice + 0] >> 4) & 0x03;
                uint8_t h1 = (row_u6[kt * 16 + 4 * q_slice + 1] >> 4) & 0x03;
                uint8_t h2 = (row_u6[kt * 16 + 4 * q_slice + 2] >> 4) & 0x03;
                uint8_t h3 = (row_u6[kt * 16 + 4 * q_slice + 3] >> 4) & 0x03;
                hi_ptr[q_slice * 16 + lane] = static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
            }
        }
    }

    return out;
}

// ============================================================================
// 4. Lossless GGUF Q8_0 -> Q8_0_B60_VNNI2 & Q8_0_B60_VNNI4
// ============================================================================
RepackedTensorHost repack_q8_0_to_b60_vnni2(const BlockQ8_0* src, int N, int K, const std::string& name) {
    if (K % 32 != 0) {
        throw std::invalid_argument("repack_q8_0_to_b60_vnni2: K must be a multiple of 32");
    }
    const int N_pad   = pad_up(N, 16);
    const int K_pad   = K;
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 16;
    const int g_tiles = K_pad / 32;
    const int nb_row  = K / 32;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::Q8_0_B60_VNNI2;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 32;

    // [N/16, K/16, 16(k_in_tile), 16(n)] = 256B per 16x16 tile (row-major by k within tile for SIMD16)
    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 256, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        const BlockQ8_0* row_blocks = src + static_cast<size_t>(r) * nb_row;

        for (int b_idx = 0; b_idx < nb_row; ++b_idx) {
            out.scales[(nt * g_tiles + b_idx) * 16 + lane] = row_blocks[b_idx].d;
            for (int sub = 0; sub < 2; ++sub) {
                int kt = b_idx * 2 + sub;
                uint8_t* tile_ptr = out.data.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 256;
                for (int k_in = 0; k_in < 16; ++k_in) {
                    tile_ptr[k_in * 16 + lane] = static_cast<uint8_t>(row_blocks[b_idx].qs[sub * 16 + k_in]);
                }
            }
        }
    }

    return out;
}

RepackedTensorHost repack_q8_0_to_b60_vnni4(const BlockQ8_0* src, int N, int K, const std::string& name) {
    if (K % 32 != 0) {
        throw std::invalid_argument("repack_q8_0_to_b60_vnni4: K must be a multiple of 32");
    }
    const int N_pad   = pad_up(N, 16);
    const int K_pad   = K;
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 32; // K_STEP=32 for Xe2 s8 DPAS
    const int g_tiles = K_pad / 32;
    const int nb_row  = K / 32;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::Q8_0_B60_VNNI4;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 32;

    // VNNI-4: [N/16, K/32, 8(d), 16(n), 4(vnni)] = 512B per 32x16 tile
    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 512, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        const BlockQ8_0* row_blocks = src + static_cast<size_t>(r) * nb_row;

        for (int kt = 0; kt < k_tiles; ++kt) {
            out.scales[(nt * g_tiles + kt) * 16 + lane] = row_blocks[kt].d;
            uint8_t* tile_ptr = out.data.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 512;
            for (int d_slice = 0; d_slice < 8; ++d_slice) {
                for (int v = 0; v < 4; ++v) {
                    tile_ptr[(d_slice * 16 + lane) * 4 + v] =
                        static_cast<uint8_t>(row_blocks[kt].qs[d_slice * 4 + v]);
                }
            }
        }
    }

    return out;
}

// ============================================================================
// 5. Standard W4 G=128 & W4A8 VNNI-4 Repackers (Blueprint Section 4.4 & 5.4)
// ============================================================================
RepackedTensorHost repack_w4_g128_to_b60_vnni2(
    const uint8_t* w_int4, const half_t* scales, const half_t* zps,
    int N, int K, const std::string& name) {

    const int N_pad   = pad_up(N, 16);
    const int K_pad   = pad_up(K, 128);
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 16;
    const int g_tiles = K_pad / 128;
    const int src_g   = K / 128;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::W4_B60_VNNI2_G128;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 128;

    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 128, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));
    out.szps.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        for (int g = 0; g < src_g; ++g) {
            float sc = scales[r * src_g + g].to_float();
            float zp = zps[r * src_g + g].to_float();
            out.scales[(nt * g_tiles + g) * 16 + lane] = half_t::from_float(sc);
            out.szps  [(nt * g_tiles + g) * 16 + lane] = half_t::from_float(-zp * sc);
        }
        for (int kt = 0; kt < K / 16; ++kt) {
            uint8_t* tile_ptr = out.data.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            for (int d_slice = 0; d_slice < 8; ++d_slice) {
                uint8_t q_even = w_int4[static_cast<size_t>(r) * K + kt * 16 + 2 * d_slice + 0] & 0x0F;
                uint8_t q_odd  = w_int4[static_cast<size_t>(r) * K + kt * 16 + 2 * d_slice + 1] & 0x0F;
                tile_ptr[d_slice * 16 + lane] = static_cast<uint8_t>(q_even | (q_odd << 4));
            }
        }
    }
    return out;
}

RepackedTensorHost repack_w4_g128_swiglu_b60_vnni2(
    const uint8_t* w_gate, const half_t* s_gate, const half_t* zp_gate,
    const uint8_t* w_up,   const half_t* s_up,   const half_t* zp_up,
    int N_ff, int K, const std::string& name) {

    RepackedTensorHost g = repack_w4_g128_to_b60_vnni2(w_gate, s_gate, zp_gate, N_ff, K);
    RepackedTensorHost u = repack_w4_g128_to_b60_vnni2(w_up,   s_up,   zp_up,   N_ff, K);

    const int n_tiles = g.N / 16;
    const int k_tiles = g.K / 16;
    const int g_tiles = g.K / 128;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::W4_B60_SWIGLU_VNNI2_G128;
    out.N          = g.N;
    out.K          = g.K;
    out.orig_N     = N_ff;
    out.orig_K     = K;
    out.group_size = 128;

    out.data.resize(static_cast<size_t>(n_tiles) * k_tiles * 256);
    out.scales.resize(static_cast<size_t>(n_tiles) * g_tiles * 32);
    out.szps.resize(static_cast<size_t>(n_tiles) * g_tiles * 32);

    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            size_t src_off = (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            size_t dst_off = (static_cast<size_t>(nt) * k_tiles + kt) * 256;
            std::memcpy(out.data.data() + dst_off,       g.data.data() + src_off, 128);
            std::memcpy(out.data.data() + dst_off + 128, u.data.data() + src_off, 128);
        }
        for (int gt = 0; gt < g_tiles; ++gt) {
            size_t src_off = (static_cast<size_t>(nt) * g_tiles + gt) * 16;
            size_t dst_off = (static_cast<size_t>(nt) * g_tiles + gt) * 32;
            std::memcpy(out.scales.data() + dst_off,      g.scales.data() + src_off, 16 * sizeof(half_t));
            std::memcpy(out.scales.data() + dst_off + 16, u.scales.data() + src_off, 16 * sizeof(half_t));
            std::memcpy(out.szps.data()   + dst_off,      g.szps.data()   + src_off, 16 * sizeof(half_t));
            std::memcpy(out.szps.data()   + dst_off + 16, u.szps.data()   + src_off, 16 * sizeof(half_t));
        }
    }
    return out;
}

RepackedTensorHost repack_w4_to_b60_vnni4(
    const int8_t* w_sym_i4, const half_t* scales, int N, int K, int group_size,
    const std::string& name) {

    const int N_pad   = pad_up(N, 16);
    const int K_pad   = pad_up(K, group_size);
    const int n_tiles = N_pad / 16;
    const int k_tiles = K_pad / 32; // K_STEP=32 for s8 DPAS
    const int g_tiles = K_pad / group_size;
    const int src_g   = K / group_size;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = (group_size == 32) ? QuantFormat::W4A8_B60_VNNI4_G32 : QuantFormat::W4A8_B60_VNNI4_G128;
    out.N          = N_pad;
    out.K          = K_pad;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = group_size;

    // VNNI-4 INT4: [N/16, K/32, 8(d), 16(n), 2(bytes)] = 256B per 32x16 tile
    out.data.assign(static_cast<size_t>(n_tiles) * k_tiles * 256, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * g_tiles * 16, half_t::from_float(0.0f));

    for (int r = 0; r < N; ++r) {
        const int nt   = r / 16;
        const int lane = r % 16;
        for (int g = 0; g < src_g; ++g) {
            out.scales[(nt * g_tiles + g) * 16 + lane] = scales[r * src_g + g];
        }
        for (int kt = 0; kt < K / 32; ++kt) {
            uint8_t* tile_ptr = out.data.data() + (static_cast<size_t>(nt) * k_tiles + kt) * 256;
            for (int d_slice = 0; d_slice < 8; ++d_slice) {
                // Pack 4 consecutive signed 4-bit weights (two's complement nibbles) into 2 bytes
                uint8_t q0 = static_cast<uint8_t>(w_sym_i4[static_cast<size_t>(r) * K + kt * 32 + d_slice * 4 + 0]) & 0x0F;
                uint8_t q1 = static_cast<uint8_t>(w_sym_i4[static_cast<size_t>(r) * K + kt * 32 + d_slice * 4 + 1]) & 0x0F;
                uint8_t q2 = static_cast<uint8_t>(w_sym_i4[static_cast<size_t>(r) * K + kt * 32 + d_slice * 4 + 2]) & 0x0F;
                uint8_t q3 = static_cast<uint8_t>(w_sym_i4[static_cast<size_t>(r) * K + kt * 32 + d_slice * 4 + 3]) & 0x0F;
                tile_ptr[(d_slice * 16 + lane) * 2 + 0] = static_cast<uint8_t>(q0 | (q1 << 4));
                tile_ptr[(d_slice * 16 + lane) * 2 + 1] = static_cast<uint8_t>(q2 | (q3 << 4));
            }
        }
    }
    return out;
}

// ============================================================================
// 6. .b60w4 Page-Aligned Binary Container (4 KB aligned blobs)
// ============================================================================
namespace {

struct B60W4Header {
    uint64_t magic;
    uint32_t version;
    uint32_t arch;
    uint32_t quant_profile;
    uint32_t num_tensors;
    int32_t  vocab_size;
    int32_t  hidden_size;
    int32_t  intermediate_size;
    int32_t  num_layers;
    int32_t  num_q_heads;
    int32_t  num_kv_heads;
    int32_t  head_dim;
    int32_t  max_seq_len;
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t flags; // bit0=qkv_bias, bit1=qk_norm, bit2=zero_centered_norm
    int32_t  num_experts;
    int32_t  num_experts_per_tok;
    int32_t  moe_intermediate_size;
};

struct B60W4TensorEntry {
    uint32_t name_len;
    uint32_t format;
    int32_t  N;
    int32_t  K;
    int32_t  orig_N;
    int32_t  orig_K;
    int32_t  group_size;
    uint64_t data_bytes;
    uint64_t data_hi_bytes;
    uint64_t scales_bytes;
    uint64_t szps_bytes;
    uint64_t blob_offset; // 4 KB aligned file offset
};

void write_pad_4k(std::ofstream& ofs) {
    auto pos = static_cast<size_t>(ofs.tellp());
    size_t rem = pos % b60::PAGE_ALIGN_BYTES;
    if (rem != 0) {
        std::vector<char> zeros(b60::PAGE_ALIGN_BYTES - rem, 0);
        ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
}

} // namespace

bool save_b60w4_container(
    const std::string& path,
    const QwenModelConfig& cfg,
    const std::vector<RepackedTensorHost>& tensors,
    std::string& err_out) {

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err_out = "Failed to open output .b60w4 file: " + path;
        return false;
    }

    B60W4Header hdr{};
    hdr.magic                 = B60W4_MAGIC;
    hdr.version               = B60W4_VERSION;
    hdr.arch                  = static_cast<uint32_t>(cfg.arch);
    hdr.quant_profile         = static_cast<uint32_t>(cfg.quant_profile);
    hdr.num_tensors           = static_cast<uint32_t>(tensors.size());
    hdr.vocab_size            = cfg.vocab_size;
    hdr.hidden_size           = cfg.hidden_size;
    hdr.intermediate_size     = cfg.intermediate_size;
    hdr.num_layers            = cfg.num_layers;
    hdr.num_q_heads           = cfg.num_q_heads;
    hdr.num_kv_heads          = cfg.num_kv_heads;
    hdr.head_dim              = cfg.head_dim;
    hdr.max_seq_len           = cfg.max_seq_len;
    hdr.rms_norm_eps          = cfg.rms_norm_eps;
    hdr.rope_theta            = cfg.rope_theta;
    hdr.flags                 = (cfg.has_qkv_bias ? 1u : 0u) |
                                (cfg.has_qk_norm ? 2u : 0u) |
                                (cfg.zero_centered_norm ? 4u : 0u);
    hdr.num_experts           = cfg.num_experts;
    hdr.num_experts_per_tok   = cfg.num_experts_per_tok;
    hdr.moe_intermediate_size = cfg.moe_intermediate_size;

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    // Reserve directory space, write names, then backfill exact 4KB-aligned offsets
    std::vector<B60W4TensorEntry> entries(tensors.size());
    auto dir_pos = ofs.tellp();
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        entries[i].name_len      = static_cast<uint32_t>(t.name.size());
        entries[i].format        = static_cast<uint32_t>(t.format);
        entries[i].N             = t.N;
        entries[i].K             = t.K;
        entries[i].orig_N        = t.orig_N;
        entries[i].orig_K        = t.orig_K;
        entries[i].group_size    = t.group_size;
        entries[i].data_bytes    = t.data.size();
        entries[i].data_hi_bytes = t.data_hi.size();
        entries[i].scales_bytes  = t.scales.size() * sizeof(half_t);
        entries[i].szps_bytes    = t.szps.size() * sizeof(half_t);
        entries[i].blob_offset   = 0;
        ofs.write(reinterpret_cast<const char*>(&entries[i]), sizeof(B60W4TensorEntry));
        ofs.write(t.name.data(), static_cast<std::streamsize>(t.name.size()));
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        write_pad_4k(ofs);
        entries[i].blob_offset = static_cast<uint64_t>(ofs.tellp());
        const auto& t = tensors[i];
        if (!t.data.empty())    ofs.write(reinterpret_cast<const char*>(t.data.data()),    static_cast<std::streamsize>(t.data.size()));
        if (!t.data_hi.empty()) ofs.write(reinterpret_cast<const char*>(t.data_hi.data()), static_cast<std::streamsize>(t.data_hi.size()));
        if (!t.scales.empty())  ofs.write(reinterpret_cast<const char*>(t.scales.data()),  static_cast<std::streamsize>(t.scales.size() * sizeof(half_t)));
        if (!t.szps.empty())    ofs.write(reinterpret_cast<const char*>(t.szps.data()),    static_cast<std::streamsize>(t.szps.size() * sizeof(half_t)));
    }

    // Rewrite directory with exact blob offsets
    ofs.seekp(dir_pos);
    for (size_t i = 0; i < tensors.size(); ++i) {
        ofs.write(reinterpret_cast<const char*>(&entries[i]), sizeof(B60W4TensorEntry));
        ofs.seekp(static_cast<std::streamoff>(tensors[i].name.size()), std::ios::cur);
    }

    return ofs.good();
}

bool load_b60w4_container(
    const std::string& path,
    QwenModelConfig& cfg_out,
    std::vector<RepackedTensorHost>& tensors_out,
    std::string& err_out) {

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err_out = "Failed to open .b60w4 file: " + path;
        return false;
    }

    B60W4Header hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != B60W4_MAGIC || hdr.version != B60W4_VERSION) {
        err_out = "Invalid .b60w4 magic or version";
        return false;
    }

    cfg_out.arch                  = static_cast<QwenArch>(hdr.arch);
    cfg_out.quant_profile         = static_cast<QuantProfile>(hdr.quant_profile);
    cfg_out.vocab_size            = hdr.vocab_size;
    cfg_out.hidden_size           = hdr.hidden_size;
    cfg_out.intermediate_size     = hdr.intermediate_size;
    cfg_out.num_layers            = hdr.num_layers;
    cfg_out.num_q_heads           = hdr.num_q_heads;
    cfg_out.num_kv_heads          = hdr.num_kv_heads;
    cfg_out.head_dim              = hdr.head_dim;
    cfg_out.max_seq_len           = hdr.max_seq_len;
    cfg_out.rms_norm_eps          = hdr.rms_norm_eps;
    cfg_out.rope_theta            = hdr.rope_theta;
    cfg_out.has_qkv_bias          = (hdr.flags & 1u) != 0;
    cfg_out.has_qk_norm           = (hdr.flags & 2u) != 0;
    cfg_out.zero_centered_norm    = (hdr.flags & 4u) != 0;
    cfg_out.num_experts           = hdr.num_experts;
    cfg_out.num_experts_per_tok   = hdr.num_experts_per_tok;
    cfg_out.moe_intermediate_size = hdr.moe_intermediate_size;

    std::vector<B60W4TensorEntry> entries(hdr.num_tensors);
    tensors_out.clear();
    tensors_out.resize(hdr.num_tensors);

    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        ifs.read(reinterpret_cast<char*>(&entries[i]), sizeof(B60W4TensorEntry));
        tensors_out[i].name.resize(entries[i].name_len);
        ifs.read(tensors_out[i].name.data(), entries[i].name_len);
        tensors_out[i].format     = static_cast<QuantFormat>(entries[i].format);
        tensors_out[i].N          = entries[i].N;
        tensors_out[i].K          = entries[i].K;
        tensors_out[i].orig_N     = entries[i].orig_N;
        tensors_out[i].orig_K     = entries[i].orig_K;
        tensors_out[i].group_size = entries[i].group_size;
    }

    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        ifs.seekg(static_cast<std::streamoff>(entries[i].blob_offset));
        auto& t = tensors_out[i];
        if (entries[i].data_bytes > 0) {
            t.data.resize(entries[i].data_bytes);
            ifs.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(entries[i].data_bytes));
        }
        if (entries[i].data_hi_bytes > 0) {
            t.data_hi.resize(entries[i].data_hi_bytes);
            ifs.read(reinterpret_cast<char*>(t.data_hi.data()), static_cast<std::streamsize>(entries[i].data_hi_bytes));
        }
        if (entries[i].scales_bytes > 0) {
            t.scales.resize(entries[i].scales_bytes / sizeof(half_t));
            ifs.read(reinterpret_cast<char*>(t.scales.data()), static_cast<std::streamsize>(entries[i].scales_bytes));
        }
        if (entries[i].szps_bytes > 0) {
            t.szps.resize(entries[i].szps_bytes / sizeof(half_t));
            ifs.read(reinterpret_cast<char*>(t.szps.data()), static_cast<std::streamsize>(entries[i].szps_bytes));
        }
    }

    return ifs.good();
}

bool convert_gguf_to_b60w4(
    const std::string& gguf_path,
    const std::string& out_b60w4_path,
    std::string& err_out) {

    GGUFFile gguf;
    if (!gguf.open(gguf_path, err_out)) return false;

    QwenModelConfig cfg = gguf.extract_model_config();
    std::vector<RepackedTensorHost> out_tensors;
    out_tensors.reserve(gguf.tensors.size());

    // Track paired ffn_gate + ffn_up for interleaved SwiGLU fusion when both are Q4_K
    std::unordered_map<std::string, bool> consumed;

    for (int l = 0; l < cfg.num_layers; ++l) {
        std::string g_name = "blk." + std::to_string(l) + ".ffn_gate.weight";
        std::string u_name = "blk." + std::to_string(l) + ".ffn_up.weight";
        const auto* gt = gguf.find_tensor(g_name);
        const auto* ut = gguf.find_tensor(u_name);
        if (gt && ut && gt->type == GGMLType::Q4_K && ut->type == GGMLType::Q4_K &&
            gt->dims.size() == 2 && ut->dims.size() == 2 &&
            gt->dims[0] == ut->dims[0] && gt->dims[1] == ut->dims[1]) {
            int K = static_cast<int>(gt->dims[0]);
            int N = static_cast<int>(gt->dims[1]);
            out_tensors.push_back(repack_q4_k_swiglu_b60_vnni2_g32(
                reinterpret_cast<const BlockQ4K*>(gguf.tensor_data(*gt)),
                reinterpret_cast<const BlockQ4K*>(gguf.tensor_data(*ut)),
                N, K, "blk." + std::to_string(l) + ".ffn_gate_up.b60"));
            consumed[g_name] = true;
            consumed[u_name] = true;
        }
    }

    for (const auto& t : gguf.tensors) {
        if (consumed.count(t.name)) continue;
        const uint8_t* ptr = gguf.tensor_data(t);
        if (t.dims.size() == 2) {
            int K = static_cast<int>(t.dims[0]);
            int N = static_cast<int>(t.dims[1]);
            if (t.type == GGMLType::Q4_K && K % 256 == 0) {
                out_tensors.push_back(repack_q4_k_to_b60_vnni2_g32(
                    reinterpret_cast<const BlockQ4K*>(ptr), N, K, t.name));
                continue;
            }
            if (t.type == GGMLType::Q6_K && K % 256 == 0) {
                out_tensors.push_back(repack_q6_k_to_b60_vnni2(
                    reinterpret_cast<const BlockQ6K*>(ptr), N, K, t.name));
                continue;
            }
            if (t.type == GGMLType::Q8_0 && K % 32 == 0) {
                out_tensors.push_back(repack_q8_0_to_b60_vnni2(
                    reinterpret_cast<const BlockQ8_0*>(ptr), N, K, t.name));
                continue;
            }
        }

        // Preserve 1D norms/biases or F16/F32 tensors directly
        RepackedTensorHost raw;
        raw.name       = t.name;
        raw.format     = (t.type == GGMLType::F16) ? QuantFormat::F16 : QuantFormat::F32;
        raw.K          = t.dims.empty() ? 0 : static_cast<int>(t.dims[0]);
        raw.N          = (t.dims.size() >= 2) ? static_cast<int>(t.dims[1]) : 1;
        raw.orig_K     = raw.K;
        raw.orig_N     = raw.N;
        raw.group_size = 1;
        raw.data.assign(ptr, ptr + t.byte_size);
        out_tensors.push_back(std::move(raw));
    }

    return save_b60w4_container(out_b60w4_path, cfg, out_tensors, err_out);
}

} // namespace carbide
