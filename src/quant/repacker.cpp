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
        arena.copy_from_host(dst, data.data(), data.size());
        m.data = dst;
    }
    if (!data_hi.empty()) {
        uint8_t* dst = arena.alloc<uint8_t>(data_hi.size());
        arena.copy_from_host(dst, data_hi.data(), data_hi.size());
        m.data_hi = dst;
    }
    if (!scales.empty()) {
        half_t* dst = arena.alloc<half_t>(scales.size());
        arena.copy_from_host(dst, scales.data(), scales.size() * sizeof(half_t));
        m.scales = dst;
    }
    if (!szps.empty()) {
        half_t* dst = arena.alloc<half_t>(szps.size());
        arena.copy_from_host(dst, szps.data(), szps.size() * sizeof(half_t));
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
    // Compact lossless Q4_K super-block metadata (0.578125 B/w vs 0.625 B/w, -37.5% metadata / -7.5% total):
    //   scales  = [n_tiles, nb_row, 16] FP16 super-block d
    //   szps    = [n_tiles, nb_row, 16] FP16 super-block -dmin
    //   data_hi = [n_tiles, g_tiles, 32] uint8 ([sc_q[16], m_q[16]] per 32-weight group)
    out.data_hi.assign(static_cast<size_t>(n_tiles) * g_tiles * 32, 0);
    out.scales.assign(static_cast<size_t>(n_tiles) * nb_row * 16, half_t::from_float(0.0f));
    out.szps.assign(static_cast<size_t>(n_tiles) * nb_row * 16, half_t::from_float(0.0f));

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

            const size_t sb_off = (static_cast<size_t>(nt) * nb_row + b_idx) * 16 + lane;
            out.scales[sb_off] = half_t::from_float(d);
            out.szps[sb_off]   = half_t::from_float(-dmin);

            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, b.scales, sc1, m1);
                get_scale_min_k4(is + 1, b.scales, sc2, m2);

                int g0 = b_idx * 8 + is;
                int g1 = b_idx * 8 + is + 1;
                const size_t m0 = (static_cast<size_t>(nt) * g_tiles + g0) * 32;
                const size_t m1_off = (static_cast<size_t>(nt) * g_tiles + g1) * 32;
                out.data_hi[m0 + lane]          = sc1;
                out.data_hi[m0 + 16 + lane]     = m1;
                out.data_hi[m1_off + lane]      = sc2;
                out.data_hi[m1_off + 16 + lane] = m2;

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
    const int nb_row  = g.K / 256;

    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::W4_B60_SWIGLU_VNNI2_G32;
    out.N          = g.N;
    out.K          = g.K;
    out.orig_N     = N_ff;
    out.orig_K     = K;
    out.group_size = 32;

    out.data.resize(static_cast<size_t>(n_tiles) * k_tiles * 256);
    out.data_hi.resize(static_cast<size_t>(n_tiles) * g_tiles * 64);
    out.scales.resize(static_cast<size_t>(n_tiles) * nb_row * 32);
    out.szps.resize(static_cast<size_t>(n_tiles) * nb_row * 32);

    // Interleave [0..127] = Gate tile, [128..255] = Up tile
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            size_t src_off = (static_cast<size_t>(nt) * k_tiles + kt) * 128;
            size_t dst_off = (static_cast<size_t>(nt) * k_tiles + kt) * 256;
            std::memcpy(out.data.data() + dst_off,       g.data.data() + src_off, 128);
            std::memcpy(out.data.data() + dst_off + 128, u.data.data() + src_off, 128);
        }
        for (int gt = 0; gt < g_tiles; ++gt) {
            size_t src_off = (static_cast<size_t>(nt) * g_tiles + gt) * 32;
            size_t dst_off = (static_cast<size_t>(nt) * g_tiles + gt) * 64;
            std::memcpy(out.data_hi.data() + dst_off,      g.data_hi.data() + src_off, 32);
            std::memcpy(out.data_hi.data() + dst_off + 32, u.data_hi.data() + src_off, 32);
        }
        for (int sb = 0; sb < nb_row; ++sb) {
            size_t src_off = (static_cast<size_t>(nt) * nb_row + sb) * 16;
            size_t dst_off = (static_cast<size_t>(nt) * nb_row + sb) * 32;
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
// 5b. Universal GGUF Matrix / 3D Expert Slice Repackers (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, BF16, F16, F32)
// ============================================================================
size_t ggml_matrix_slice_bytes(GGMLType type, int N, int K) {
    uint64_t elems = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    switch (type) {
        case GGMLType::F32:    return elems * 4;
        case GGMLType::F16:
        case GGMLType::BF16:   return elems * 2;
        case GGMLType::Q4_K:   return (elems / 256) * sizeof(BlockQ4K);
        case GGMLType::Q5_K:   return (elems / 256) * sizeof(BlockQ5K);
        case GGMLType::Q6_K:   return (elems / 256) * sizeof(BlockQ6K);
        case GGMLType::Q8_0:   return (elems / 32)  * sizeof(BlockQ8_0);
        case GGMLType::IQ4_NL: return (elems / 32)  * sizeof(BlockIQ4NL);
        case GGMLType::IQ4_XS: return (elems / 256) * sizeof(BlockIQ4XS);
        default:               return elems * 2;
    }
}

std::vector<half_t> load_gguf_vec_as_fp16(const uint8_t* raw_data, GGMLType type, int len) {
    std::vector<half_t> out(len);
    if (type == GGMLType::F16) {
        std::memcpy(out.data(), raw_data, static_cast<size_t>(len) * sizeof(half_t));
    } else if (type == GGMLType::F32) {
        const auto* src = reinterpret_cast<const float*>(raw_data);
        for (int i = 0; i < len; ++i) out[i] = half_t::from_float(src[i]);
    } else if (type == GGMLType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_data);
        for (int i = 0; i < len; ++i) out[i] = half_t::from_float(bf16_to_float(src[i]));
    }
    return out;
}

RepackedTensorHost repack_gguf_matrix_to_b60(
    const uint8_t* raw_data, GGMLType type, int N, int K, const std::string& name) {

    if (type == GGMLType::Q4_K && K % 256 == 0) {
        return repack_q4_k_to_b60_vnni2_g32(reinterpret_cast<const BlockQ4K*>(raw_data), N, K, name);
    }
    if (type == GGMLType::Q6_K && K % 256 == 0) {
        return repack_q6_k_to_b60_vnni2(reinterpret_cast<const BlockQ6K*>(raw_data), N, K, name);
    }
    if (type == GGMLType::Q8_0 && K % 32 == 0) {
        return repack_q8_0_to_b60_vnni2(reinterpret_cast<const BlockQ8_0*>(raw_data), N, K, name);
    }
    if (type == GGMLType::Q5_K && K % 256 == 0) {
        // Pack Q5_K -> W4_B60_VNNI2_G32 (0.625 B/w) so 40-layer Qwen4-35B-A3B fits inside 24 GB B60 VRAM
        const int nb = K / 256;
        const auto* src = reinterpret_cast<const BlockQ5K*>(raw_data);
        std::vector<float> row_f32(K);
        std::vector<BlockQ4K> q4_blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            dequantize_row_q5_k(src + static_cast<size_t>(r) * nb, row_f32.data(), K);
            quantize_row_q4_k(row_f32.data(), q4_blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        return repack_q4_k_to_b60_vnni2_g32(q4_blocks.data(), N, K, name);
    }
    if (type == GGMLType::IQ4_XS && K % 256 == 0) {
        // Pack IQ4_XS into compact zero-spill W4_B60_VNNI2_G32 (0.578125 B/w, matches shared_bundled experts!)
        const int nb = K / 256;
        std::vector<float> row_f32(K);
        std::vector<BlockQ4K> q4_blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4XS*>(raw_data) + static_cast<size_t>(r) * nb, row_f32.data(), K);
            quantize_row_q4_k(row_f32.data(), q4_blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        return repack_q4_k_to_b60_vnni2_g32(q4_blocks.data(), N, K, name);
    }
    if (type == GGMLType::IQ4_NL && K % 256 == 0) {
        // Re-pack LUT-based IQ4_NL into zero-shuffle W4_B60_VNNI2_G32 (eliminates Xe2 LUT stalls)
        const int nb = K / 256;
        std::vector<float> row_f32(K);
        std::vector<BlockQ4K> q4_blocks(static_cast<size_t>(N) * nb);
        for (int r = 0; r < N; ++r) {
            dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(raw_data) + static_cast<size_t>(r) * (K / 32), row_f32.data(), K);
            quantize_row_q4_k(row_f32.data(), q4_blocks.data() + static_cast<size_t>(r) * nb, K);
        }
        return repack_q4_k_to_b60_vnni2_g32(q4_blocks.data(), N, K, name);
    }

    // F32, BF16, or F16 -> dense F16 [N, K]
    RepackedTensorHost out;
    out.name       = name;
    out.format     = QuantFormat::F16;
    out.N          = N;
    out.K          = K;
    out.orig_N     = N;
    out.orig_K     = K;
    out.group_size = 1;
    out.data.resize(static_cast<size_t>(N) * K * sizeof(half_t));
    auto* dst = reinterpret_cast<half_t*>(out.data.data());

    if (type == GGMLType::F16) {
        std::memcpy(dst, raw_data, out.data.size());
    } else if (type == GGMLType::F32) {
        const auto* src = reinterpret_cast<const float*>(raw_data);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) dst[i] = half_t::from_float(src[i]);
    } else if (type == GGMLType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw_data);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) dst[i] = half_t::from_float(bf16_to_float(src[i]));
    }
    return out;
}

RepackedTensorHost repack_gguf_swiglu_to_b60(
    const uint8_t* gate_raw, GGMLType gate_type,
    const uint8_t* up_raw,   GGMLType up_type,
    int N_ff, int K, const std::string& name) {

    if (gate_type == GGMLType::Q4_K && up_type == GGMLType::Q4_K && K % 256 == 0) {
        return repack_q4_k_swiglu_b60_vnni2_g32(
            reinterpret_cast<const BlockQ4K*>(gate_raw),
            reinterpret_cast<const BlockQ4K*>(up_raw),
            N_ff, K, name);
    }
    // Convert arbitrary pair (including IQ4_XS, Q5_K, Q8_0) -> BlockQ4K -> compact zero-spill W4_B60_SWIGLU_VNNI2_G32
    // so all 40/40 trunk layers keep shared_bundled=true and avoid G128 register spills!
    const int nb = K / 256;
    std::vector<BlockQ4K> bg(static_cast<size_t>(N_ff) * nb);
    std::vector<BlockQ4K> bu(static_cast<size_t>(N_ff) * nb);
    std::vector<float> row_f32(K);

    auto to_q4k = [&](const uint8_t* raw, GGMLType t, std::vector<BlockQ4K>& dst) {
        if (t == GGMLType::Q4_K) {
            std::memcpy(dst.data(), raw, dst.size() * sizeof(BlockQ4K));
            return;
        }
        for (int r = 0; r < N_ff; ++r) {
            if (t == GGMLType::IQ4_XS) {
                dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4XS*>(raw) + static_cast<size_t>(r) * nb, row_f32.data(), K);
            } else if (t == GGMLType::Q8_0) {
                dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(raw) + static_cast<size_t>(r) * (K / 32), row_f32.data(), K);
            } else if (t == GGMLType::Q6_K) {
                dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(raw) + static_cast<size_t>(r) * nb, row_f32.data(), K);
            } else if (t == GGMLType::Q5_K) {
                dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(raw) + static_cast<size_t>(r) * nb, row_f32.data(), K);
            } else if (t == GGMLType::F16) {
                const auto* h = reinterpret_cast<const half_t*>(raw) + static_cast<size_t>(r) * K;
                for (int k = 0; k < K; ++k) row_f32[k] = h[k].to_float();
            } else if (t == GGMLType::BF16) {
                const auto* bf = reinterpret_cast<const uint16_t*>(raw) + static_cast<size_t>(r) * K;
                for (int k = 0; k < K; ++k) row_f32[k] = bf16_to_float(bf[k]);
            } else {
                std::memcpy(row_f32.data(), reinterpret_cast<const float*>(raw) + static_cast<size_t>(r) * K, K * sizeof(float));
            }
            quantize_row_q4_k(row_f32.data(), dst.data() + static_cast<size_t>(r) * nb, K);
        }
    };

    to_q4k(gate_raw, gate_type, bg);
    to_q4k(up_raw,   up_type,   bu);
    return repack_q4_k_swiglu_b60_vnni2_g32(bg.data(), bu.data(), N_ff, K, name);
}

static void dequantize_gguf_row_to_f32(
    const uint8_t* raw, GGMLType t, int row, int K, float* out) {
    const int nb256 = K / 256;
    if (t == GGMLType::IQ4_XS) {
        dequantize_row_iq4_xs(reinterpret_cast<const BlockIQ4XS*>(raw) + static_cast<size_t>(row) * nb256, out, K);
    } else if (t == GGMLType::IQ4_NL) {
        dequantize_row_iq4_nl(reinterpret_cast<const BlockIQ4NL*>(raw) + static_cast<size_t>(row) * (K / 32), out, K);
    } else if (t == GGMLType::Q4_K) {
        dequantize_row_q4_k(reinterpret_cast<const BlockQ4K*>(raw) + static_cast<size_t>(row) * nb256, out, K);
    } else if (t == GGMLType::Q5_K) {
        dequantize_row_q5_k(reinterpret_cast<const BlockQ5K*>(raw) + static_cast<size_t>(row) * nb256, out, K);
    } else if (t == GGMLType::Q6_K) {
        dequantize_row_q6_k(reinterpret_cast<const BlockQ6K*>(raw) + static_cast<size_t>(row) * nb256, out, K);
    } else if (t == GGMLType::Q8_0) {
        dequantize_row_q8_0(reinterpret_cast<const BlockQ8_0*>(raw) + static_cast<size_t>(row) * (K / 32), out, K);
    } else if (t == GGMLType::F16) {
        const auto* h = reinterpret_cast<const half_t*>(raw) + static_cast<size_t>(row) * K;
        for (int k = 0; k < K; ++k) out[k] = h[k].to_float();
    } else if (t == GGMLType::BF16) {
        const auto* bf = reinterpret_cast<const uint16_t*>(raw) + static_cast<size_t>(row) * K;
        for (int k = 0; k < K; ++k) out[k] = bf16_to_float(bf[k]);
    } else {
        std::memcpy(out, reinterpret_cast<const float*>(raw) + static_cast<size_t>(row) * K, static_cast<size_t>(K) * sizeof(float));
    }
}

static void quantize_gguf_matrix_to_w4_g128_arrays(
    const uint8_t* raw, GGMLType type, int N, int K,
    std::vector<uint8_t>& w_int4, std::vector<half_t>& scales, std::vector<half_t>& zps) {
    const int n_groups = K / 128;
    w_int4.resize(static_cast<size_t>(N) * K);
    scales.resize(static_cast<size_t>(N) * n_groups);
    zps.resize(static_cast<size_t>(N) * n_groups);
    std::vector<float> row_f32(K);

    for (int r = 0; r < N; ++r) {
        dequantize_gguf_row_to_f32(raw, type, r, K, row_f32.data());
        for (int g = 0; g < n_groups; ++g) {
            const float* grp = row_f32.data() + g * 128;
            float mn = grp[0], mx = grp[0];
            for (int i = 1; i < 128; ++i) {
                if (grp[i] < mn) mn = grp[i];
                if (grp[i] > mx) mx = grp[i];
            }
            float sc = (mx - mn) / 15.0f;
            float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            float zp = (sc > 1e-12f) ? (-mn * inv_sc) : 0.0f;
            scales[static_cast<size_t>(r) * n_groups + g] = half_t::from_float(sc);
            zps   [static_cast<size_t>(r) * n_groups + g] = half_t::from_float(zp);
            uint8_t* dst = w_int4.data() + static_cast<size_t>(r) * K + g * 128;
            for (int i = 0; i < 128; ++i) {
                int q = static_cast<int>(std::lround((grp[i] - mn) * inv_sc));
                if (q < 0) q = 0;
                if (q > 15) q = 15;
                dst[i] = static_cast<uint8_t>(q);
            }
        }
    }
}

RepackedTensorHost repack_gguf_matrix_to_b60_w4_g128(
    const uint8_t* raw_data, GGMLType type, int N, int K, const std::string& name) {
    std::vector<uint8_t> w_int4;
    std::vector<half_t> scales, zps;
    quantize_gguf_matrix_to_w4_g128_arrays(raw_data, type, N, K, w_int4, scales, zps);
    return repack_w4_g128_to_b60_vnni2(w_int4.data(), scales.data(), zps.data(), N, K, name);
}

RepackedTensorHost repack_gguf_swiglu_to_b60_w4_g128(
    const uint8_t* gate_raw, GGMLType gate_type,
    const uint8_t* up_raw,   GGMLType up_type,
    int N_ff, int K, const std::string& name) {
    std::vector<uint8_t> wg, wu;
    std::vector<half_t> sg, zg, su, zu;
    quantize_gguf_matrix_to_w4_g128_arrays(gate_raw, gate_type, N_ff, K, wg, sg, zg);
    quantize_gguf_matrix_to_w4_g128_arrays(up_raw,   up_type,   N_ff, K, wu, su, zu);
    return repack_w4_g128_swiglu_b60_vnni2(wg.data(), sg.data(), zg.data(), wu.data(), su.data(), zu.data(), N_ff, K, name);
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

struct B60W4ExtV2 {
    int32_t  gdn_num_k_heads;
    int32_t  gdn_num_v_heads;
    int32_t  gdn_head_dim;
    int32_t  gdn_conv_kernel;
    int32_t  hc_count;
    int32_t  hc_lowrank;
    int32_t  ple_conv_kernel;
    int32_t  ple_ngram_size;
    int32_t  shared_expert_interm;
    float    partial_rotary_factor;
    uint32_t kv_quant;
    uint32_t reserved;
    uint64_t tokenizer_offset; // 4 KB aligned file offset (0 if absent)
    uint64_t tokenizer_bytes;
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
    std::string& err_out,
    const std::vector<uint8_t>* tokenizer_blob) {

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

    B60W4ExtV2 ext{};
    ext.gdn_num_k_heads                 = cfg.gdn_num_k_heads;
    ext.gdn_num_v_heads                 = cfg.gdn_num_v_heads;
    ext.gdn_head_dim                    = cfg.gdn_head_dim;
    ext.gdn_conv_kernel                 = cfg.gdn_conv_kernel;
    ext.hc_count                        = cfg.hc_count;
    ext.hc_lowrank                      = cfg.hc_lowrank;
    ext.ple_conv_kernel                 = cfg.ple_conv_kernel;
    ext.ple_ngram_size                  = cfg.ple_ngram_size;
    ext.shared_expert_interm            = cfg.shared_expert_interm;
    ext.partial_rotary_factor           = cfg.partial_rotary_factor;
    ext.kv_quant                        = static_cast<uint32_t>(cfg.kv_quant);
    ext.tokenizer_offset                = 0;
    ext.tokenizer_bytes                 = tokenizer_blob ? static_cast<uint64_t>(tokenizer_blob->size()) : 0;

    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    auto ext_pos = ofs.tellp();
    ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));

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

    if (tokenizer_blob && !tokenizer_blob->empty()) {
        write_pad_4k(ofs);
        ext.tokenizer_offset = static_cast<uint64_t>(ofs.tellp());
        ofs.write(reinterpret_cast<const char*>(tokenizer_blob->data()), static_cast<std::streamsize>(tokenizer_blob->size()));
    }

    // Rewrite v2 extension + directory with exact 4 KB-aligned offsets
    ofs.seekp(ext_pos);
    ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));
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
    std::string& err_out,
    std::vector<uint8_t>* tokenizer_blob_out) {

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err_out = "Failed to open .b60w4 file: " + path;
        return false;
    }

    B60W4Header hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != B60W4_MAGIC || (hdr.version != 1 && hdr.version != B60W4_VERSION)) {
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

    B60W4ExtV2 ext{};
    if (hdr.version >= 2) {
        ifs.read(reinterpret_cast<char*>(&ext), sizeof(ext));
        cfg_out.gdn_num_k_heads                 = ext.gdn_num_k_heads;
        cfg_out.gdn_num_v_heads                 = ext.gdn_num_v_heads;
        cfg_out.gdn_head_dim                    = ext.gdn_head_dim;
        cfg_out.gdn_conv_kernel                 = ext.gdn_conv_kernel;
        cfg_out.hc_count                        = ext.hc_count;
        cfg_out.hc_lowrank                      = ext.hc_lowrank;
        cfg_out.ple_conv_kernel                 = ext.ple_conv_kernel;
        cfg_out.ple_ngram_size                  = ext.ple_ngram_size;
        cfg_out.shared_expert_interm            = ext.shared_expert_interm;
        cfg_out.has_shared_expert               = (ext.shared_expert_interm > 0);
        cfg_out.partial_rotary_factor           = ext.partial_rotary_factor;
        cfg_out.kv_quant                        = static_cast<KVQuantMode>(ext.kv_quant);
    }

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

    if (tokenizer_blob_out) {
        tokenizer_blob_out->clear();
        if (hdr.version >= 2 && ext.tokenizer_offset > 0 && ext.tokenizer_bytes > 0) {
            ifs.seekg(static_cast<std::streamoff>(ext.tokenizer_offset));
            tokenizer_blob_out->resize(ext.tokenizer_bytes);
            ifs.read(reinterpret_cast<char*>(tokenizer_blob_out->data()), static_cast<std::streamsize>(ext.tokenizer_bytes));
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
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto* gt = gguf.find_tensor(p + "ffn_gate.weight");
        const auto* ut = gguf.find_tensor(p + "ffn_up.weight");
        if (gt && ut && gt->dims.size() == 2 && ut->dims.size() == 2 &&
            gt->dims[0] == ut->dims[0] && gt->dims[1] == ut->dims[1] && (gt->dims[0] % 256 == 0)) {
            int K = static_cast<int>(gt->dims[0]);
            int N = static_cast<int>(gt->dims[1]);
            out_tensors.push_back(repack_gguf_swiglu_to_b60(
                gguf.tensor_data(*gt), gt->type,
                gguf.tensor_data(*ut), ut->type,
                N, K, p + "ffn_gate_up.b60"));
            consumed[p + "ffn_gate.weight"] = true;
            consumed[p + "ffn_up.weight"]   = true;
        }

        // Repack 3D stacked MoE experts (gate+up fused SwiGLU + down) for zero-repack v2 cold-start
        const auto* ge = gguf.find_tensor(p + "ffn_gate_exps.weight");
        const auto* ue = gguf.find_tensor(p + "ffn_up_exps.weight");
        const auto* de = gguf.find_tensor(p + "ffn_down_exps.weight");
        if (ge && ue && de && ge->dims.size() == 3 && ue->dims.size() == 3 && de->dims.size() == 3) {
            const int K_gu = static_cast<int>(ge->dims[0]);
            const int N_gu = static_cast<int>(ge->dims[1]);
            const int E    = static_cast<int>(ge->dims[2]);
            const int K_dn = static_cast<int>(de->dims[0]);
            const int N_dn = static_cast<int>(de->dims[1]);
            const size_t sg = ggml_matrix_slice_bytes(ge->type, N_gu, K_gu);
            const size_t su = ggml_matrix_slice_bytes(ue->type, N_gu, K_gu);
            const size_t sd = ggml_matrix_slice_bytes(de->type, N_dn, K_dn);
            const uint8_t* bg = gguf.tensor_data(*ge);
            const uint8_t* bu = gguf.tensor_data(*ue);
            const uint8_t* bd = gguf.tensor_data(*de);
            for (int e = 0; e < E; ++e) {
                out_tensors.push_back(repack_gguf_swiglu_to_b60(
                    bg + static_cast<size_t>(e) * sg, ge->type,
                    bu + static_cast<size_t>(e) * su, ue->type,
                    N_gu, K_gu, p + "ffn_gate_up_exp." + std::to_string(e) + ".b60"));
                out_tensors.push_back(repack_gguf_matrix_to_b60(
                    bd + static_cast<size_t>(e) * sd, de->type,
                    N_dn, K_dn, p + "ffn_down_exp." + std::to_string(e) + ".b60"));
            }
            consumed[p + "ffn_gate_exps.weight"] = true;
            consumed[p + "ffn_up_exps.weight"]   = true;
            consumed[p + "ffn_down_exps.weight"] = true;
        }
    }

    for (const auto& t : gguf.tensors) {
        if (consumed.count(t.name)) continue;
        const uint8_t* ptr = gguf.tensor_data(t);
        if (t.dims.size() == 2 && (t.dims[0] % 32 == 0)) {
            int K = static_cast<int>(t.dims[0]);
            int N = static_cast<int>(t.dims[1]);
            if (t.type == GGMLType::Q4_K || t.type == GGMLType::Q5_K || t.type == GGMLType::Q6_K ||
                t.type == GGMLType::Q8_0 || t.type == GGMLType::IQ4_XS || t.type == GGMLType::IQ4_NL) {
                out_tensors.push_back(repack_gguf_matrix_to_b60(ptr, t.type, N, K, t.name));
                continue;
            }
        }

        // Preserve 1D norms/biases, GDN/HC/PLE 1D/conv tensors, and F16/F32 tensors directly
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

    // Serialize GGUF BPE tokenizer metadata into v2 tokenizer_blob
    std::vector<uint8_t> tok_blob;
    auto append_u32 = [&](uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        tok_blob.insert(tok_blob.end(), p, p + 4);
    };
    auto append_str = [&](const std::string& s) {
        append_u32(static_cast<uint32_t>(s.size()));
        tok_blob.insert(tok_blob.end(), s.begin(), s.end());
    };
    auto it_toks   = gguf.kv_string_arrays.find("tokenizer.ggml.tokens");
    auto it_merges = gguf.kv_string_arrays.find("tokenizer.ggml.merges");
    if (it_toks != gguf.kv_string_arrays.end() && !it_toks->second.empty()) {
        append_u32(static_cast<uint32_t>(it_toks->second.size()));
        for (const auto& s : it_toks->second) append_str(s);
        if (it_merges != gguf.kv_string_arrays.end()) {
            append_u32(static_cast<uint32_t>(it_merges->second.size()));
            for (const auto& s : it_merges->second) append_str(s);
        } else {
            append_u32(0);
        }
    }

    return save_b60w4_container(out_b60w4_path, cfg, out_tensors, err_out, tok_blob.empty() ? nullptr : &tok_blob);
}

} // namespace carbide
