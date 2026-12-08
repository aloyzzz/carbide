#include "carbide/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace carbide {

// ============================================================================
// Exact Q4_K / Q6_K / Q8_0 Dequantizers & Quantizers
// ============================================================================

void dequantize_row_q4_k(const BlockQ4K* blocks, float* out, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockQ4K& b = blocks[i];
        const float d    = b.d.to_float();
        const float dmin = b.dmin.to_float();
        const uint8_t* q = b.qs;
        float* y         = out + i * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, b.scales, sc1, m1);
            get_scale_min_k4(is + 1, b.scales, sc2, m2);
            const float d1 = d * sc1;
            const float min1 = dmin * m1;
            const float d2 = d * sc2;
            const float min2 = dmin * m2;

            for (int l = 0; l < 32; ++l) {
                y[j + l]      = d1 * static_cast<float>(q[l] & 0x0F) - min1;
                y[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4)   - min2;
            }
            q += 32;
            is += 2;
        }
    }
}

void dequantize_row_q5_k(const BlockQ5K* blocks, float* out, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockQ5K& b = blocks[i];
        const float d    = b.d.to_float();
        const float dmin = b.dmin.to_float();
        const uint8_t* ql = b.qs;
        const uint8_t* qh = b.qh;
        float* y          = out + i * 256;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, b.scales, sc1, m1);
            get_scale_min_k4(is + 1, b.scales, sc2, m2);
            const float d1 = d * sc1, min1 = dmin * m1;
            const float d2 = d * sc2, min2 = dmin * m2;

            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                uint8_t q2 = (ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                y[j + l]      = d1 * static_cast<float>(q1) - min1;
                y[j + 32 + l] = d2 * static_cast<float>(q2) - min2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

void dequantize_row_iq4_nl(const BlockIQ4NL* blocks, float* out, int K) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = blocks[i].d.to_float();
        const uint8_t* qs = blocks[i].qs;
        float* y = out + i * 32;
        for (int j = 0; j < 16; ++j) {
            y[j + 0]  = d * static_cast<float>(KVALUES_IQ4NL[qs[j] & 0x0F]);
            y[j + 16] = d * static_cast<float>(KVALUES_IQ4NL[qs[j] >> 4]);
        }
    }
}

void dequantize_row_iq4_xs(const BlockIQ4XS* blocks, float* out, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockIQ4XS& b = blocks[i];
        const float d = b.d.to_float();
        const uint8_t* qs = b.qs;
        float* y = out + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((b.scales_h >> (2 * ib)) & 0x03) << 4);
            float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[ib * 32 + j + 0]  = dl * static_cast<float>(KVALUES_IQ4NL[qs[j] & 0x0F]);
                y[ib * 32 + j + 16] = dl * static_cast<float>(KVALUES_IQ4NL[qs[j] >> 4]);
            }
            qs += 16;
        }
    }
}

void dequantize_row_q6_k(const BlockQ6K* blocks, float* out, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        const BlockQ6K& b = blocks[i];
        const float d = b.d.to_float();
        const uint8_t* ql = b.ql;
        const uint8_t* qh = b.qh;
        const int8_t*  sc = b.scales;
        float* y = out + i * 256;

        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32);
                int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32);

                y[n + l +  0] = d * sc[is + 0] * q1;
                y[n + l + 32] = d * sc[is + 2] * q2;
                y[n + l + 64] = d * sc[is + 4] * q3;
                y[n + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequantize_row_q8_0(const BlockQ8_0* blocks, float* out, int K) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float d = blocks[i].d.to_float();
        for (int l = 0; l < 32; ++l) {
            out[i * 32 + l] = d * static_cast<float>(blocks[i].qs[l]);
        }
    }
}

void quantize_row_q4_k(const float* src, BlockQ4K* dst, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        BlockQ4K& b = dst[i];
        std::memset(&b, 0, sizeof(b));
        const float* x = src + i * 256;

        float scales_f[8];
        float mins_f[8];
        float max_scale = 0.0f;
        float max_min   = 0.0f;

        for (int j = 0; j < 8; ++j) {
            const float* sub = x + j * 32;
            float vmin = sub[0], vmax = sub[0];
            for (int l = 1; l < 32; ++l) {
                vmin = std::min(vmin, sub[l]);
                vmax = std::max(vmax, sub[l]);
            }
            float mn = (vmin < 0.0f) ? -vmin : 0.0f;
            float sc = (vmax + mn) / 15.0f;
            scales_f[j] = sc;
            mins_f[j]   = mn;
            max_scale   = std::max(max_scale, sc);
            max_min     = std::max(max_min, mn);
        }

        float d    = (max_scale > 1e-12f) ? (max_scale / 63.0f) : 0.0f;
        float dmin = (max_min   > 1e-12f) ? (max_min   / 63.0f) : 0.0f;
        b.d    = half_t::from_float(d);
        b.dmin = half_t::from_float(dmin);
        float d_eff    = b.d.to_float();
        float dmin_eff = b.dmin.to_float();

        uint8_t qsc[8], qm[8];
        for (int j = 0; j < 8; ++j) {
            qsc[j] = (d_eff > 0.0f) ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(scales_f[j] / d_eff)), 0, 63)) : 0;
            qm[j]  = (dmin_eff > 0.0f) ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(mins_f[j] / dmin_eff)), 0, 63)) : 0;
        }

        // Pack 6-bit scales & mins into b.scales[12]
        for (int j = 0; j < 4; ++j) {
            b.scales[j]     = (qsc[j] & 63) | ((qsc[j + 4] >> 4) << 6);
            b.scales[j + 4] = (qm[j]  & 63) | ((qm[j + 4]  >> 4) << 6);
            b.scales[j + 8] = (qsc[j + 4] & 0x0F) | ((qm[j + 4] & 0x0F) << 4);
        }

        // Quantize nibbles
        for (int g = 0; g < 4; ++g) {
            float d1 = d_eff * qsc[2 * g];
            float m1 = dmin_eff * qm[2 * g];
            float d2 = d_eff * qsc[2 * g + 1];
            float m2 = dmin_eff * qm[2 * g + 1];

            for (int l = 0; l < 32; ++l) {
                int q1 = (d1 > 0.0f) ? std::clamp<int>(static_cast<int>(std::nearbyint((x[g * 64 + l]      + m1) / d1)), 0, 15) : 0;
                int q2 = (d2 > 0.0f) ? std::clamp<int>(static_cast<int>(std::nearbyint((x[g * 64 + 32 + l] + m2) / d2)), 0, 15) : 0;
                b.qs[g * 32 + l] = static_cast<uint8_t>((q1 & 0x0F) | ((q2 & 0x0F) << 4));
            }
        }
    }
}

void quantize_row_q6_k(const float* src, BlockQ6K* dst, int K) {
    const int nb = K / 256;
    for (int i = 0; i < nb; ++i) {
        BlockQ6K& b = dst[i];
        std::memset(&b, 0, sizeof(b));
        const float* x = src + i * 256;

        float sub_scales[16];
        float max_abs_scale = 0.0f;
        for (int g = 0; g < 16; ++g) {
            float amax = 0.0f;
            for (int l = 0; l < 16; ++l) {
                amax = std::max(amax, std::fabs(x[g * 16 + l]));
            }
            sub_scales[g] = amax / 31.0f;
            max_abs_scale = std::max(max_abs_scale, sub_scales[g]);
        }

        float d = (max_abs_scale > 1e-12f) ? (max_abs_scale / 127.0f) : 0.0f;
        b.d = half_t::from_float(d);
        float d_eff = b.d.to_float();

        for (int g = 0; g < 16; ++g) {
            b.scales[g] = (d_eff > 0.0f)
                ? static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(sub_scales[g] / d_eff)), -127, 127))
                : 0;
        }

        uint8_t u6[256];
        for (int g = 0; g < 16; ++g) {
            float sc = d_eff * b.scales[g];
            for (int l = 0; l < 16; ++l) {
                int q = (sc != 0.0f) ? std::clamp<int>(static_cast<int>(std::nearbyint(x[g * 16 + l] / sc)), -32, 31) : 0;
                u6[g * 16 + l] = static_cast<uint8_t>(q + 32);
            }
        }

        // Pack into llama.cpp Q6_K ql[128] / qh[64] layout
        for (int half = 0; half < 2; ++half) {
            const uint8_t* u = u6 + half * 128;
            uint8_t* ql = b.ql + half * 64;
            uint8_t* qh = b.qh + half * 32;
            for (int l = 0; l < 32; ++l) {
                uint8_t q1 = u[l +  0];
                uint8_t q2 = u[l + 32];
                uint8_t q3 = u[l + 64];
                uint8_t q4 = u[l + 96];
                ql[l +  0] = static_cast<uint8_t>((q1 & 0x0F) | ((q3 & 0x0F) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0x0F) | ((q4 & 0x0F) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3) |
                                                  (((q2 >> 4) & 3) << 2) |
                                                  (((q3 >> 4) & 3) << 4) |
                                                  (((q4 >> 4) & 3) << 6));
            }
        }
    }
}

void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int K) {
    const int nb = K / 32;
    for (int i = 0; i < nb; ++i) {
        const float* x = src + i * 32;
        float amax = 0.0f;
        for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(x[l]));
        float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        dst[i].d = half_t::from_float(d);
        float d_eff = dst[i].d.to_float();
        float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        for (int l = 0; l < 32; ++l) {
            dst[i].qs[l] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::nearbyint(x[l] * inv_d)), -127, 127));
        }
    }
}

// ============================================================================
// GGUF Binary Reader
// ============================================================================
namespace {

struct Cursor {
    const uint8_t* ptr;
    size_t pos;
    size_t size;

    bool check(size_t n) const { return pos + n <= size; }

    template <typename T>
    bool read(T& out) {
        if (!check(sizeof(T))) return false;
        std::memcpy(&out, ptr + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !check(len)) return false;
        out.assign(reinterpret_cast<const char*>(ptr + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_value(uint32_t vtype);
};

bool Cursor::skip_value(uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: pos += 1; return pos <= size; // U8, I8, BOOL
        case 2: case 3:         pos += 2; return pos <= size; // U16, I16
        case 4: case 5: case 6: pos += 4; return pos <= size; // U32, I32, F32
        case 10: case 11: case 12: pos += 8; return pos <= size; // U64, I64, F64
        case 8: { // STRING
            uint64_t len = 0;
            if (!read(len) || !check(len)) return false;
            pos += static_cast<size_t>(len);
            return true;
        }
        case 9: { // ARRAY
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read(elem_type) || !read(count)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

uint64_t ggml_tensor_bytes(GGMLType type, uint64_t n_elems) {
    switch (type) {
        case GGMLType::F32:  return n_elems * 4;
        case GGMLType::F16:
        case GGMLType::BF16: return n_elems * 2;
        case GGMLType::Q4_0: return (n_elems / 32) * 18;
        case GGMLType::Q4_1: return (n_elems / 32) * 20;
        case GGMLType::Q5_0: return (n_elems / 32) * 22;
        case GGMLType::Q5_1: return (n_elems / 32) * 24;
        case GGMLType::Q8_0: return (n_elems / 32) * 34;
        case GGMLType::Q8_1: return (n_elems / 32) * 36;
        case GGMLType::Q2_K: return (n_elems / 256) * 84;
        case GGMLType::Q3_K: return (n_elems / 256) * 110;
        case GGMLType::Q4_K: return (n_elems / 256) * 144;
        case GGMLType::Q5_K: return (n_elems / 256) * 176;
        case GGMLType::Q6_K:   return (n_elems / 256) * 210;
        case GGMLType::Q8_K:   return (n_elems / 256) * 292;
        case GGMLType::IQ4_NL: return (n_elems / 32)  * 18;
        case GGMLType::IQ4_XS: return (n_elems / 256) * 136;
    }
    return n_elems * 2;
}

} // namespace

GGUFFile::~GGUFFile() { close(); }

void GGUFFile::close() {
    if (mapped_data && mapped_size > 0) {
        munmap(const_cast<uint8_t*>(mapped_data), mapped_size);
    }
    mapped_data = nullptr;
    mapped_size = 0;
}

bool GGUFFile::open(const std::string& path, std::string& err_out) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err_out = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        err_out = "Invalid or empty GGUF file: " + path;
        return false;
    }
    void* mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mem == MAP_FAILED) {
        err_out = "mmap failed for GGUF file: " + path;
        return false;
    }
    mapped_data = static_cast<const uint8_t*>(mem);
    mapped_size = static_cast<size_t>(st.st_size);

    Cursor cur{mapped_data, 0, mapped_size};
    uint32_t magic = 0;
    if (!cur.read(magic) || magic != 0x46554747u) { // "GGUF"
        err_out = "Invalid GGUF magic header";
        close();
        return false;
    }
    if (!cur.read(version) || (version != 2 && version != 3)) {
        err_out = "Unsupported GGUF version: " + std::to_string(version);
        close();
        return false;
    }
    if (!cur.read(tensor_count) || !cur.read(kv_count)) {
        err_out = "Truncated GGUF header";
        close();
        return false;
    }

    // Parse KV metadata
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_string(key) || !cur.read(vtype)) {
            err_out = "Failed reading GGUF KV entry " + std::to_string(i);
            close();
            return false;
        }
        switch (vtype) {
            case 0: { uint8_t  v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 1: { int8_t   v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 2: { uint16_t v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 3: { int16_t  v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 4: { uint32_t v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 5: { int32_t  v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 6: { float    v; if (!cur.read(v)) return false; kv_floats[key] = v; break; }
            case 7: { uint8_t  v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 8: { std::string s; if (!cur.read_string(s)) return false; kv_strings[key] = std::move(s); break; }
            case 10:{ uint64_t v; if (!cur.read(v)) return false; kv_ints[key] = static_cast<int64_t>(v); break; }
            case 11:{ int64_t  v; if (!cur.read(v)) return false; kv_ints[key] = v; break; }
            case 12:{ double   v; if (!cur.read(v)) return false; kv_floats[key] = v; break; }
            case 9: {
                // Capture tokenizer string arrays (tokens & merges); skip other arrays
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!cur.read(elem_type) || !cur.read(count)) { close(); return false; }
                if (elem_type == 8 && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
                    auto& arr = kv_string_arrays[key];
                    arr.resize(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!cur.read_string(arr[j])) { close(); return false; }
                    }
                } else if (count <= 64 && (elem_type == 4 || elem_type == 5 || elem_type == 10 || elem_type == 11)) {
                    auto& arr = kv_int_arrays[key];
                    arr.resize(static_cast<size_t>(count));
                    for (uint64_t j = 0; j < count; ++j) {
                        if (elem_type == 4) { uint32_t v; if (!cur.read(v)) { close(); return false; } arr[j] = v; }
                        else if (elem_type == 5) { int32_t v; if (!cur.read(v)) { close(); return false; } arr[j] = static_cast<uint64_t>(v); }
                        else if (elem_type == 10) { uint64_t v; if (!cur.read(v)) { close(); return false; } arr[j] = v; }
                        else { int64_t v; if (!cur.read(v)) { close(); return false; } arr[j] = static_cast<uint64_t>(v); }
                    }
                } else {
                    for (uint64_t j = 0; j < count; ++j) {
                        if (!cur.skip_value(elem_type)) { close(); return false; }
                    }
                }
                break;
            }
            default:
                if (!cur.skip_value(vtype)) {
                    err_out = "Failed skipping GGUF KV array/value for key: " + key;
                    close();
                    return false;
                }
                break;
        }
    }

    if (auto it = kv_ints.find("general.alignment"); it != kv_ints.end() && it->second > 0) {
        alignment = static_cast<uint64_t>(it->second);
    }

    // Parse tensor directory
    tensors.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GGUFTensorInfo info;
        uint32_t n_dims = 0;
        uint32_t type_u32 = 0;
        if (!cur.read_string(info.name) || !cur.read(n_dims)) {
            err_out = "Failed reading tensor info " + std::to_string(i);
            close();
            return false;
        }
        info.dims.resize(n_dims);
        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!cur.read(info.dims[d])) { close(); return false; }
            n_elems *= info.dims[d];
        }
        if (!cur.read(type_u32) || !cur.read(info.offset)) {
            close();
            return false;
        }
        info.type = static_cast<GGMLType>(type_u32);
        info.byte_size = ggml_tensor_bytes(info.type, n_elems);
        tensor_index[info.name] = tensors.size();
        tensors.push_back(std::move(info));
    }

    // Data section starts aligned to `alignment`
    data_offset = (cur.pos + alignment - 1) & ~(alignment - 1);
    return true;
}

QuantProfile GGUFFile::detect_quant_profile() const {
    const GGUFTensorInfo* embd = find_tensor("token_embd.weight");
    const GGUFTensorInfo* out  = find_tensor("output.weight");
    // Q4_K_L signature: token_embd and/or output head stored in Q8_0
    if ((embd && embd->type == GGMLType::Q8_0) || (out && out->type == GGMLType::Q8_0)) {
        return QuantProfile::Q4_K_L;
    }
    return QuantProfile::Q4_K_M;
}

QwenModelConfig GGUFFile::extract_model_config() const {
    QwenModelConfig cfg;
    std::string arch_str = "qwen2";
    if (auto it = kv_strings.find("general.architecture"); it != kv_strings.end()) {
        arch_str = it->second;
    }
    if (auto it = kv_strings.find("general.name"); it != kv_strings.end()) {
        cfg.name = it->second;
    }

    auto get_int = [&](const std::string& suffix, int def_val) -> int {
        if (auto it = kv_ints.find(arch_str + "." + suffix); it != kv_ints.end()) {
            return static_cast<int>(it->second);
        }
        return def_val;
    };
    auto get_float = [&](const std::string& suffix, float def_val) -> float {
        if (auto it = kv_floats.find(arch_str + "." + suffix); it != kv_floats.end()) {
            return static_cast<float>(it->second);
        }
        return def_val;
    };

    cfg.hidden_size       = get_int("embedding_length", 4096);
    cfg.intermediate_size = get_int("feed_forward_length", 12288);
    cfg.num_layers        = get_int("block_count", 36);
    if (cfg.num_layers > 1) {
        const std::string last_blk = "blk." + std::to_string(cfg.num_layers - 1) + ".nextn.";
        if (find_tensor(last_blk + "eh_proj.weight") || find_tensor(last_blk + "enorm.weight")) {
            cfg.num_layers -= 1; // Trailing block is an embedded NextN MTP head, not a trunk layer
        }
    }
    cfg.num_q_heads       = get_int("attention.head_count", 32);
    cfg.num_kv_heads      = get_int("attention.head_count_kv", 8);
    cfg.head_dim          = get_int("attention.key_length", cfg.hidden_size / std::max(1, cfg.num_q_heads));
    cfg.max_seq_len       = get_int("context_length", 32768);
    cfg.rms_norm_eps      = get_float("attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.rope_theta        = get_float("rope.freq_base", 1000000.0f);
    cfg.num_experts       = get_int("expert_count", 0);
    cfg.num_experts_per_tok = get_int("expert_used_count", 0);
    cfg.moe_intermediate_size = get_int("expert_feed_forward_length", cfg.intermediate_size);

    if (const auto* embd = find_tensor("token_embd.weight"); embd && embd->dims.size() >= 2) {
        cfg.vocab_size = static_cast<int>(embd->dims[1]);
    }

    if (arch_str == "qwen3moe") {
        cfg.arch = QwenArch::QWEN3_MOE;
        cfg.has_qkv_bias = false;
        cfg.has_qk_norm = true;
    } else if (arch_str == "qwen3") {
        cfg.arch = QwenArch::QWEN3_DENSE;
        cfg.has_qkv_bias = false;
        cfg.has_qk_norm = true;
    } else if (arch_str == "qwen4" || arch_str == "qwen4exp" || arch_str == "qwen35" || arch_str == "qwen3next") {
        cfg.arch = QwenArch::QWEN4_HYBRID;
        cfg.has_qkv_bias = false;
        cfg.has_qk_norm = true;
        // GGUF converters for qwen4exp store all norm weights as (1.0 + w) already
        cfg.zero_centered_norm = false;
        cfg.has_shared_expert = true;
        cfg.shared_expert_interm = get_int("expert_shared_feed_forward_length", cfg.moe_intermediate_size);
        cfg.gdn_num_k_heads = get_int("ssm.group_count", 16);
        cfg.gdn_num_v_heads = get_int("ssm.time_step_rank", 32);
        cfg.gdn_head_dim    = get_int("ssm.state_size", 128);
        cfg.gdn_conv_kernel = get_int("ssm.conv_kernel", 4);
        cfg.hc_count        = get_int("hyper_connection.count", 4);
        cfg.hc_lowrank      = get_int("hyper_connection.low_rank", 256);
        int rope_dim = get_int("rope.dimension_count", cfg.head_dim);
        if (rope_dim > 0 && cfg.head_dim > 0) {
            cfg.partial_rotary_factor = static_cast<float>(rope_dim) / static_cast<float>(cfg.head_dim);
        }
        // PLE (Per-Layer N-Gram Embedding) metadata
        auto get_u64_arr = [&](const std::string& suffix) -> std::vector<uint64_t> {
            for (const std::string& prefix : {arch_str + ".", std::string("qwen4exp."), std::string("qwen4.")}) {
                auto it = kv_int_arrays.find(prefix + suffix);
                if (it != kv_int_arrays.end()) return it->second;
            }
            return {};
        };
        auto ple_layers = get_u64_arr("ple.layers");
        if (!ple_layers.empty()) cfg.ngram_ple_layer = static_cast<int>(ple_layers[0]);
        cfg.ple_ngram_size       = get_int("ple.ngram_size", 3);
        cfg.ple_heads_per_ngram  = get_int("ple.heads_per_ngram", 8);
        cfg.ple_conv_kernel      = get_int("ple.conv_kernel", 4);
        cfg.ple_head_dim         = get_int("embedding_length_per_layer_input", 128);
        cfg.ple_eos_token_id     = get_int("ple.eos_token_id", 248044);
        cfg.ple_multipliers      = get_u64_arr("ple.layer_multipliers");
        cfg.ple_head_vocab_sizes = get_u64_arr("ple.head_vocab_sizes");
        cfg.ple_head_offsets     = get_u64_arr("ple.head_offsets");
    } else {
        cfg.arch = QwenArch::QWEN2_5_DENSE;
        cfg.has_qkv_bias = (find_tensor("blk.0.attn_q.bias") != nullptr);
        cfg.has_qk_norm  = (find_tensor("blk.0.attn_q_norm.weight") != nullptr);
    }

    cfg.quant_profile = detect_quant_profile();
    return cfg;
}

std::string GGUFFile::summary() const {
    std::unordered_map<uint32_t, std::pair<size_t, uint64_t>> stats;
    uint64_t total_bytes = 0;
    for (const auto& t : tensors) {
        auto& entry = stats[static_cast<uint32_t>(t.type)];
        entry.first += 1;
        entry.second += t.byte_size;
        total_bytes += t.byte_size;
    }
    auto cfg = extract_model_config();
    std::ostringstream oss;
    oss << "GGUF v" << version << " | Model: " << cfg.name
        << " (" << qwen_arch_name(cfg.arch) << ")"
        << " | Detected Profile: " << quant_profile_name(cfg.quant_profile) << "\n"
        << "  Layers: " << cfg.num_layers << ", H=" << cfg.hidden_size
        << ", N_ff=" << cfg.intermediate_size
        << ", Q/KV=" << cfg.num_q_heads << "/" << cfg.num_kv_heads
        << " (D=" << cfg.head_dim << "), Vocab=" << cfg.vocab_size << "\n"
        << "  Tensors: " << tensors.size() << ", Total Raw Weight Size: "
        << (static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    for (const auto& [type_id, st] : stats) {
        oss << "    - " << ggml_type_name(static_cast<GGMLType>(type_id))
            << ": " << st.first << " tensors ("
            << (static_cast<double>(st.second) / (1024.0 * 1024.0)) << " MiB)\n";
    }
    return oss.str();
}

} // namespace carbide
