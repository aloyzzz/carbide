#pragma once

#include "carbide/model_config.hpp"
#include "carbide/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace carbide {

// ============================================================================
// Standard GGUF Tensor Types (ggml_type subset relevant to Q4_K_M / Q4_K_L)
// ============================================================================
enum class GGMLType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:  return "F32";
        case GGMLType::F16:  return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::Q8_K: return "Q8_K";
        case GGMLType::BF16: return "BF16";
    }
    return "OTHER";
}

// ============================================================================
// Exact GGUF Quantized Block Structures (bit-exact with llama.cpp)
// ============================================================================
#pragma pack(push, 1)

// Q4_K: 256 weights in 144 bytes (8 sub-blocks of 32 weights, 6-bit scales/mins)
struct BlockQ4K {
    half_t  d;          // super-block scale
    half_t  dmin;       // super-block min
    uint8_t scales[12]; // 8 x 6-bit scales + 8 x 6-bit mins
    uint8_t qs[128];    // 256 x 4-bit unsigned quants
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");

// Q6_K: 256 weights in 210 bytes (16 sub-blocks of 16 weights, 6-bit signed)
struct BlockQ6K {
    uint8_t ql[128];    // lower 4 bits
    uint8_t qh[64];     // upper 2 bits
    int8_t  scales[16]; // signed 8-bit sub-block scales
    half_t  d;          // super-block scale
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

// Q8_0: 32 weights in 34 bytes (1 block of 32 signed 8-bit weights)
struct BlockQ8_0 {
    half_t d;           // block scale
    int8_t qs[32];      // 32 x int8
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

#pragma pack(pop)

// Helper to unpack 6-bit scale and min from BlockQ4K::scales[12]
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j] >> 6) << 4);
    }
}

// Reference dequantizers (used for numerical verification & Q4_K/Q6_K/Q8_0 tests)
void dequantize_row_q4_k(const BlockQ4K* blocks, float* out, int K);
void dequantize_row_q6_k(const BlockQ6K* blocks, float* out, int K);
void dequantize_row_q8_0(const BlockQ8_0* blocks, float* out, int K);

// Reference quantizers (used for synthetic test generation & Q4_K_M/Q4_K_L conversion)
void quantize_row_q4_k(const float* src, BlockQ4K* dst, int K);
void quantize_row_q6_k(const float* src, BlockQ6K* dst, int K);
void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int K);

// ============================================================================
// GGUF File Metadata & Tensor Directory
// ============================================================================
struct GGUFTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // dims[0] = K (innermost), dims[1] = N (outer)
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;        // Relative to tensor data section start
    uint64_t byte_size = 0;
};

struct GGUFFile {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;

    std::unordered_map<std::string, std::string> kv_strings;
    std::unordered_map<std::string, int64_t>     kv_ints;
    std::unordered_map<std::string, double>      kv_floats;

    std::vector<GGUFTensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    // Memory-mapped file backing
    const uint8_t* mapped_data = nullptr;
    size_t mapped_size = 0;

    ~GGUFFile();
    GGUFFile() = default;
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    bool open(const std::string& path, std::string& err_out);
    void close();

    const uint8_t* tensor_data(const GGUFTensorInfo& info) const {
        if (!mapped_data) return nullptr;
        return mapped_data + data_offset + info.offset;
    }

    const GGUFTensorInfo* find_tensor(const std::string& name) const {
        auto it = tensor_index.find(name);
        if (it == tensor_index.end()) return nullptr;
        return &tensors[it->second];
    }

    // Detects whether this GGUF follows Q4_K_M, Q4_K_L, or another recipe
    QuantProfile detect_quant_profile() const;

    // Extracts QwenModelConfig from GGUF metadata KV pairs
    QwenModelConfig extract_model_config() const;

    // Pretty summary of tensor types & B60 VRAM fit
    std::string summary() const;
};

} // namespace carbide
