#pragma once

#include "carbide/gguf.hpp"
#include "carbide/memory.hpp"
#include "carbide/types.hpp"

#include <string>
#include <vector>

namespace carbide {

// ============================================================================
// Owned Host Buffer for a Repacked B60 Matrix
// ============================================================================
struct RepackedTensorHost {
    std::string name;
    QuantFormat format = QuantFormat::W4_B60_VNNI2_G32;
    int N = 0;
    int K = 0;
    int orig_N = 0;
    int orig_K = 0;
    int group_size = 32;

    std::vector<uint8_t> data;
    std::vector<uint8_t> data_hi; // Q6_K high 2-bit plane
    std::vector<half_t>  scales;
    std::vector<half_t>  szps;

    PackedWeightMatrix view(const half_t* bias = nullptr) const {
        PackedWeightMatrix m;
        m.format        = format;
        m.N             = N;
        m.K             = K;
        m.orig_N        = orig_N;
        m.orig_K        = orig_K;
        m.group_size    = group_size;
        m.data          = data.empty() ? nullptr : data.data();
        m.data_hi       = data_hi.empty() ? nullptr : data_hi.data();
        m.scales        = scales.empty() ? nullptr : scales.data();
        m.szps          = szps.empty() ? nullptr : szps.data();
        m.bias          = bias;
        m.data_bytes    = data.size();
        m.data_hi_bytes = data_hi.size();
        m.scales_bytes  = scales.size() * sizeof(half_t);
        m.szps_bytes    = szps.size() * sizeof(half_t);
        return m;
    }

    // Copies into a StaticArena (host or device) and returns a view
    PackedWeightMatrix upload_to_arena(StaticArena& arena, const half_t* bias = nullptr) const;
};

// ============================================================================
// Lossless Repackers Tuned for GGUF Q4_K_M and Q4_K_L -> B60 Xe2 VNNI-2 / VNNI-4
// ============================================================================

// Lossless GGUF Q4_K -> W4_B60_VNNI2_G32 (zero quantization error, zero 6-bit scale unpacking)
RepackedTensorHost repack_q4_k_to_b60_vnni2_g32(const BlockQ4K* src, int N, int K, const std::string& name = "");

// Interleaved Gate + Up lossless Q4_K -> W4_B60_SWIGLU_VNNI2_G32 (256B coalesced burst loads)
RepackedTensorHost repack_q4_k_swiglu_b60_vnni2_g32(
    const BlockQ4K* gate_src, const BlockQ4K* up_src, int N_ff, int K, const std::string& name = "");

// Concatenated Fused QKV from separate Q, K, V BlockQ4K matrices (or mixed Q4_K + Q6_K -> W4/F16)
RepackedTensorHost repack_q4_k_fused_qkv_b60_vnni2_g32(
    const BlockQ4K* q_src, int N_q,
    const BlockQ4K* k_src, int N_k,
    const BlockQ4K* v_src, int N_v,
    int K, const std::string& name = "");

// Lossless GGUF Q6_K -> Q6_K_B60_VNNI2 (G=16, 4b-lo + 2b-hi planes, SoA FP16 scales)
RepackedTensorHost repack_q6_k_to_b60_vnni2(const BlockQ6K* src, int N, int K, const std::string& name = "");

// Lossless GGUF Q8_0 -> Q8_0_B60_VNNI2 (G=32, zero-shuffle VNNI-2 int8)
RepackedTensorHost repack_q8_0_to_b60_vnni2(const BlockQ8_0* src, int N, int K, const std::string& name = "");

// Lossless GGUF Q8_0 -> Q8_0_B60_VNNI4 (G=32, Xe2 s8 DPAS K_STEP=32)
RepackedTensorHost repack_q8_0_to_b60_vnni4(const BlockQ8_0* src, int N, int K, const std::string& name = "");

// Standard W4 G=128 (AutoRound / AWQ / GPTQ) -> W4_B60_VNNI2_G128
RepackedTensorHost repack_w4_g128_to_b60_vnni2(
    const uint8_t* w_int4, const half_t* scales, const half_t* zps,
    int N, int K, const std::string& name = "");

// Interleaved Gate + Up W4 G=128 -> W4_B60_SWIGLU_VNNI2_G128
RepackedTensorHost repack_w4_g128_swiglu_b60_vnni2(
    const uint8_t* w_gate, const half_t* s_gate, const half_t* zp_gate,
    const uint8_t* w_up,   const half_t* s_up,   const half_t* zp_up,
    int N_ff, int K, const std::string& name = "");

// Symmetric INT4 -> W4A8_B60_VNNI4 (for M >= 32 INT8 DPAS prefill, 197 TOPS)
RepackedTensorHost repack_w4_to_b60_vnni4(
    const int8_t* w_sym_i4, const half_t* scales, int N, int K, int group_size,
    const std::string& name = "");

// Universal GGUF 2D matrix (or 3D expert slice) -> B60 VNNI-2 / F16 repacker
// Handles Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, BF16, F16, F32 seamlessly!
RepackedTensorHost repack_gguf_matrix_to_b60(
    const uint8_t* raw_data, GGMLType type, int N, int K, const std::string& name = "");

// Universal paired Gate + Up (Q4_K, IQ4_XS, Q8_0, etc.) -> interleaved W4_B60_SWIGLU_VNNI2_G32
RepackedTensorHost repack_gguf_swiglu_to_b60(
    const uint8_t* gate_raw, GGMLType gate_type,
    const uint8_t* up_raw,   GGMLType up_type,
    int N_ff, int K, const std::string& name = "");

// Compact W4 G=128 (0.53125 B/w) GGUF repackers for 24 GB B60 Stack A (IQ4_XS + MTP routed experts)
RepackedTensorHost repack_gguf_matrix_to_b60_w4_g128(
    const uint8_t* raw_data, GGMLType type, int N, int K, const std::string& name = "");
RepackedTensorHost repack_gguf_swiglu_to_b60_w4_g128(
    const uint8_t* gate_raw, GGMLType gate_type,
    const uint8_t* up_raw,   GGMLType up_type,
    int N_ff, int K, const std::string& name = "");

// Convert 1D GGUF norm/bias vector (F32, BF16, or F16) into host half_t vector
std::vector<half_t> load_gguf_vec_as_fp16(const uint8_t* raw_data, GGMLType type, int len);

// Byte stride of one [N, K] 2D slice inside a 3D stacked GGUF expert tensor [K, N, num_experts]
size_t ggml_matrix_slice_bytes(GGMLType type, int N, int K);

// ============================================================================
// .b60w4 Page-Aligned Binary Weight Container (Phase 1)
// Magic: "B60W4\0\0\0" (0x0000003457303642), all tensor blobs 4 KB aligned.
// ============================================================================
constexpr uint64_t B60W4_MAGIC   = 0x0000003457303642ULL;
constexpr uint32_t B60W4_VERSION = 2;

bool save_b60w4_container(
    const std::string& path,
    const QwenModelConfig& cfg,
    const std::vector<RepackedTensorHost>& tensors,
    std::string& err_out,
    const std::vector<uint8_t>* tokenizer_blob = nullptr);

bool load_b60w4_container(
    const std::string& path,
    QwenModelConfig& cfg_out,
    std::vector<RepackedTensorHost>& tensors_out,
    std::string& err_out,
    std::vector<uint8_t>* tokenizer_blob_out = nullptr);

// Direct GGUF (Q4_K_M / Q4_K_L) -> .b60w4 offline conversion pipeline
bool convert_gguf_to_b60w4(
    const std::string& gguf_path,
    const std::string& out_b60w4_path,
    std::string& err_out);

} // namespace carbide
