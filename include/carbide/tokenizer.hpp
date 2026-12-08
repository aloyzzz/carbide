#pragma once

#include "carbide/gguf.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace carbide {

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

// ============================================================================
// Full GGUF GPT-2 Byte-Level BPE Tokenizer (Qwen2.5 / Qwen3 / Qwen4)
// Loads tokenizer.ggml.tokens & tokenizer.ggml.merges directly from GGUF,
// with automatic byte-level fallback when running synthetic models.
// ============================================================================
class Tokenizer {
public:
    Tokenizer() { init_byte_fallback(256); }

    void init_byte_fallback(int vocab_size);
    bool load_from_gguf(const GGUFFile& gguf);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& tokens) const;
    std::string decode_token(int32_t tok) const;

    // Qwen chat template formatter (supports tools + reasoning_effort="off"|"high")
    std::string format_qwen_chat(
        const std::string& user_content,
        const std::string& tools_json = "",
        bool reasoning_off = true) const;

    // Extracts <tool_call>{"name":...,"arguments":...}</tool_call> from assistant text
    static std::vector<ParsedToolCall> parse_tool_calls(const std::string& text);

    bool is_bpe() const { return bpe_loaded_; }
    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    bool is_eos(int32_t tok) const { return tok == eos_id_ || tok == im_end_id_; }

    // Return all special / chat / EOS token IDs (used to guarantee 100% special-token coverage in FR-Spec draft lm_head)
    std::vector<int32_t> special_token_ids() const {
        std::vector<int32_t> ids;
        if (eos_id_ >= 0) ids.push_back(eos_id_);
        if (bos_id_ >= 0) ids.push_back(bos_id_);
        if (im_end_id_ >= 0) ids.push_back(im_end_id_);
        for (const auto& sp : special_tokens_) {
            auto it = piece_to_id_.find(sp);
            if (it != piece_to_id_.end()) ids.push_back(it->second);
        }
        return ids;
    }

private:
    void init_gpt2_byte_tables();
    std::vector<int32_t> encode_bpe_segment(const std::string& segment) const;

    bool bpe_loaded_ = false;
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::string> special_tokens_;

    // GPT-2 byte <-> UTF-8 printable character mapping
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t bos_id_    = 1;
    int32_t eos_id_    = 2;
    int32_t im_end_id_ = -1;
};

} // namespace carbide
