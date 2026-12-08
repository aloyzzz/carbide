#include "carbide/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <sstream>

namespace carbide {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

} // namespace

void Tokenizer::init_gpt2_byte_tables() {
    utf8_to_byte_.clear();
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }
}

void Tokenizer::init_byte_fallback(int vocab_size) {
    bpe_loaded_ = false;
    int n = std::max(256, vocab_size);
    id_to_piece_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();

    id_to_piece_.resize(n);
    id_to_piece_[0] = "<pad>";
    id_to_piece_[1] = "<bos>";
    id_to_piece_[2] = "<eos>";
    for (int i = 3; i < 256; ++i) {
        if (i >= 32 && i < 127) {
            id_to_piece_[i] = std::string(1, static_cast<char>(i));
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
            id_to_piece_[i] = buf;
        }
    }
    for (int i = 256; i < n; ++i) {
        id_to_piece_[i] = "tok_" + std::to_string(i);
    }
    for (int i = 0; i < n; ++i) piece_to_id_[id_to_piece_[i]] = i;
    bos_id_    = 1;
    eos_id_    = 2;
    im_end_id_ = -1;
}

bool Tokenizer::load_from_gguf(const GGUFFile& gguf) {
    init_gpt2_byte_tables();

    auto it_tok = gguf.kv_string_arrays.find("tokenizer.ggml.tokens");
    if (it_tok == gguf.kv_string_arrays.end() || it_tok->second.empty()) {
        auto cfg = gguf.extract_model_config();
        init_byte_fallback(cfg.vocab_size);
        return false;
    }

    id_to_piece_ = it_tok->second;
    piece_to_id_.clear();
    piece_to_id_.reserve(id_to_piece_.size() * 2);
    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        piece_to_id_[id_to_piece_[i]] = static_cast<int32_t>(i);
    }

    merge_ranks_.clear();
    if (auto it_m = gguf.kv_string_arrays.find("tokenizer.ggml.merges"); it_m != gguf.kv_string_arrays.end()) {
        merge_ranks_.reserve(it_m->second.size() * 2);
        for (size_t r = 0; r < it_m->second.size(); ++r) {
            merge_ranks_[it_m->second[r]] = static_cast<int32_t>(r);
        }
    }

    if (auto it = gguf.kv_ints.find("tokenizer.ggml.bos_token_id"); it != gguf.kv_ints.end()) {
        bos_id_ = static_cast<int32_t>(it->second);
    } else {
        bos_id_ = -1;
    }
    if (auto it = gguf.kv_ints.find("tokenizer.ggml.eos_token_id"); it != gguf.kv_ints.end()) {
        eos_id_ = static_cast<int32_t>(it->second);
    }
    if (auto it = piece_to_id_.find("<|im_end|>"); it != piece_to_id_.end()) {
        im_end_id_ = it->second;
    }

    // Collect known Qwen control/special tokens for exact matching before BPE
    special_tokens_.clear();
    for (const char* sp : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
        if (piece_to_id_.count(sp)) special_tokens_.emplace_back(sp);
    }

    bpe_loaded_ = true;
    return true;
}

std::vector<int32_t> Tokenizer::encode_bpe_segment(const std::string& segment) const {
    if (segment.empty()) return {};

    // Convert raw bytes to GPT-2 unicode symbols
    std::vector<std::string> syms;
    syms.reserve(segment.size());
    for (unsigned char c : segment) {
        syms.push_back(byte_to_utf8_[c]);
    }

    // Standard BPE merge loop
    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t  best_idx  = std::string::npos;

        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string pair = syms[i] + " " + syms[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx  = i;
            }
        }
        if (best_idx == std::string::npos) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) {
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    if (!bpe_loaded_) {
        std::vector<int32_t> out;
        out.reserve(text.size() + 1);
        out.push_back(bos_id_);
        const int V = vocab_size();
        for (unsigned char c : text) {
            int32_t id = static_cast<int32_t>(c);
            if (id < 3) id = 32;
            if (id >= V) id = id % V;
            out.push_back(id);
        }
        return out;
    }

    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        // Check for earliest special token occurrence
        size_t next_sp_pos = std::string::npos;
        const std::string* next_sp = nullptr;
        for (const auto& sp : special_tokens_) {
            size_t found = text.find(sp, pos);
            if (found != std::string::npos && found < next_sp_pos) {
                next_sp_pos = found;
                next_sp = &sp;
            }
        }
        if (next_sp_pos == std::string::npos) {
            auto seg_ids = encode_bpe_segment(text.substr(pos));
            out.insert(out.end(), seg_ids.begin(), seg_ids.end());
            break;
        }
        if (next_sp_pos > pos) {
            auto seg_ids = encode_bpe_segment(text.substr(pos, next_sp_pos - pos));
            out.insert(out.end(), seg_ids.begin(), seg_ids.end());
        }
        out.push_back(piece_to_id_.at(*next_sp));
        pos = next_sp_pos + next_sp->size();
    }
    return out;
}

std::string Tokenizer::decode_token(int32_t tok) const {
    if (tok < 0 || tok >= static_cast<int32_t>(id_to_piece_.size())) return "";
    if (!bpe_loaded_) {
        if (tok == bos_id_ || tok == eos_id_ || tok == 0) return "";
        return id_to_piece_[tok];
    }
    if (tok == eos_id_ || tok == im_end_id_) return "";
    const std::string& piece = id_to_piece_[tok];
    // Preserve special tokens directly
    if (piece.size() >= 2 && piece.front() == '<' && piece.back() == '>') return piece;

    // Decode GPT-2 UTF-8 byte alphabet back to raw UTF-8 bytes
    std::string bytes;
    size_t i = 0;
    while (i < piece.size()) {
        unsigned char c = static_cast<unsigned char>(piece[i]);
        size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        if (i + len > piece.size()) len = 1;
        std::string ch = piece.substr(i, len);
        auto it = utf8_to_byte_.find(ch);
        if (it != utf8_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes += ch;
        }
        i += len;
    }
    return bytes;
}

std::string Tokenizer::decode(const std::vector<int32_t>& tokens) const {
    std::string out;
    for (int32_t t : tokens) out += decode_token(t);
    return out;
}

std::string Tokenizer::format_qwen_chat(
    const std::string& user_content,
    const std::string& tools_json,
    bool reasoning_off) const {

    std::ostringstream oss;
    if (!tools_json.empty()) {
        // Exact Qwen4 Jinja render_tools template from trunk40.gguf
        oss << "<|im_start|>system\n"
            << "# Tools\n\n"
            << "You may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n"
            << "<tools>\n" << tools_json << "\n</tools>\n\n"
            << "If you choose to call a function, use exactly this format:\n"
            << "<tool_call>\n"
            << "<function={function-name}>\n"
            << "<parameter={parameter-name}>\n"
            << "{parameter-value}\n"
            << "</parameter>\n"
            << "</function>\n"
            << "</tool_call><|im_end|>\n";
    }
    oss << "<|im_start|>user\n" << user_content << "<|im_end|>\n"
        << "<|im_start|>assistant\n";
    if (reasoning_off) {
        oss << "<think>\n\n</think>\n\n";
    } else {
        oss << "<think>\n";
    }
    return oss.str();
}

std::vector<ParsedToolCall> Tokenizer::parse_tool_calls(const std::string& text) {
    std::vector<ParsedToolCall> calls;
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string{};
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    auto json_str = [](const std::string& v) {
        // Keep bare JSON literals/numbers/objects/arrays unquoted; quote strings
        if (!v.empty() && (v[0] == '{' || v[0] == '[' || v == "true" || v == "false" || v == "null")) {
            return v;
        }
        std::string out = "\"";
        for (char c : v) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else out.push_back(c);
        }
        out.push_back('"');
        return out;
    };

    size_t pos = 0;
    while (true) {
        size_t s = text.find("<tool_call>", pos);
        if (s == std::string::npos) break;
        size_t e = text.find("</tool_call>", s + 11);
        if (e == std::string::npos) break;
        std::string block = text.substr(s + 11, e - (s + 11));

        ParsedToolCall tc;
        // 1. Qwen4 XML format: <function=name><parameter=k>v</parameter></function>
        size_t fpos = block.find("<function=");
        if (fpos != std::string::npos) {
            size_t fend = block.find('>', fpos + 10);
            if (fend != std::string::npos) {
                tc.name = trim(block.substr(fpos + 10, fend - (fpos + 10)));
                std::string args = "{";
                bool first = true;
                size_t pcur = fend + 1;
                while (true) {
                    size_t ps = block.find("<parameter=", pcur);
                    if (ps == std::string::npos) break;
                    size_t pe = block.find('>', ps + 11);
                    if (pe == std::string::npos) break;
                    size_t pc = block.find("</parameter>", pe + 1);
                    if (pc == std::string::npos) break;
                    std::string pname = trim(block.substr(ps + 11, pe - (ps + 11)));
                    std::string pval  = trim(block.substr(pe + 1, pc - (pe + 1)));
                    if (!first) args += ",";
                    first = false;
                    args += "\"" + pname + "\":" + json_str(pval);
                    pcur = pc + 12;
                }
                args += "}";
                tc.arguments_json = std::move(args);
            }
        } else {
            // 2. Qwen2.5/Qwen3 JSON format: {"name": "...", "arguments": {...}}
            size_t npos = block.find("\"name\"");
            if (npos != std::string::npos) {
                size_t q1 = block.find('"', block.find(':', npos) + 1);
                size_t q2 = (q1 != std::string::npos) ? block.find('"', q1 + 1) : std::string::npos;
                if (q1 != std::string::npos && q2 != std::string::npos) {
                    tc.name = block.substr(q1 + 1, q2 - q1 - 1);
                }
            }
            size_t apos = block.find("\"arguments\"");
            if (apos != std::string::npos) {
                size_t b1 = block.find('{', apos);
                size_t b2 = block.rfind('}');
                if (b1 != std::string::npos && b2 != std::string::npos && b2 >= b1) {
                    int depth = 0;
                    size_t end_obj = b1;
                    for (size_t i = b1; i < block.size(); ++i) {
                        if (block[i] == '{') ++depth;
                        else if (block[i] == '}') { --depth; if (depth == 0) { end_obj = i; break; } }
                    }
                    tc.arguments_json = block.substr(b1, end_obj - b1 + 1);
                }
            }
        }
        if (!tc.name.empty()) calls.push_back(std::move(tc));
        pos = e + 12;
    }
    return calls;
}

} // namespace carbide
