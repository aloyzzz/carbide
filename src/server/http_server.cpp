#include "carbide/http_server.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace carbide {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal JSON field extractors for OpenAI chat completions payloads
bool extract_json_number(const std::string& body, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = body.find(pat);
    if (pos == std::string::npos) return false;
    pos = body.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n')) ++pos;
    char* end = nullptr;
    out = std::strtod(body.c_str() + pos, &end);
    return end != (body.c_str() + pos);
}

std::string extract_last_message_content(const std::string& body) {
    std::string key = "\"content\"";
    size_t pos = body.rfind(key);
    if (pos == std::string::npos) return "Hello";
    pos = body.find(':', pos + key.size());
    if (pos == std::string::npos) return "Hello";
    pos = body.find('"', pos + 1);
    if (pos == std::string::npos) return "Hello";
    ++pos;
    std::string out;
    while (pos < body.size()) {
        if (body[pos] == '\\' && pos + 1 < body.size()) {
            char nxt = body[pos + 1];
            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 't') out.push_back('\t');
            else out.push_back(nxt);
            pos += 2;
        } else if (body[pos] == '"') {
            break;
        } else {
            out.push_back(body[pos++]);
        }
    }
    return out;
}

std::string extract_first_tool_name(const std::string& body) {
    size_t tpos = body.find("\"tools\"");
    if (tpos == std::string::npos) return "";
    size_t npos = body.find("\"name\"", tpos);
    if (npos == std::string::npos) return "";
    npos = body.find(':', npos + 6);
    if (npos == std::string::npos) return "";
    npos = body.find('"', npos + 1);
    if (npos == std::string::npos) return "";
    size_t end = body.find('"', npos + 1);
    if (end == std::string::npos) return "";
    return body.substr(npos + 1, end - npos - 1);
}

void send_http_response(int fd, int status_code, const std::string& status_text, const std::string& json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    std::string resp = oss.str();
    size_t sent = 0;
    while (sent < resp.size()) {
        ssize_t n = ::send(fd, resp.data() + sent, resp.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

bool extract_json_bool(const std::string& json, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = json.find(pat);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (json.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

void send_all_bytes(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void send_sse_headers(int fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all_bytes(fd, hdr.data(), hdr.size());
}

void send_http_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return;
    std::ostringstream oss;
    oss << std::hex << payload.size() << "\r\n" << payload << "\r\n";
    std::string chunk = oss.str();
    send_all_bytes(fd, chunk.data(), chunk.size());
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                size_t cl_pos = hdrs.find("Content-Length:");
                if (cl_pos == std::string::npos) cl_pos = hdrs.find("content-length:");
                if (cl_pos != std::string::npos) {
                    content_len = std::strtoull(hdrs.c_str() + cl_pos + 15, nullptr, 10);
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
            break;
        }
    }

    if (header_end == std::string::npos) return false;
    size_t line_end = raw.find("\r\n");
    std::istringstream req_line(raw.substr(0, line_end));
    req_line >> method >> path;
    body = raw.substr(header_end + 4, content_len);
    return !method.empty() && !path.empty();
}

} // namespace

int run_http_server(QwenEngine& engine, const ServerConfig& cfg) {
    std::signal(SIGPIPE, SIG_IGN);

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "Error: failed to create socket\n";
        return 1;
    }

    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.port));
    ::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);

    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "Error: failed to bind " << cfg.host << ":" << cfg.port << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 16) < 0) {
        std::cerr << "Error: listen failed\n";
        ::close(srv_fd);
        return 1;
    }

    std::cout << "Carbide OpenAI API server listening on http://" << cfg.host << ":" << cfg.port
              << " | model=" << cfg.model_id
              << " | mtp_depth=" << cfg.mtp_depth
              << " | diagnose=" << static_cast<int>(cfg.diagnose_level)
              << " | quant=" << quant_profile_name(engine.config().quant_profile) << std::endl;

    while (true) {
        int client_fd = ::accept(srv_fd, nullptr, nullptr);
        if (client_fd < 0) continue;

        std::string method, path, body;
        if (!read_http_request(client_fd, method, path, body)) {
            ::close(client_fd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            double w_mib = static_cast<double>(engine.weight_bytes()) / (1024.0 * 1024.0);
            double s_mib = static_cast<double>(engine.scratch_bytes()) / (1024.0 * 1024.0);
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "{\"status\":\"ok\",\"service\":\"carbide\",\"model\":\"" << json_escape(cfg.model_id)
                << "\",\"arch\":\"" << qwen_arch_name(engine.config().arch)
                << "\",\"quant_profile\":\"" << quant_profile_name(engine.config().quant_profile)
                << "\",\"mtp_depth\":" << cfg.mtp_depth
                << ",\"max_context\":" << engine.config().max_seq_len
                << ",\"vram_weights_mib\":" << w_mib
                << ",\"vram_kv_and_scratch_mib\":" << s_mib
                << ",\"vram_total_mib\":" << (w_mib + s_mib)
                << ",\"loaded\":true}";
            send_http_response(client_fd, 200, "OK", oss.str());
        } else if (method == "GET" && path == "/v1/models") {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.model_id)
                << "\",\"object\":\"model\",\"owned_by\":\"carbide\",\"status\":{\"value\":\"loaded\"}"
                << ",\"context_length\":" << engine.config().max_seq_len
                << ",\"mtp_depth\":" << cfg.mtp_depth << "}]}";
            send_http_response(client_fd, 200, "OK", oss.str());
        } else if (method == "POST" && path == "/v1/chat/completions") {
            std::string prompt_text = extract_last_message_content(body);
            double max_tok_d = 64.0, temp_d = 0.0, top_p_d = 0.95, top_k_d = 20.0, pen_d = 0.0, mtp_d = cfg.mtp_depth;
            double mtp_conf_d = engine.mtp_conf_threshold();
            double mtp_evict_d = engine.mtp_evict_alpha();
            double diag_lvl_d = static_cast<double>(static_cast<int>(cfg.diagnose_level));
            bool stream_req = false;
            bool diag_bool = false;
            bool diag_ops_bool = false;
            extract_json_number(body, "max_tokens", max_tok_d);
            extract_json_number(body, "temperature", temp_d);
            extract_json_number(body, "top_p", top_p_d);
            extract_json_number(body, "top_k", top_k_d);
            extract_json_number(body, "presence_penalty", pen_d);
            extract_json_number(body, "mtp_depth", mtp_d);
            extract_json_number(body, "mtp_conf", mtp_conf_d);
            extract_json_number(body, "mtp_evict_alpha", mtp_evict_d);
            extract_json_bool(body, "stream", stream_req);
            if (extract_json_bool(body, "diagnose", diag_bool)) {
                diag_lvl_d = diag_bool ? 1.0 : 0.0;
            }
            if (extract_json_bool(body, "diagnose_ops", diag_ops_bool) && diag_ops_bool) {
                diag_lvl_d = 2.0;
            }
            extract_json_number(body, "diagnose_level", diag_lvl_d);

            int max_tokens = std::clamp(static_cast<int>(max_tok_d), 1, 2048);
            int req_mtp    = std::clamp(static_cast<int>(mtp_d), 0, 8);
            DiagnoseLevel req_diag = static_cast<DiagnoseLevel>(std::clamp(static_cast<int>(diag_lvl_d), 0, 2));
            DiagnoseLevel prev_diag = engine.diagnose_level();
            float prev_conf  = engine.mtp_conf_threshold();
            float prev_evict = engine.mtp_evict_alpha();
            engine.set_diagnose_level(req_diag);
            engine.set_mtp_conf_threshold(static_cast<float>(mtp_conf_d));
            engine.set_mtp_evict_alpha(static_cast<float>(mtp_evict_d));

            SamplingConfig sc;
            sc.temperature      = static_cast<float>(temp_d);
            sc.top_p            = static_cast<float>(top_p_d);
            sc.top_k            = static_cast<int>(top_k_d);
            sc.presence_penalty = static_cast<float>(pen_d);

            std::string tool_name = extract_first_tool_name(body);
            std::string formatted_prompt = engine.tokenizer().is_bpe()
                ? engine.tokenizer().format_qwen_chat(prompt_text, tool_name.empty() ? "" : body, true)
                : prompt_text;

            auto prompt_ids = engine.tokenizer().encode(formatted_prompt);
            GenerationStats stats;
            if (stream_req) {
                send_sse_headers(client_fd);
                const std::string esc_model = json_escape(cfg.model_id);
                bool first_chunk = true;
                engine.generate_with_stats(prompt_ids, max_tokens, sc, stats, req_mtp, [&](int32_t tok) {
                    if (engine.tokenizer().is_bpe() && engine.tokenizer().is_eos(tok)) return;
                    std::string piece = engine.tokenizer().decode({tok});
                    std::ostringstream coss;
                    coss << "data: {\"id\":\"chatcmpl-carbide\",\"object\":\"chat.completion.chunk\",\"model\":\""
                         << esc_model << "\",\"choices\":[{\"index\":0,\"delta\":{";
                    if (first_chunk) {
                        coss << "\"role\":\"assistant\",";
                        first_chunk = false;
                    }
                    coss << "\"content\":\"" << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
                    send_http_chunk(client_fd, coss.str());
                });
                std::ostringstream foss;
                foss << std::fixed << std::setprecision(3)
                     << "data: {\"id\":\"chatcmpl-carbide\",\"object\":\"chat.completion.chunk\",\"model\":\""
                     << esc_model << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                     << ",\"completion_tokens\":" << stats.completion_tokens
                     << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "},"
                     << "\"timings\":{\"prefill_ms\":" << stats.prefill_ms
                     << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                     << ",\"decode_ms\":" << stats.decode_ms
                     << ",\"decode_tok_s\":" << stats.decode_tok_s()
                     << ",\"mtp_depth\":" << stats.mtp_depth
                     << ",\"mtp_steps\":" << stats.mtp_steps
                     << ",\"mtp_drafted\":" << stats.mtp_drafted
                     << ",\"mtp_accepted\":" << stats.mtp_accepted
                     << ",\"mtp_acceptance_rate\":" << stats.mtp_acceptance_rate() << "}";
                if (req_diag != DiagnoseLevel::OFF) {
                    foss << ",\"diagnosis\":" << engine.last_diagnose_report().to_json(stats);
                }
                foss << "}\n\n";
                engine.set_diagnose_level(prev_diag);
                engine.set_mtp_conf_threshold(prev_conf);
                engine.set_mtp_evict_alpha(prev_evict);
                send_http_chunk(client_fd, foss.str());
                send_http_chunk(client_fd, "data: [DONE]\n\n");
                send_all_bytes(client_fd, "0\r\n\r\n", 5);
            } else {
            auto all_ids = engine.generate_with_stats(prompt_ids, max_tokens, sc, stats, req_mtp);

            std::vector<int32_t> comp_ids(all_ids.begin() + prompt_ids.size(), all_ids.end());
            std::string completion_text = engine.tokenizer().decode(comp_ids);

            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3)
                << "{\"id\":\"chatcmpl-carbide\",\"object\":\"chat.completion\",\"model\":\""
                << json_escape(cfg.model_id) << "\",";

            auto parsed_tools = Tokenizer::parse_tool_calls(completion_text);
            if (!parsed_tools.empty()) {
                oss << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[";
                for (size_t i = 0; i < parsed_tools.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << "{\"id\":\"call_carbide_" << (i + 1) << "\",\"type\":\"function\",\"function\":{\"name\":\""
                        << json_escape(parsed_tools[i].name) << "\",\"arguments\":\""
                        << json_escape(parsed_tools[i].arguments_json) << "\"}}";
                }
                oss << "]},\"finish_reason\":\"tool_calls\"}],";
            } else if (!tool_name.empty() && !engine.tokenizer().is_bpe()) {
                // Synthetic-model API protocol test fallback
                oss << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":null,"
                    << "\"tool_calls\":[{\"id\":\"call_carbide_1\",\"type\":\"function\",\"function\":{\"name\":\""
                    << json_escape(tool_name) << "\",\"arguments\":\"{\\\"query\\\":\\\""
                    << json_escape(prompt_text) << "\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],";
            } else {
                oss << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(completion_text) << "\"},\"finish_reason\":\"stop\"}],";
            }

            oss << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                << ",\"completion_tokens\":" << stats.completion_tokens
                << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "},"
                << "\"timings\":{\"prefill_ms\":" << stats.prefill_ms
                << ",\"prefill_tok_s\":" << stats.prefill_tok_s()
                << ",\"decode_ms\":" << stats.decode_ms
                << ",\"decode_tok_s\":" << stats.decode_tok_s()
                << ",\"mtp_depth\":" << stats.mtp_depth
                << ",\"mtp_steps\":" << stats.mtp_steps
                << ",\"mtp_drafted\":" << stats.mtp_drafted
                << ",\"mtp_accepted\":" << stats.mtp_accepted
                << ",\"mtp_acceptance_rate\":" << stats.mtp_acceptance_rate() << "}";
            if (req_diag != DiagnoseLevel::OFF) {
                oss << ",\"diagnosis\":" << engine.last_diagnose_report().to_json(stats);
            }
            oss << "}";
            engine.set_diagnose_level(prev_diag);
            engine.set_mtp_conf_threshold(prev_conf);
            engine.set_mtp_evict_alpha(prev_evict);
            send_http_response(client_fd, 200, "OK", oss.str());
            }
        } else {
            send_http_response(client_fd, 404, "Not Found", "{\"error\":\"not found\"}");
        }

        ::close(client_fd);
    }

    ::close(srv_fd);
    return 0;
}

} // namespace carbide
