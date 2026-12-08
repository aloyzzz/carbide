#pragma once

#include "carbide/engine.hpp"

#include <string>

namespace carbide {

struct ServerConfig {
    std::string   host           = "127.0.0.1";
    int           port           = 8091;
    std::string   model_id       = "carbide-qwen4-35b-a3b-q4";
    int           mtp_depth      = 3;
    DiagnoseLevel diagnose_level = DiagnoseLevel::OFF;
};

// Blocking single-slot HTTP/1.1 OpenAI-compatible inference server
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions
int run_http_server(QwenEngine& engine, const ServerConfig& cfg);

} // namespace carbide
