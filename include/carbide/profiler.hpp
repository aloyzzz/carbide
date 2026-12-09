#pragma once

#include "carbide/mtp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace carbide {

// ============================================================================
// Two-Level Performance Diagnosis Mode
//   OFF     (0): Zero overhead, no profiling hooks executed.
//   SUMMARY (1): Graph-preserving phase & per-step breakdown (true prod speed).
//   OPS     (2): Deep per-op GPU-synchronized breakdown (bypasses graph replay
//                temporarily so each op category reflects true GPU exec time).
// ============================================================================
enum class DiagnoseLevel : int {
    OFF     = 0,
    SUMMARY = 1,
    OPS     = 2,
};

enum class DiagPhase : int {
    PREFILL   = 0,
    DECODE    = 1, // M=1 decode or MTP verify batch
    MTP_DRAFT = 2, // 1-layer MTP draft head
    COUNT     = 3,
};

enum class DiagOp : int {
    EMBD_LOOKUP = 0,
    PLE_HOST_LOOKUP,
    PLE_POSTOPS,
    HC_BROADCAST,
    HC_PRE_ATTN,
    QKV_PROJ,
    GDN_PROJ,
    GDN_RECURRENCE,
    QSA_ATTN,
    O_PROJ_HC_WRITE,
    HC_PRE_FFN,
    MOE_ROUTER,
    MOE_EXPERTS,
    MOE_SHARED_EXTRA,
    DENSE_FFN,
    HC_POST_FFN_WRITE,
    OUTPUT_HC,
    LM_HEAD,
    ARGMAX_SAMPLE,
    MTP_EH_PROJ,
    MTP_KV_PREFILL,
    DFLASH_CTX_PROJ,
    DFLASH_BACKBONE,
    DFLASH_LM_HEAD,
    DFLASH_SELECTOR,
    COUNT,
};

inline const char* diag_op_name(DiagOp op) {
    switch (op) {
        case DiagOp::EMBD_LOOKUP:       return "embd_lookup";
        case DiagOp::PLE_HOST_LOOKUP:   return "ple_host_lookup";
        case DiagOp::PLE_POSTOPS:       return "ple_postops";
        case DiagOp::HC_BROADCAST:      return "hc_broadcast";
        case DiagOp::HC_PRE_ATTN:       return "hc_pre_attn";
        case DiagOp::QKV_PROJ:          return "qkv_proj";
        case DiagOp::GDN_PROJ:          return "gdn_proj";
        case DiagOp::GDN_RECURRENCE:    return "gdn_recurrence";
        case DiagOp::QSA_ATTN:          return "qsa_attn";
        case DiagOp::O_PROJ_HC_WRITE:   return "o_proj_hc_write";
        case DiagOp::HC_PRE_FFN:        return "hc_pre_ffn";
        case DiagOp::MOE_ROUTER:        return "moe_router";
        case DiagOp::MOE_EXPERTS:       return "moe_experts";
        case DiagOp::MOE_SHARED_EXTRA:  return "moe_shared_extra";
        case DiagOp::DENSE_FFN:         return "dense_ffn";
        case DiagOp::HC_POST_FFN_WRITE: return "hc_post_ffn_write";
        case DiagOp::OUTPUT_HC:         return "output_hc";
        case DiagOp::LM_HEAD:           return "lm_head";
        case DiagOp::ARGMAX_SAMPLE:     return "argmax_sample";
        case DiagOp::MTP_EH_PROJ:       return "mtp_eh_proj";
        case DiagOp::MTP_KV_PREFILL:    return "mtp_kv_prefill";
        case DiagOp::DFLASH_CTX_PROJ:   return "dflash_ctx_proj";
        case DiagOp::DFLASH_BACKBONE:   return "dflash_backbone";
        case DiagOp::DFLASH_LM_HEAD:    return "dflash_lm_head";
        case DiagOp::DFLASH_SELECTOR:   return "dflash_selector";
        default:                        return "unknown";
    }
}

inline const char* diag_phase_name(DiagPhase p) {
    switch (p) {
        case DiagPhase::PREFILL:   return "prefill";
        case DiagPhase::DECODE:    return "decode_verify";
        case DiagPhase::MTP_DRAFT: return "mtp_draft";
        default:                   return "unknown";
    }
}

struct DiagOpBucket {
    double   total_ms = 0.0;
    uint64_t calls    = 0;

    void add(double ms) {
        total_ms += ms;
        ++calls;
    }
};

struct DiagMTPStepTrace {
    int    step     = 0;
    int    drafted  = 0;
    int    accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double promote_ms = 0.0;
};

struct DiagnoseReport {
    DiagnoseLevel level = DiagnoseLevel::OFF;

    // Graph capture telemetry
    bool decode_graph_ok       = false;
    bool verify_graph_ok       = false;
    bool mtp_draft_graph_ok    = false;
    bool graphs_bypassed       = false;
    bool prefix_cache_hit      = false;
    int  prefill_chunks        = 0;

    // Level 1: Prefill phase breakdown (ms)
    double prefill_embd_ms        = 0.0;
    double prefill_ple_ms         = 0.0;
    double prefill_trunk_ms       = 0.0;
    double prefill_output_head_ms = 0.0;
    double prefill_logits_d2h_ms  = 0.0;
    double prefill_mtp_kv_ms      = 0.0;
    double prefill_checkpoint_ms  = 0.0;

    // Level 1: Decode M=1 breakdown (MTP OFF)
    int    m1_steps      = 0;
    double m1_embd_ms    = 0.0;
    double m1_ple_ms     = 0.0;
    double m1_exec_ms    = 0.0;
    double m1_d2h_ms     = 0.0;

    // Level 1: MTP speculative decode breakdown (MTP ON)
    int    mtp_draft_calls      = 0;
    double mtp_draft_total_ms   = 0.0;
    double mtp_draft_embd_ms    = 0.0;
    double mtp_draft_capture_ms = 0.0;
    double mtp_draft_exec_ms    = 0.0;
    double mtp_draft_d2h_ms     = 0.0;

    int    mtp_verify_calls      = 0;
    double mtp_verify_total_ms   = 0.0;
    double mtp_verify_embd_ms    = 0.0;
    double mtp_verify_ple_ms     = 0.0;
    double mtp_verify_capture_ms = 0.0;
    double mtp_verify_exec_ms    = 0.0;
    double mtp_verify_sample_ms = 0.0;
    double mtp_verify_d2h_ms   = 0.0;
    double mtp_promote_ms      = 0.0;

    std::array<int, 9>    mtp_accept_hist{};
    std::array<int, 16>   mtp_verify_m_hist{};
    std::array<double, 16> mtp_verify_m_ms{};
    std::vector<DiagMTPStepTrace> step_traces;

    // Level 2: Per-phase, per-op GPU-synchronized buckets
    std::array<std::array<DiagOpBucket, static_cast<size_t>(DiagOp::COUNT)>,
               static_cast<size_t>(DiagPhase::COUNT)> ops{};

    void reset(DiagnoseLevel lvl) {
        *this = DiagnoseReport{};
        level = lvl;
        graphs_bypassed = (lvl == DiagnoseLevel::OPS);
    }

    void record_op(DiagPhase phase, DiagOp op, double ms) {
        ops[static_cast<size_t>(phase)][static_cast<size_t>(op)].add(ms);
    }

    double phase_ops_total_ms(DiagPhase phase) const {
        double sum = 0.0;
        for (const auto& b : ops[static_cast<size_t>(phase)]) sum += b.total_ms;
        return sum;
    }

    std::string format_text(const GenerationStats& stats, double est_roofline_tok_s = 0.0) const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2);
        oss << "\n================ Carbide Diagnosis Report (level="
            << (level == DiagnoseLevel::OPS ? "2/OPS-GPU-SYNC" : "1/SUMMARY-GRAPH-ON")
            << ") ================\n";
        oss << "  Tokens:    prompt=" << stats.prompt_tokens
            << "  completion=" << stats.completion_tokens
            << "  mtp_depth=" << stats.mtp_depth
            << "  prefix_hit=" << (prefix_cache_hit ? "yes" : "no")
            << "  prefill_chunks=" << prefill_chunks << "\n";
        oss << "  Speed:     prefill=" << stats.prefill_ms << " ms (" << stats.prefill_tok_s() << " tok/s)"
            << " | decode=" << stats.decode_ms << " ms (" << stats.decode_tok_s() << " tok/s)";
        if (est_roofline_tok_s > 0.0) {
            oss << "  [" << (stats.decode_tok_s() / est_roofline_tok_s * 100.0) << "% of "
                << est_roofline_tok_s << " tok/s M=1 roofline]";
        }
        oss << "\n";
        oss << "  Graphs:    decode=" << (decode_graph_ok ? "ON" : "OFF")
            << "  verify=" << (verify_graph_ok ? "ON" : "OFF")
            << "  mtp_draft=" << (mtp_draft_graph_ok ? "ON" : "OFF")
            << (graphs_bypassed ? "  (BYPASSED for per-op GPU timing)" : "") << "\n";

        // 1. Prefill phase breakdown
        if (stats.prefill_ms > 0.0) {
            auto pct = [&](double ms) { return (stats.prefill_ms > 0.0) ? (ms * 100.0 / stats.prefill_ms) : 0.0; };
            oss << "\n  [Prefill Phase Breakdown] total=" << stats.prefill_ms << " ms\n"
                << "    embd_lookup:    " << std::setw(8) << prefill_embd_ms        << " ms (" << std::setw(5) << pct(prefill_embd_ms)        << "%)\n"
                << "    ple_host_h2d:   " << std::setw(8) << prefill_ple_ms         << " ms (" << std::setw(5) << pct(prefill_ple_ms)         << "%)\n"
                << "    trunk_layers:   " << std::setw(8) << prefill_trunk_ms       << " ms (" << std::setw(5) << pct(prefill_trunk_ms)       << "%)\n"
                << "    output_head:    " << std::setw(8) << prefill_output_head_ms << " ms (" << std::setw(5) << pct(prefill_output_head_ms) << "%)\n"
                << "    mtp_kv_prefill: " << std::setw(8) << prefill_mtp_kv_ms      << " ms (" << std::setw(5) << pct(prefill_mtp_kv_ms)      << "%)\n"
                << "    logits_d2h:     " << std::setw(8) << prefill_logits_d2h_ms  << " ms (" << std::setw(5) << pct(prefill_logits_d2h_ms)  << "%)\n"
                << "    checkpoint:     " << std::setw(8) << prefill_checkpoint_ms  << " ms (" << std::setw(5) << pct(prefill_checkpoint_ms)  << "%)\n";
        }

        // 2. Decode breakdown (MTP ON vs M=1)
        if (stats.mtp_steps > 0) {
            double avg_step_ms  = stats.decode_ms / stats.mtp_steps;
            double avg_draft_ms = mtp_draft_total_ms / stats.mtp_steps;
            double avg_ver_ms   = mtp_verify_total_ms / stats.mtp_steps;
            double avg_tok_step = static_cast<double>(stats.completion_tokens) / stats.mtp_steps;
            auto pct = [&](double ms) { return (stats.decode_ms > 0.0) ? (ms * 100.0 / stats.decode_ms) : 0.0; };
            oss << "\n  [MTP Decode Breakdown] steps=" << stats.mtp_steps
                << "  avg=" << avg_step_ms << " ms/step"
                << "  tok/step=" << avg_tok_step
                << "  accept=" << stats.mtp_accepted << "/" << stats.mtp_drafted
                << " (" << (stats.mtp_acceptance_rate() * 100.0) << "%)\n"
                << "    mtp_draft (" << mtp_draft_calls << " calls):  " << std::setw(8) << mtp_draft_total_ms
                << " ms (" << std::setw(5) << pct(mtp_draft_total_ms) << "%) | " << avg_draft_ms << " ms/step"
                << " [embd=" << mtp_draft_embd_ms
                << (mtp_draft_capture_ms > 0.0 ? (" cap=" + std::to_string(static_cast<int>(mtp_draft_capture_ms + 0.5))) : "")
                << " exec=" << mtp_draft_exec_ms << " d2h=" << mtp_draft_d2h_ms << "]\n"
                << "    mtp_verify (" << mtp_verify_calls << " calls): " << std::setw(8) << mtp_verify_total_ms
                << " ms (" << std::setw(5) << pct(mtp_verify_total_ms) << "%) | " << avg_ver_ms << " ms/step"
                << " [embd=" << mtp_verify_embd_ms << " ple=" << mtp_verify_ple_ms
                << (mtp_verify_capture_ms > 0.0 ? (" cap=" + std::to_string(static_cast<int>(mtp_verify_capture_ms + 0.5))) : "")
                << " exec=" << mtp_verify_exec_ms << " samp=" << mtp_verify_sample_ms
                << " d2h=" << mtp_verify_d2h_ms << "]\n"
                << "    state_promote:        " << std::setw(8) << mtp_promote_ms
                << " ms (" << std::setw(5) << pct(mtp_promote_ms) << "%)\n";
            oss << "    accept_hist:          ";
            for (int k = 0; k <= std::min(stats.mtp_depth, 8); ++k) {
                oss << k << "/" << stats.mtp_depth << "=" << mtp_accept_hist[k] << "  ";
            }
            oss << "\n";
            bool any_m_hist = false;
            for (int m = 1; m < 16; ++m) if (mtp_verify_m_hist[m] > 0) { any_m_hist = true; break; }
            if (any_m_hist) {
                oss << "    verify_M_hist:        ";
                for (int m = 1; m < 16; ++m) {
                    if (mtp_verify_m_hist[m] > 0) {
                        double avg_m = mtp_verify_m_ms[m] / mtp_verify_m_hist[m];
                        oss << "M=" << m << ":" << mtp_verify_m_hist[m] << "(" << avg_m << "ms)  ";
                    }
                }
                oss << "\n";
            }
        } else if (m1_steps > 0) {
            auto pct = [&](double ms) { return (stats.decode_ms > 0.0) ? (ms * 100.0 / stats.decode_ms) : 0.0; };
            oss << "\n  [M=1 Decode Breakdown] steps=" << m1_steps
                << "  avg=" << (stats.decode_ms / m1_steps) << " ms/tok\n"
                << "    embd_lookup:  " << std::setw(8) << m1_embd_ms << " ms (" << std::setw(5) << pct(m1_embd_ms) << "%)\n"
                << "    ple_host_h2d: " << std::setw(8) << m1_ple_ms  << " ms (" << std::setw(5) << pct(m1_ple_ms)  << "%)\n"
                << "    body_exec:    " << std::setw(8) << m1_exec_ms << " ms (" << std::setw(5) << pct(m1_exec_ms) << "%)\n"
                << "    token_d2h:    " << std::setw(8) << m1_d2h_ms  << " ms (" << std::setw(5) << pct(m1_d2h_ms)  << "%)\n";
        }

        // 3. Level 2: Per-op GPU-synchronized breakdown (sorted hottest-first per phase)
        if (level == DiagnoseLevel::OPS) {
            for (int pi = 0; pi < static_cast<int>(DiagPhase::COUNT); ++pi) {
                DiagPhase phase = static_cast<DiagPhase>(pi);
                double p_tot = phase_ops_total_ms(phase);
                if (p_tot <= 0.0) continue;

                int denom = 1;
                const char* unit_lbl = "ms/req";
                if (phase == DiagPhase::DECODE) {
                    if (stats.mtp_steps > 0) { denom = stats.mtp_steps; unit_lbl = "ms/step"; }
                    else if (m1_steps > 0)   { denom = m1_steps;        unit_lbl = "ms/tok"; }
                } else if (phase == DiagPhase::MTP_DRAFT && stats.mtp_steps > 0) {
                    denom = stats.mtp_steps;
                    unit_lbl = "ms/step";
                }

                std::vector<std::pair<DiagOp, DiagOpBucket>> rows;
                for (int oi = 0; oi < static_cast<int>(DiagOp::COUNT); ++oi) {
                    const auto& b = ops[pi][oi];
                    if (b.calls > 0) rows.emplace_back(static_cast<DiagOp>(oi), b);
                }
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                    return a.second.total_ms > b.second.total_ms;
                });

                oss << "\n  [Per-Op GPU Breakdown: " << diag_phase_name(phase)
                    << "] sum=" << p_tot << " ms\n";
                oss << "    " << std::left << std::setw(20) << "Operation" << std::right
                    << std::setw(10) << "Total ms"
                    << std::setw(8)  << "Share"
                    << std::setw(9)  << "Calls"
                    << std::setw(11) << "Avg us"
                    << std::setw(11) << unit_lbl << "\n";
                oss << "    " << std::string(69, '-') << "\n";
                for (const auto& [op, b] : rows) {
                    double share = b.total_ms * 100.0 / p_tot;
                    double avg_us = (b.calls > 0) ? (b.total_ms * 1000.0 / b.calls) : 0.0;
                    double per_unit = b.total_ms / std::max(1, denom);
                    oss << "    " << std::left << std::setw(20) << diag_op_name(op) << std::right
                        << std::setw(10) << b.total_ms
                        << std::setw(7)  << share << "%"
                        << std::setw(9)  << b.calls
                        << std::setw(11) << avg_us
                        << std::setw(11) << per_unit << "\n";
                }
            }
        }

        // 4. Automated bottleneck hints
        oss << "\n  [Bottleneck Hints]\n";
        bool any_hint = false;
        if (stats.prefill_ms > 0.0 && prefill_mtp_kv_ms > 0.15 * stats.prefill_ms) {
            oss << "    * MTP KV prefill takes " << (prefill_mtp_kv_ms * 100.0 / stats.prefill_ms)
                << "% of prefill (" << prefill_mtp_kv_ms << " ms) — batching MTP eh_proj/enorm/hnorm across tokens will cut this.\n";
            any_hint = true;
        }
        if (stats.prefill_ms > 0.0 && prefill_ple_ms > 0.10 * stats.prefill_ms) {
            oss << "    * Host PLE lookup + H2D takes " << (prefill_ple_ms * 100.0 / stats.prefill_ms)
                << "% of prefill (" << prefill_ple_ms << " ms).\n";
            any_hint = true;
        }
        if (stats.mtp_steps > 0 && mtp_draft_total_ms > 0.30 * stats.decode_ms) {
            oss << "    * MTP draft takes " << (mtp_draft_total_ms * 100.0 / stats.decode_ms)
                << "% of decode (" << (mtp_draft_total_ms / stats.mtp_steps) << " ms/step across "
                << mtp_draft_calls << " draft calls).\n";
            any_hint = true;
        }
        if (!graphs_bypassed && stats.mtp_steps > 0 && (!verify_graph_ok || !mtp_draft_graph_ok)) {
            oss << "    * Graph capture fallback active (verify=" << (verify_graph_ok ? "ON" : "FALLBACK")
                << ", mtp_draft=" << (mtp_draft_graph_ok ? "ON" : "FALLBACK") << ") — host enqueue overhead may be significant.\n";
            any_hint = true;
        }
        if (level == DiagnoseLevel::OPS) {
            for (DiagPhase p : {DiagPhase::PREFILL, DiagPhase::DECODE}) {
                double pt = phase_ops_total_ms(p);
                if (pt <= 0.0) continue;
                int best_i = -1;
                double best_ms = 0.0;
                for (int oi = 0; oi < static_cast<int>(DiagOp::COUNT); ++oi) {
                    if (ops[static_cast<size_t>(p)][oi].total_ms > best_ms) {
                        best_ms = ops[static_cast<size_t>(p)][oi].total_ms;
                        best_i = oi;
                    }
                }
                if (best_i >= 0) {
                    oss << "    * Top " << diag_phase_name(p) << " GPU op: "
                        << diag_op_name(static_cast<DiagOp>(best_i)) << " ("
                        << best_ms << " ms, " << (best_ms * 100.0 / pt) << "% of "
                        << diag_phase_name(p) << ").\n";
                    any_hint = true;
                }
            }
        }
        if (!any_hint) {
            oss << "    * Run with level=2 (--diagnose-ops / \"diagnose_level\":2) for per-op GPU hotspot breakdown.\n";
        }
        oss << "========================================================================\n";
        return oss.str();
    }

    std::string to_json(const GenerationStats& stats) const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3);
        oss << "{\"level\":" << static_cast<int>(level)
            << ",\"graphs\":{\"decode\":" << (decode_graph_ok ? "true" : "false")
            << ",\"verify\":" << (verify_graph_ok ? "true" : "false")
            << ",\"mtp_draft\":" << (mtp_draft_graph_ok ? "true" : "false")
            << ",\"bypassed_for_ops\":" << (graphs_bypassed ? "true" : "false") << "}"
            << ",\"prefix_cache_hit\":" << (prefix_cache_hit ? "true" : "false")
            << ",\"prefill_chunks\":" << prefill_chunks
            << ",\"prefill_ms\":{\"total\":" << stats.prefill_ms
            << ",\"embd\":" << prefill_embd_ms
            << ",\"ple\":" << prefill_ple_ms
            << ",\"trunk\":" << prefill_trunk_ms
            << ",\"output_head\":" << prefill_output_head_ms
            << ",\"mtp_kv\":" << prefill_mtp_kv_ms
            << ",\"logits_d2h\":" << prefill_logits_d2h_ms
            << ",\"checkpoint\":" << prefill_checkpoint_ms << "}"
            << ",\"decode_ms\":{\"total\":" << stats.decode_ms
            << ",\"m1_steps\":" << m1_steps
            << ",\"m1_embd\":" << m1_embd_ms
            << ",\"m1_ple\":" << m1_ple_ms
            << ",\"m1_exec\":" << m1_exec_ms
            << ",\"m1_d2h\":" << m1_d2h_ms
            << ",\"mtp_draft_calls\":" << mtp_draft_calls
            << ",\"mtp_draft_total\":" << mtp_draft_total_ms
            << ",\"mtp_draft_embd\":" << mtp_draft_embd_ms
            << ",\"mtp_draft_capture\":" << mtp_draft_capture_ms
            << ",\"mtp_draft_exec\":" << mtp_draft_exec_ms
            << ",\"mtp_draft_d2h\":" << mtp_draft_d2h_ms
            << ",\"mtp_verify_calls\":" << mtp_verify_calls
            << ",\"mtp_verify_total\":" << mtp_verify_total_ms
            << ",\"mtp_verify_embd\":" << mtp_verify_embd_ms
            << ",\"mtp_verify_ple\":" << mtp_verify_ple_ms
            << ",\"mtp_verify_capture\":" << mtp_verify_capture_ms
            << ",\"mtp_verify_exec\":" << mtp_verify_exec_ms
            << ",\"mtp_verify_sample\":" << mtp_verify_sample_ms
            << ",\"mtp_verify_d2h\":" << mtp_verify_d2h_ms
            << ",\"mtp_promote\":" << mtp_promote_ms << "}";

        if (level == DiagnoseLevel::OPS) {
            oss << ",\"ops\":{";
            bool first_phase = true;
            for (int pi = 0; pi < static_cast<int>(DiagPhase::COUNT); ++pi) {
                DiagPhase phase = static_cast<DiagPhase>(pi);
                double pt = phase_ops_total_ms(phase);
                if (pt <= 0.0) continue;
                if (!first_phase) oss << ",";
                first_phase = false;
                oss << "\"" << diag_phase_name(phase) << "\":{";
                bool first_op = true;
                for (int oi = 0; oi < static_cast<int>(DiagOp::COUNT); ++oi) {
                    const auto& b = ops[pi][oi];
                    if (b.calls == 0) continue;
                    if (!first_op) oss << ",";
                    first_op = false;
                    oss << "\"" << diag_op_name(static_cast<DiagOp>(oi)) << "\":{"
                        << "\"ms\":" << b.total_ms
                        << ",\"calls\":" << b.calls
                        << ",\"pct\":" << (b.total_ms * 100.0 / pt) << "}";
                }
                oss << "}";
            }
            oss << "}";
        }
        oss << "}";
        return oss.str();
    }
};

} // namespace carbide
