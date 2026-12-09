#pragma once

#include "carbide/dflash2.hpp"
#include "carbide/gguf.hpp"
#include "carbide/kernels.hpp"
#include "carbide/kv_cache.hpp"
#include "carbide/l0_graph.hpp"
#include "carbide/memory.hpp"
#include "carbide/model_config.hpp"
#include "carbide/mtp.hpp"
#include "carbide/profiler.hpp"
#include "carbide/repacker.hpp"
#include "carbide/tokenizer.hpp"
#include "carbide/types.hpp"

#include <array>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace carbide {

struct QwenModelWeights {
    QwenModelConfig config;
    StaticArena weight_arena;
    StaticArena host_embd_arena;     // Host-resident token_embd (0 VRAM when untied from lm_head)
    bool token_embd_on_host = false;

    PackedWeightMatrix token_embd; // Q6_K (Q4_K_M) or Q8_0 (Q4_K_L) or F16 or W4
    PackedWeightMatrix lm_head;    // Q6_K (Q4_K_M) or Q8_0 (Q4_K_L) or F16
    const half_t* final_norm = nullptr; // [H]

    // Qwen4 Final Hyper-Connection Head (collapses 4-branch R -> [H] before lm_head)
    bool               has_output_hc  = false;
    const half_t*      output_hc_norm = nullptr; // [hc * H]
    PackedWeightMatrix output_hc_down;           // [hc_lr, hc * H]
    PackedWeightMatrix output_hc_up;             // [hc * H, hc_lr]

    std::vector<TransformerLayerWeights> layers;
    MTPHeadWeights     mtp_head;     // Optional 1-layer W4A16 MTP speculative draft head
    DFlash2HeadWeights dflash2_head; // Optional 5-layer DFlash2 parallel block-diffusion draft head
    size_t total_weight_bytes            = 0;
    size_t active_weight_bytes_per_token = 0; // Accurate for MoE decode roofline
};

// ============================================================================
// Self-Test & Roofline Telemetry Results
// ============================================================================
struct KernelCheckResult {
    std::string name;
    bool passed        = false;
    double max_abs_err = 0.0;
    double cosine_sim  = 0.0;
};

struct SelfTestReport {
    bool all_passed = false;
    std::vector<KernelCheckResult> checks;
    std::string summary() const;
};

// ============================================================================
// Qwen Inference Engine (Static Arena + Chunked Prefill + Decode Graph)
// ============================================================================
class QwenEngine {
public:
    QwenEngine() = default;
    ~QwenEngine();
    QwenEngine(const QwenEngine&) = delete;
    QwenEngine& operator=(const QwenEngine&) = delete;

    // Initialize from a synthetic Q4_K_M / Q4_K_L quantized model (for testing & benchmarking)
    bool init_synthetic(const QwenModelConfig& cfg, uint32_t seed = 1337);

    // Initialize from a repacked .b60w4 file
    bool init_from_b60w4(const std::string& b60w4_path, std::string& err_out);

    // Initialize directly from a GGUF file (Qwen2.5, Qwen3 Dense/MoE, Qwen4 Hybrid)
    // Automatically loads BPE tokenizer, repacks Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL to B60 VNNI-2
    bool init_from_gguf(const std::string& gguf_path, int max_context_override, std::string& err_out,
                        const std::string& ple_gguf_path = "", int mtp_depth_override = -1,
                        const std::string& mtp_gguf_path = "", bool strict_vram = false,
                        const std::string& dflash_gguf_path = "");

    // Reset KV cache and GDN state for a new conversation
    void reset_state();
    // Invalidate cached multi-turn prefix checkpoint (forces fresh prefill on next generate)
    void clear_prefix_cache();
    int  prefix_cache_hits() const { return prefix_cache_hits_; }

    // Forward pass for `M` tokens starting at `start_pos`. Returns logits [vocab_size] for the last token.
    std::vector<float> forward(const std::vector<int32_t>& tokens, int start_pos);

    // Batched forward pass returning logits [M][vocab_size] for all M tokens (used by MTP verification)
    std::vector<std::vector<float>> forward_batch_logits(
        const std::vector<int32_t>& tokens, int start_pos, bool use_spec_slots = true);

    // Testing hook: force draft token mismatches on every speculative round to stress rollback
    void set_force_mtp_mismatch(bool force) { force_mtp_mismatch_ = force; }
    // Dynamic MTP confidence cutoff: stop drafting early when max_prob < threshold (0.0 = disabled)
    void set_mtp_conf_threshold(float thresh) { mtp_conf_threshold_ = thresh; }
    float mtp_conf_threshold() const { return mtp_conf_threshold_; }
    void set_mtp_evict_alpha(float alpha) { mtp_evict_alpha_ = alpha; }
    float mtp_evict_alpha() const { return mtp_evict_alpha_; }
    bool mtp_enabled() const { return weights_.mtp_head.enabled; }
    bool dflash2_enabled() const { return weights_.dflash2_head.enabled; }
    // DFlash2 knobs; block override and vocab limit must be set before init (buffers sized at init)
    void set_dflash2_block_override(int b) { dflash2_block_override_ = b; }
    void set_dflash2_vocab_limit(int n) { dflash2_vocab_limit_ = n; }
    void set_dflash2_probe(bool on) { dflash2_probe_ = on; }
    // Synthetic DFlash2 test initializer (attaches a synthetic 5-layer DFlash2 head to an initialized engine)
    void init_synthetic_dflash2(uint32_t seed = 4242);

    // Two-level performance diagnosis mode (OFF, SUMMARY=graph-preserving, OPS=GPU-synced per-op)
    void set_diagnose_level(DiagnoseLevel lvl) { diagnose_level_ = lvl; }
    DiagnoseLevel diagnose_level() const { return diagnose_level_; }
    const DiagnoseReport& last_diagnose_report() const { return diag_report_; }
    double estimated_decode_roofline_tok_s() const;

    // Chunked prefill + autoregressive decode loop (uses MTP if cfg.mtp_depth > 0)
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_tokens,
        int max_new_tokens,
        const SamplingConfig& sampling);

    // Full generation with timing, MTP telemetry, and optional per-token streaming callback
    std::vector<int32_t> generate_with_stats(
        const std::vector<int32_t>& prompt_tokens,
        int max_new_tokens,
        const SamplingConfig& sampling,
        GenerationStats& stats_out,
        int mtp_depth_override = -1,
        std::function<void(int32_t)> on_token = nullptr);

    const Tokenizer& tokenizer() const { return tokenizer_; }

    // Sample next token from logits using Qwen temperature / top-k / top-p / presence penalty
    int32_t sample_token(
        const std::vector<float>& logits,
        const std::vector<int32_t>& history,
        const SamplingConfig& sampling,
        uint64_t& rng_state) const;

    const QwenModelConfig& config() const { return weights_.config; }
    size_t weight_bytes() const { return weights_.total_weight_bytes; }
    size_t active_weight_bytes() const { return weights_.active_weight_bytes_per_token; }
    size_t scratch_bytes() const { return scratch_arena_.used_bytes(); }

    // Print B60 VRAM budget & roofline estimate for this model + quant profile
    std::string vram_and_roofline_report() const;

private:
    void init_backend_queue();
    void init_arena(StaticArena& arena, size_t bytes);
    void build_moe_device_table(TransformerLayerWeights& lw, const QwenModelConfig& cfg);
    void init_scratch_and_kv();
    void prepare_ple_embeddings(const int32_t* tokens, int M);
    half_t* ple_host_ptr(size_t needed_elems);
    void compute_ple_row_into(int32_t tok, int32_t prev0, int32_t prev1, half_t* dst_m);
    void start_ple_prefetch_slot(int slot, int32_t tok, int32_t prev0, int32_t prev1);
    void run_layer_weights(
        const TransformerLayerWeights& lw, int gdn_idx, int kv_layer_idx,
        int start_pos, int M, const int32_t* dev_start_pos = nullptr,
        const uint32_t* gdn_src_slots = nullptr, const uint32_t* gdn_dst_slots = nullptr);
    void run_layer(
        int layer_idx, int kv_layer_idx, int start_pos, int M,
        const int32_t* dev_start_pos = nullptr,
        const uint32_t* gdn_src_slots = nullptr, const uint32_t* gdn_dst_slots = nullptr);
    void run_decode_m1_body(int start_pos, const int32_t* dev_start_pos, int sample_mode,
                            const SamplingConfig* sampling = nullptr, uint32_t rng_seed = 42,
                            const MutableDecodeArgs* dev_args = nullptr);
    void run_verify_body(int start_pos, int M, const int32_t* dev_start_pos,
                         const uint32_t* gdn_src_slots, const uint32_t* gdn_dst_slots,
                         bool gpu_argmax = false, int layer_beg = 0, int layer_end = -1,
                         bool run_head = true);
    std::vector<int32_t> forward_batch_sampled(
        const std::vector<int32_t>& tokens, int start_pos,
        const SamplingConfig& sampling, uint64_t& rng_state,
        bool use_spec_slots = true);
    void mark_seen_host_tokens(const int32_t* tokens, int count);
    int32_t forward_decode_greedy(int32_t token_id, int pos);
    int32_t forward_decode_sampled(int32_t token_id, int pos, const SamplingConfig& sampling, uint64_t& rng_state);
    void lookup_embeddings_to_device(const int32_t* tokens, int M, half_t* dst_device);
    int32_t mtp_draft_next(int32_t token_id, int mtp_pos, half_t* h_state_inout, float* out_max_prob = nullptr);
    std::vector<int32_t> mtp_draft_k(int32_t first_token_id, int start_pos, int k_draft, half_t* h_state_inout,
                                     std::vector<float>* out_confs = nullptr);
    void dflash2_append_context(int M_ctx);
    std::vector<int32_t> dflash2_draft_block(int32_t anchor_token_id, int ctx_pos, std::vector<float>* out_confs = nullptr);
    void flush_pending_gdn_specla();

#ifdef CARBIDE_USE_SYCL
    std::unique_ptr<sycl::queue> owned_queue_;
#endif
    ExecContext ctx_;
    Tokenizer tokenizer_;
    QwenModelWeights weights_;
    StaticArena scratch_arena_;
    PagedKVCache kv_cache_;
    GDNStatePool gdn_pool_;
    DecodeGraphCapture decode_graph_;
    static constexpr int VERIFY_GRAPH_CACHE_MAX = 8; // independent captured graphs for M=1..8
    std::array<DecodeGraphCapture, VERIFY_GRAPH_CACHE_MAX + 1> verify_graphs_;
    std::array<DecodeGraphCapture, VERIFY_GRAPH_CACHE_MAX + 1> verify_pre_ple_graphs_;
    int first_ple_layer_ = -1;
    DecodeGraphCapture mtp_draft_graph_;
    std::array<DecodeGraphCapture, VERIFY_GRAPH_CACHE_MAX> mtp_draft_k_graphs_;
    DFlash2SlidingKVCache dflash2_kv_;
    DecodeGraphCapture    dflash2_draft_graph_;
    bool                  dflash2_draft_graph_tried_ = false;
    bool                  dflash2_draft_graph_ok_    = false;
    int                   dflash2_tap_slot_[64]{}; // maps target layer_idx -> tap slot [0..4] or -1
    PackedWeightMatrix    df_lm_head_view_;          // prefix view of lm_head for the draft top-16 (--dflash-vocab)
    half_t*               df_epilogue_tap_dst_ = nullptr; // tap row target fused into the next MoE HC reduce
    bool                  df_tap_done_ = false;
    int                   dflash2_block_override_ = 0;
    int                   dflash2_vocab_limit_ = 0;
    bool                  dflash2_probe_ = false;
    void apply_dflash2_vocab_view();
    MoEBatchedScratch  moe_batched_scratch_;
    VerifyParams       host_verify_params_{};
    VerifyParams*      dev_verify_params_ = nullptr;
    int                mtp_kv_layer_idx_  = -1;
    int                mtp_kv_seq_len_    = 0;

    // Static scratchpad buffers (allocated once in scratch_arena_, zero runtime allocs)
    int32_t* buf_token_ids_ = nullptr; // [max_chunk]
    half_t*  buf_x_         = nullptr; // [max_chunk, H]
    half_t*  buf_x_norm_    = nullptr; // [max_chunk, H]
    half_t*  buf_qkv_       = nullptr; // [max_chunk, (H_q + 2*H_kv)*D]
    half_t*  buf_q_tmp_     = nullptr; // [max_chunk, H_q*D] (unfused M>1 QKV)
    half_t*  buf_k_tmp_     = nullptr; // [max_chunk, H_kv*D]
    half_t*  buf_v_tmp_     = nullptr; // [max_chunk, H_kv*D]
    half_t*  buf_attn_out_  = nullptr; // [max_chunk, H_q*D]
    half_t*  buf_mlp_mid_   = nullptr; // [max(chunk*mid_d, (top_k+1)*moe_N_ff)]
    half_t*  buf_logits_    = nullptr; // [vocab_size]
    half_t*  buf_moe_r_     = nullptr; // [max_chunk, num_experts]
    half_t*  buf_moe_tmp_   = nullptr; // [max_chunk, H]
    int32_t* buf_topk_id_   = nullptr; // [max_chunk, K_top]
    float*   buf_topk_w_    = nullptr; // [max_chunk, K_top]
    float*   buf_gdn_alpha_ = nullptr; // [gdn_num_v_heads]
    float*   buf_gdn_beta_  = nullptr; // [gdn_num_v_heads]
    // Qwen4 Hyper-Connections, GDN, and Shared-Expert Gate scratchpads
    half_t*  buf_hc_R_      = nullptr; // [max_chunk, hc * H]
    half_t*  buf_hc_xn_     = nullptr; // [max_chunk, hc * H]
    half_t*  buf_hc_lo_     = nullptr; // [max_chunk, hc_lr]
    half_t*  buf_hc_gate_   = nullptr; // [max_chunk, hc * H]
    half_t*  buf_hc_inj_    = nullptr; // [max_chunk, hc]
    float*   buf_hc_rrms_   = nullptr; // [MAX_VERIFY_SPEC * hc] zero-copy HC rrms scalars
    half_t*  buf_gdn_z_     = nullptr; // [max_chunk, gdn_v_dim]
    half_t*  buf_gdn_al_h_  = nullptr; // [max_chunk, gdn_num_v_heads]
    half_t*  buf_gdn_be_h_  = nullptr; // [max_chunk, gdn_num_v_heads]
    float*   buf_gdn_conv_  = nullptr; // [gdn_conv_channels]
    half_t*  buf_shexp_out_ = nullptr; // [max_chunk, H]
    // Qwen4 External N-Gram PLE host mmap & device scratchpads
    GGUFFile       ple_gguf_;
    const uint8_t* ple_table_data_    = nullptr;
    uint64_t       ple_table_rows_    = 0;
    GGMLType       ple_table_type_    = GGMLType::IQ4_NL;
    int32_t        ple_prev_tokens_[2] = {-1, -1};
    half_t*        buf_ple_emb_       = nullptr; // [max_chunk, H]
    half_t*        buf_ple_key_       = nullptr; // [max_chunk, hc * H]
    half_t*        buf_ple_val_       = nullptr; // [max_chunk, H]
    float*         buf_ple_hist_      = nullptr; // [hc * H * (conv_kernel - 1) * ngram_size]
    float*         buf_ple_tmp_       = nullptr; // [hc * H * 2] (gated + normed)
    // MTP speculative draft & batch verify scratchpads
    half_t*  buf_mtp_h_        = nullptr; // [H] committed/draft hidden state
    half_t*  buf_mtp_eh_       = nullptr; // [2 * H] concat [norm(emb), norm(h)]
    half_t*  buf_mtp_tmp_      = nullptr; // [H]
    int32_t* buf_mtp_draft_ids_= nullptr; // [MAX_VERIFY_SPEC] on-device multi-step draft output IDs
    float*   buf_mtp_draft_confs_ = nullptr; // [MAX_VERIFY_SPEC] on-device multi-step draft max_prob scalars
    int32_t* buf_mtp_step_pos_ = nullptr; // [MAX_VERIFY_SPEC] on-device per-step KV positions for k-step graph
    // DFlash2 scratchpads (allocated only when dflash2_head.enabled)
    half_t*  buf_df_taps_      = nullptr; // [max_chunk, num_taps * H] captured target layer hidden states
    half_t*  buf_df_ctx_h_     = nullptr; // [max_chunk, H] projected target context hidden states
    float*   buf_df_x_         = nullptr; // [B, H] FP32 block residual stream (preserves BF16 >65504 outliers!)
    half_t*  buf_df_anchor_emb_= nullptr; // [H] staged anchor FP16 embedding before graph replay
    half_t*  buf_df_x_norm_    = nullptr; // [B, H]
    half_t*  buf_df_sub_in_    = nullptr; // [B, H] post-prepare-conv sublayer input
    half_t*  buf_df_sub_out_   = nullptr; // [B, H] raw sublayer output before finish-conv
    half_t*  buf_df_conv_proj_ = nullptr; // [B, conv_proj_dim] (8 x 512)
    half_t*  buf_df_q_         = nullptr; // [B, q_dim] (8 x 2048)
    half_t*  buf_df_k_         = nullptr; // [max_chunk, kv_dim] (256 x 256)
    half_t*  buf_df_v_         = nullptr; // [max_chunk, kv_dim] (256 x 256)
    half_t*  buf_df_mlp_mid_   = nullptr; // [B, intermediate_size] (8 x 6144)
    half_t*  buf_df_sel_h_     = nullptr; // [B - 1, selector_rank] (7 x 256)
    int32_t* buf_df_topk_ids_  = nullptr; // [B - 1, selector_top_k] (7 x 16)
    float*   buf_df_topk_vals_ = nullptr; // [B - 1, selector_top_k] (7 x 16)
    float*   buf_df_part_vals_ = nullptr; // [B, ceil(vocab / 256) * 16]
    int32_t* buf_df_part_idx_  = nullptr; // [B, ceil(vocab / 256) * 16]
    int32_t* buf_df_anchor_id_ = nullptr; // [1] device anchor token ID
    int32_t* buf_df_ctx_pos_   = nullptr; // [1] device current draft KV seq_len
    int32_t* buf_df_draft_ids_ = nullptr; // [B - 1] selected draft token IDs (7)
    float*   buf_df_draft_confs_ = nullptr; // [B - 1] selected draft confidences (7)
    // Qwen4 QSA long-context sparse indexer scratch (active when seq_len > 2560)
    int8_t*  buf_qsa_k_blk_    = nullptr; // [max_qsa_blocks, 128]
    half_t*  buf_qsa_k_sc_     = nullptr; // [max_qsa_blocks]
    int32_t* buf_qsa_sel_      = nullptr; // [512] selected 4-token block indices
    int      qsa_max_blocks_   = 0;
    half_t*  buf_batch_logits_ = nullptr; // [MAX_VERIFY_SPEC, vocab_size]
    // GPU Argmax scratchpads (reads back only 4-8 bytes per greedy decode/draft step!)
    float*   buf_argmax_val_    = nullptr; // [MAX_VERIFY_SPEC * 2048] partial max values
    int32_t* buf_argmax_idx_    = nullptr; // [MAX_VERIFY_SPEC * 2048] partial max indices
    float*   buf_argmax_sum_    = nullptr; // [2048] partial exp sums for max_prob confidence
    int32_t* buf_argmax_out_    = nullptr; // [1] final winning token id
    float*   buf_draft_conf_    = nullptr; // [1] draft max_prob confidence scalar
    int32_t* buf_verify_tokens_ = nullptr; // [MAX_VERIFY_SPEC] GPU-sampled verify token ids
    uint8_t* buf_seen_tokens_   = nullptr; // [vocab_size] GPU presence-penalty seen-token mask
    int32_t* buf_seen_tok_tmp_  = nullptr; // [max_chunk] device staging for mark_seen_tokens
    // Pre-allocated host buffers (zero per-token heap allocations)
    std::vector<half_t>  host_embd_buf_;
    std::vector<half_t>  host_ple_emb_;
    half_t*              pinned_ple_emb_ = nullptr; // sycl::malloc_host pinned staging for zero-stall async PLE DMA
    size_t               pinned_ple_cap_ = 0;
    std::vector<float>   host_ple_row_;
    // Direct-mapped host RAM cache for hot PLE n-gram rows (32K slots x 128 fp16 = ~8 MiB)
    struct PLECacheEntry {
        uint64_t row_idx = ~0ULL;
        half_t   vals[128];
    };
    std::vector<PLECacheEntry> ple_row_cache_;
    static constexpr int PLE_CACHE_STRIPES = 128;
    std::array<std::mutex, PLE_CACHE_STRIPES> ple_cache_locks_;
    // Persistent 8-thread PLE worker pool (parallel IQ4_NL lookup + dequant for verify & prefill)
    static constexpr int PLE_POOL_THREADS = 8;
    static constexpr int PLE_QUEUE_CAP    = 512;
    struct PLEJob {
        int32_t tok = 0, prev0 = -1, prev1 = -1;
        half_t* dst = nullptr;
    };
    void start_ple_worker();
    void stop_ple_worker();
    void drain_ple_worker();
    std::array<std::thread, PLE_POOL_THREADS> ple_workers_;
    bool                               ple_pool_started_ = false;
    std::mutex                         ple_mu_;
    std::condition_variable            ple_cv_in_;
    std::condition_variable            ple_cv_done_;
    std::array<PLEJob, PLE_QUEUE_CAP>  ple_jobs_{};
    int                                ple_jobs_head_ = 0;
    int                                ple_jobs_tail_ = 0;
    int                                ple_jobs_queued_ = 0;
    int                                ple_jobs_inflight_ = 0;
    bool                               ple_worker_stop_ = false;
    std::array<int32_t, MAX_VERIFY_SPEC> ple_prefetch_toks_{};
    int                                  ple_prefetch_count_ = 0;
    // Single-user prefix-reuse checkpoint state
    std::vector<int32_t> cached_prompt_tokens_;
    std::vector<float>   cached_prompt_logits_;
    bool                 has_prefix_checkpoint_ = false;
    int                  prefix_cache_hits_     = 0;
    int32_t              cached_ple_prev_[2]    = {-1, -1};
    float*               buf_ple_hist_ckpt_     = nullptr;
    half_t*              buf_mtp_h_ckpt_        = nullptr;
    uint8_t*             buf_seen_tokens_ckpt_  = nullptr;

    bool decode_graph_tried_  = false;
    bool decode_graph_ok_     = false;
    int  decode_graph_mode_   = 0; // 0=none, 1=logits, 2=greedy_argmax, 3=gpu_sampled
    std::array<bool, VERIFY_GRAPH_CACHE_MAX + 1> verify_graph_tried_{};
    std::array<bool, VERIFY_GRAPH_CACHE_MAX + 1> verify_graph_ok_{};
    std::array<bool, VERIFY_GRAPH_CACHE_MAX + 1> verify_graph_argmax_{};
    bool verify_graph_any_ok_    = false;
    bool mtp_draft_graph_tried_  = false;
    bool mtp_draft_graph_ok_     = false;
    std::array<bool, VERIFY_GRAPH_CACHE_MAX> mtp_draft_k_graph_tried_{};
    std::array<bool, VERIFY_GRAPH_CACHE_MAX> mtp_draft_k_graph_ok_{};
    bool force_mtp_mismatch_     = false;
    float mtp_conf_threshold_    = 0.0f;
    float mtp_evict_alpha_       = 0.0f;
    std::array<double, VERIFY_GRAPH_CACHE_MAX + 1> verify_cost_ema_ms_{};
    double draft_cost_ema_ms_    = 0.0;

    DiagnoseLevel  diagnose_level_ = DiagnoseLevel::OFF;
    DiagPhase      diag_phase_     = DiagPhase::PREFILL;
    DiagnoseReport diag_report_;
};

// Startup automated numerical verification (Blueprint Section 7.3 — intel/llvm#21741)
SelfTestReport run_startup_selftest(ExecContext& ctx);

} // namespace carbide
