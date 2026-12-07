#pragma once

#include "cuda_backend.h"
#include "gguf_loader.h"
#include "ple_cache.h"
#include "quant_avx512.h"
#include "tokenizer.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct EngineConfig {
    std::string model_path;
    int max_ctx = 4096;
    int n_threads = 8;
    int gpu_experts_per_layer = -1;
    int vram_reserve_mb = 1200;
    bool enable_mtp = true;
    int draft_k = 1;
    bool mtp_shortlist = true;
    bool adaptive_vram_cache = true;
    int mtp_pos_offset = 0;
    bool profile = false;
    bool pipeline = true;
    bool pretouch = false;
    bool bg_pretouch = true;
    std::string hot_profile_path;
};

struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 20;
    float top_p = 0.95f;
    float repeat_penalty = 1.0f;
    int max_tokens = 256;
    uint64_t seed = 42;
};

struct GenStats {
    double load_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int mtp_draft_total = 0;
    int mtp_draft_accepted = 0;
    int mtp_depth_total[8] = {};
    int mtp_depth_accepted[8] = {};
    uint64_t vram_expert_hits = 0;
    uint64_t total_expert_evals = 0;
    uint64_t ple_hits = 0;
    uint64_t ple_misses = 0;
    double prof_wait_gpu_ms = 0.0;
    double prof_cpu_moe_ms = 0.0;
    double prof_ple_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    double prof_mtp_draft_ms = 0.0;
    double prof_mtp_sync_ms = 0.0;
};

struct GpuTensor {
    CUdeviceptr ptr = 0;
    GgmlType type = GgmlType::F32;
    uint64_t nbytes = 0;
};

class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    bool init(const EngineConfig& cfg);
    void shutdown();
    void reset_state();

    std::string generate(const std::string& prompt,
                         const SamplingParams& sp,
                         bool use_chat_template,
                         bool enable_thinking,
                         const std::function<void(const std::string&)>& on_token,
                         GenStats& stats,
                         const std::string& system_prompt = "");

    std::string generate_messages(const std::vector<ChatMessage>& messages,
                                  const SamplingParams& sp,
                                  bool enable_thinking,
                                  const std::function<bool(const std::string&)>& on_token,
                                  GenStats& stats);

    std::string generate_formatted(const std::string& formatted,
                                   const SamplingParams& sp,
                                   const std::function<bool(const std::string&)>& on_token,
                                   GenStats& stats);

    void pretouch_cpu_experts();

    void rebalance_vram_experts(int max_swaps_per_layer = 8);
    void save_hot_profile(const std::string& path) const;
    bool verify_cpu_vs_gpu_moe();

    const Qwen4Tokenizer& tokenizer() const { return tok_; }
    const ModelHParams& hparams() const { return hp_; }
    const GenStats& load_stats() const { return load_stats_; }
    int max_ctx() const { return cfg_.max_ctx; }

private:
    static constexpr int MAX_STEP_BATCH = 8;

    struct LayerGpu {
        bool is_recr = false;
        bool is_ple = false;
        bool is_mtp = false;

        GpuTensor hc_attn_norm;
        GpuTensor hc_attn_down_inject;
        GpuTensor hc_attn_up;
        GpuTensor hc_ffn_norm;
        GpuTensor hc_ffn_down_inject;
        GpuTensor hc_ffn_up;

        GpuTensor attn_qkv_gate;
        GpuTensor ssm_beta_alpha;
        GpuTensor ssm_conv1d;
        GpuTensor ssm_a;
        GpuTensor ssm_dt;
        GpuTensor ssm_norm;
        GpuTensor ssm_out;

        GpuTensor attn_q;
        GpuTensor attn_k;
        GpuTensor attn_v;
        GpuTensor attn_output;
        GpuTensor attn_q_norm;
        GpuTensor attn_k_norm;
        GpuTensor idx_q_proj;
        GpuTensor idx_k_proj;
        GpuTensor idx_q_norm;
        GpuTensor idx_k_norm;

        GpuTensor ple_key;
        GpuTensor ple_value;
        GpuTensor ple_norm_key;
        GpuTensor ple_norm_query;
        GpuTensor ple_norm_conv;
        GpuTensor ple_conv1d;

        GpuTensor ffn_gate_inp;
        GpuTensor ffn_gate_inp_shexp;
        GpuTensor ffn_gate_shexp;
        GpuTensor ffn_up_shexp;
        GpuTensor ffn_down_shexp;

        GpuTensor nextn_eh_proj;
        GpuTensor nextn_enorm;
        GpuTensor nextn_hnorm;
        GpuTensor nextn_hc_head_norm;
        GpuTensor nextn_hc_head_down;
        GpuTensor nextn_hc_head_up;

        CUdeviceptr d_ssm_state = 0;
        CUdeviceptr d_ssm_state_snap = 0;
        CUdeviceptr d_conv_state = 0;
        CUdeviceptr d_conv_state_snap = 0;
        CUdeviceptr d_qkvz_snap = 0;
        CUdeviceptr d_replay_kv = 0;
        CUdeviceptr d_replay_gb = 0;

        CUdeviceptr d_k_cache = 0;
        CUdeviceptr d_v_cache = 0;
        CUdeviceptr d_idx_k_raw = 0;
        CUdeviceptr d_idx_k_pool = 0;

        CUdeviceptr d_ple_conv_state = 0;
        CUdeviceptr d_ple_conv_snap = 0;

        int n_gpu_experts = 0;
        GgmlType down_exp_type = GgmlType::Q4_K;
        CUdeviceptr d_exp_gate_pool = 0;
        CUdeviceptr d_exp_up_pool = 0;
        CUdeviceptr d_exp_down_pool = 0;
        CUdeviceptr d_gpu_slot_map = 0;
        int32_t host_slot_map[256];
        std::vector<int32_t> slot_to_expert;
        uint64_t expert_hits[256] = {};

        CpuLayerMoeWeights cpu_moe;
    };

    EngineConfig cfg_;
    GgufModel model_;
    ModelHParams hp_;
    Qwen4Tokenizer tok_;
    PleCache ple_cache_;
    CudaBackend cuda_;
    CpuMoeExecutor cpu_moe_;
    GenStats load_stats_;

    const uint8_t* tok_embd_base_ = nullptr;
    uint64_t tok_embd_row_bytes_ = 0;

    GpuTensor output_weight_;
    GpuTensor output_hc_norm_;
    GpuTensor output_hc_down_;
    GpuTensor output_hc_up_;
    std::vector<LayerGpu> layers_;

    CUdeviceptr d_res_hc_ = 0;
    CUdeviceptr d_xn_ = 0;
    CUdeviceptr d_hc_lo_inj_ = 0;
    CUdeviceptr d_hc_gate_ = 0;
    CUdeviceptr d_cur_ = 0;
    CUdeviceptr d_block_out_ = 0;
    CUdeviceptr d_q8k_hc_ = 0;
    CUdeviceptr d_q8k_lo_ = 0;
    CUdeviceptr d_q8k_mid_ = 0;

    CUdeviceptr d_ple_emb_ = 0;
    CUdeviceptr d_ple_key_ = 0;
    CUdeviceptr d_ple_val_ = 0;
    CUdeviceptr d_ple_gated_ = 0;
    CUdeviceptr d_ple_normed_ = 0;

    CUdeviceptr d_qkvz_ = 0;
    CUdeviceptr d_ba_ = 0;
    CUdeviceptr d_qkv_conv_ = 0;
    CUdeviceptr d_ssm_mid_ = 0;

    CUdeviceptr d_q_full_ = 0;
    CUdeviceptr d_q_rot_ = 0;
    CUdeviceptr d_attn_gate_ = 0;
    CUdeviceptr d_k_cur_ = 0;
    CUdeviceptr d_v_cur_ = 0;
    CUdeviceptr d_attn_mid_ = 0;
    CUdeviceptr d_idx_k_raw_tmp_ = 0;
    CUdeviceptr d_idx_q_raw_tmp_ = 0;
    CUdeviceptr d_pool_scores_ = 0;
    CUdeviceptr d_pool_mask_ = 0;

    CUdeviceptr d_router_logits_ = 0;
    CUdeviceptr d_topk_ids_ = 0;
    CUdeviceptr d_topk_w_ = 0;
    CUdeviceptr d_shexp_gate_ = 0;
    CUdeviceptr d_moe_inter_ = 0;
    CUdeviceptr d_moe_inter_q8_ = 0;
    CUdeviceptr d_gpu_ffn_out_ = 0;
    CUdeviceptr d_cpu_moe_out_ = 0;

    CUdeviceptr d_h_trunk_ = 0;
    CUdeviceptr d_mtp_eh_ = 0;
    CUdeviceptr d_mtp_h_a_ = 0;
    CUdeviceptr d_mtp_h_b_ = 0;
    CUdeviceptr d_logits_ = 0;
    CUdeviceptr d_argmax_ids_ = 0;
    CUdeviceptr d_argmax_vals_ = 0;
    CUdeviceptr d_argmax_idxs_ = 0;
    CUdeviceptr d_mtp_vocab_ids_ = 0;
    std::vector<int32_t> mtp_vocab_ids_host_;
    std::vector<uint8_t> mtp_vocab_present_;
    int mtp_base_vocab_count_ = 0;
    int mtp_cur_vocab_count_ = 0;

    void* h_pinned_block_ = nullptr;
    CUdeviceptr d_pinned_block_ = 0;
    BlockQ8K* h_xq8_mailbox_ = nullptr;
    CUdeviceptr d_xq8_mailbox_ = 0;
    int32_t* h_ids_mailbox_ = nullptr;
    CUdeviceptr d_ids_mailbox_ = 0;
    float* h_w_mailbox_ = nullptr;
    CUdeviceptr d_w_mailbox_ = 0;
    float* h_cpu_moe_out_ = nullptr;
    CUdeviceptr d_cpu_moe_out_mapped_ = 0;
    volatile int32_t* h_flag_ = nullptr;
    CUdeviceptr d_flag_ = 0;
    volatile int32_t* h_cpu_done_ = nullptr;
    CUdeviceptr d_cpu_done_ = 0;
    volatile int32_t* h_ple_ready_ = nullptr;
    CUdeviceptr d_ple_ready_ = 0;
    volatile int32_t* h_tok_done_ = nullptr;
    CUdeviceptr d_tok_done_ = 0;
    float* h_embd_stage_ = nullptr;
    float* h_ple_stage_ = nullptr;
    CUdeviceptr d_ple_stage_mapped_ = 0;
    int32_t* h_argmax_stage_ = nullptr;
    CUdeviceptr d_argmax_stage_mapped_ = 0;

    int32_t signal_seq_ = 0;
    int32_t ple_seq_ = 0;
    int32_t tok_seq_ = 0;
    size_t mb_xq8_stride_b_ = 0;
    size_t mb_x_stride_f_ = 0;
    size_t mb_id_stride_i_ = 0;
    int n_past_ = 0;
    int mtp_pos_ = 0;
    std::vector<int32_t> token_history_;
    std::vector<float> logits_host_;

    uint64_t stat_vram_hits_ = 0;
    uint64_t stat_exp_evals_ = 0;
    double prof_wait_gpu_ms_ = 0.0;
    double prof_cpu_moe_ms_ = 0.0;
    double prof_ple_ms_ = 0.0;
    double prof_lm_head_ms_ = 0.0;
    double prof_mtp_draft_ms_ = 0.0;
    double prof_mtp_sync_ms_ = 0.0;
    bool prof_active_ = false;
    bool gpu_prof_printed_ = false;

    CUfunction fn_gpu_wait_cpu_ = nullptr;
    CUfunction fn_quant_q8k_ = nullptr;
    CUfunction fn_mv_q4k_ = nullptr;
    CUfunction fn_mv_q4k_b1_ = nullptr;
    CUfunction fn_mv_q4k_b2_ = nullptr;
    CUfunction fn_mv_q4k_b2_k64_ = nullptr;
    CUfunction fn_mv_q6k_ = nullptr;
    CUfunction fn_mv_q6k_b1_ = nullptr;
    CUfunction fn_mv_q6k_b1_idx_ = nullptr;
    CUfunction fn_mv_q6k_b2_ = nullptr;
    CUfunction fn_mv_q6k_b2_k64_ = nullptr;
    CUfunction fn_mv_f16_ = nullptr;
    CUfunction fn_mv_bf16_ = nullptr;
    CUfunction fn_mv_f32_ = nullptr;
    CUfunction fn_hc_init_ = nullptr;
    CUfunction fn_hc_rmsnorm_ = nullptr;
    CUfunction fn_silu_quant_ = nullptr;
    CUfunction fn_hc_gate_mean_quant_ = nullptr;
    CUfunction fn_hc_combine_ = nullptr;
    CUfunction fn_hc_combine_rmsnorm_ = nullptr;
    CUfunction fn_hc_combine_rmsnorm_pcie_ = nullptr;
    CUfunction fn_hc_silu_up_gate_mean_ = nullptr;
    CUfunction fn_ple_gate_norm_ = nullptr;
    CUfunction fn_ple_conv_add_ = nullptr;
    CUfunction fn_ple_conv_rb_ = nullptr;
    CUfunction fn_gdn_conv_ = nullptr;
    CUfunction fn_gdn_conv_rb_ = nullptr;
    CUfunction fn_gdn_l2_ = nullptr;
    CUfunction fn_gdn_rec_ = nullptr;
    CUfunction fn_gdn_rb_ = nullptr;
    CUfunction fn_attn_q_ = nullptr;
    CUfunction fn_attn_kv_ = nullptr;
    CUfunction fn_qsa_pool_ = nullptr;
    CUfunction fn_qsa_score_ = nullptr;
    CUfunction fn_qsa_topk_ = nullptr;
    CUfunction fn_gqa_attn_ = nullptr;
    CUfunction fn_router_sig_ = nullptr;
    CUfunction fn_sig_only_ = nullptr;
    CUfunction fn_gpu_moe_gu_b2_ = nullptr;
    CUfunction fn_gpu_moe_dn_b2_q4k_ = nullptr;
    CUfunction fn_gpu_moe_dn_b2_q6k_ = nullptr;
    CUfunction fn_gpu_moe_gu_ = nullptr;
    CUfunction fn_gpu_moe_quant_ = nullptr;
    CUfunction fn_gpu_moe_dn_ = nullptr;
    CUfunction fn_mtp_eh_ = nullptr;
    CUfunction fn_argmax_p1_ = nullptr;
    CUfunction fn_argmax_p2_ = nullptr;
    CUfunction fn_argmax_ = nullptr;

    std::string resolved_hot_profile_path_;
    bool cold_start_ = false;
    std::thread bg_pretouch_thread_;
    std::atomic<bool> bg_pretouch_stop_{false};
    std::atomic<bool> bg_pretouch_pause_{false};
    std::atomic<bool> bg_pretouch_done_{false};

    GpuTensor upload_tensor(const std::string& name);
    GpuTensor upload_tensor_as_f16(const std::string& name);
    void launch_quant_q8k(CUdeviceptr x, CUdeviceptr out, int K, int x_stride, int B, int use_cv = 0);
    void launch_matvec(const GpuTensor& w, CUdeviceptr x_q8, CUdeviceptr y, int N, int K, int B,
                       float scale_out = 1.0f, int y_stride = -1);
    void launch_argmax(CUdeviceptr d_logits, CUdeviceptr d_out_ids, CUdeviceptr d_done_flag,
                       int vocab, int n_out, int done_seq);
    void run_hc_mix(CUdeviceptr res_hc, const GpuTensor& w_norm, const GpuTensor& w_down_inj,
                    const GpuTensor& w_up, CUdeviceptr out_mixed, CUdeviceptr out_mixed_q8, int B,
                    bool has_inject, bool skip_rmsnorm = false);
    void run_qsa_attention(LayerGpu& L, int pos0, int B);
    void run_gdn_attention(LayerGpu& L, int B, bool save_snap);
    void run_layer_ffn(LayerGpu& L, int B, bool gpu_only);
    void enqueue_layer_ffn_pipelined(LayerGpu& L, int il, int B, int seq_id,
                                     CUdeviceptr next_attn_norm_ptr = 0, CUevent* ev_slots = nullptr);
    void forward_trunk_batch_pipelined(const int32_t* tokens, int B, int pos0,
                                       bool save_mtp_snap, bool all_logits, bool greedy_only,
                                       int32_t* out_argmax_ids);

    void forward_trunk_batch(const int32_t* tokens, int B, int pos0,
                             bool save_mtp_snap, bool all_logits, bool greedy_only,
                             int32_t* out_argmax_ids);
    void rollback_trunk_states(int n_accept);

    void run_mtp_step(const int32_t* tokens, CUdeviceptr d_h_in, int B, int pos0,
                      bool need_logits, bool greedy_only,
                      CUdeviceptr d_h_out, int32_t* out_argmax_ids);

    void start_bg_pretouch();
    void stop_bg_pretouch();
    void bg_pretouch_worker();

    void compute_top_probs(const float* logits, const SamplingParams& sp,
                           std::vector<std::pair<float, int32_t>>& probs_out);
    int32_t sample_residual_without(const std::vector<std::pair<float, int32_t>>& probs,
                                    int32_t exclude_id, uint64_t& rng_state);
    int32_t sample_logits(const float* logits, const SamplingParams& sp, uint64_t& rng_state);
};
