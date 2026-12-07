#include "engine.h"

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace {

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline float rand_uniform01(uint64_t& state) {
    return static_cast<float>((splitmix64(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

}

Qwen4Engine::~Qwen4Engine() {
    shutdown();
}

GpuTensor Qwen4Engine::upload_tensor(const std::string& name) {
    const TensorInfo& ti = model_.require_tensor(name);
    GpuTensor gt;
    gt.type = ti.type;
    gt.nbytes = ti.nbytes;
    gt.ptr = cuda_.upload(ti.data, static_cast<size_t>(ti.nbytes));
    return gt;
}

bool Qwen4Engine::init(const EngineConfig& cfg) {
    shutdown();
    auto t0 = std::chrono::steady_clock::now();
    cfg_ = cfg;

    std::string mpath = cfg_.model_path;
    if (mpath.empty()) {
        mpath = GgufModel::discover_ollama_qwen4();
        if (mpath.empty()) {
            std::fprintf(stderr, "Could not auto-discover Ollama qwen4:35b-a3b blob.\n");
            return false;
        }
    }

    if (!model_.open(mpath)) return false;
    hp_ = model_.hparams();
    if (!tok_.init(model_.tokenizer_data())) return false;
    if (!ple_cache_.init(model_, 19)) return false;
    if (!cuda_.init(".")) return false;

    fn_gpu_wait_cpu_ = cuda_.get_kernel("gpu_wait_cpu_kernel");
    fn_quant_q8k_    = cuda_.get_kernel("quantize_q8k_kernel");
    fn_mv_q4k_       = cuda_.get_kernel("matvec_q4k_q8k_kernel");
    fn_mv_q4k_b1_    = cuda_.get_kernel("matvec_q4k_b1_kernel");
    fn_mv_q4k_b2_    = cuda_.get_kernel("matvec_q4k_b2_kernel");
    fn_mv_q6k_       = cuda_.get_kernel("matvec_q6k_q8k_kernel");
    fn_mv_q6k_b1_    = cuda_.get_kernel("matvec_q6k_b1_kernel");
    fn_mv_q6k_b2_    = cuda_.get_kernel("matvec_q6k_b2_kernel");
    fn_mv_bf16_      = cuda_.get_kernel("matvec_bf16_f32_kernel");
    fn_mv_f32_       = cuda_.get_kernel("matvec_f32_f32_kernel");
    fn_hc_init_      = cuda_.get_kernel("hc_init_repeat_kernel");
    fn_hc_rmsnorm_   = cuda_.get_kernel("hc_grouped_rmsnorm_kernel");
    fn_silu_quant_   = cuda_.get_kernel("silu_prefix_quant_kernel");
    fn_hc_gate_mean_quant_ = cuda_.get_kernel("hc_gate_mean_quant_kernel");
    fn_hc_combine_   = cuda_.get_kernel("hc_combine_kernel");
    fn_ple_gate_norm_= cuda_.get_kernel("ple_gate_norm_kernel");
    fn_ple_conv_add_ = cuda_.get_kernel("ple_dilated_conv_add_kernel");
    fn_ple_conv_rb_  = cuda_.get_kernel("ple_conv_rollback_kernel");
    fn_gdn_conv_     = cuda_.get_kernel("gdn_conv_silu_kernel");
    fn_gdn_conv_rb_  = cuda_.get_kernel("gdn_conv_rollback_kernel");
    fn_gdn_l2_       = cuda_.get_kernel("gdn_l2_norm_qk_kernel");
    fn_gdn_rec_      = cuda_.get_kernel("gdn_delta_recurrence_kernel");
    fn_gdn_rb_       = cuda_.get_kernel("gdn_rollback_replay_kernel");
    fn_attn_q_       = cuda_.get_kernel("attn_q_norm_rope_split_kernel");
    fn_attn_kv_      = cuda_.get_kernel("attn_k_norm_rope_store_kv_kernel");
    fn_qsa_pool_     = cuda_.get_kernel("qsa_store_idx_k_and_pool_kernel");
    fn_qsa_score_    = cuda_.get_kernel("qsa_score_pools_kernel");
    fn_qsa_topk_     = cuda_.get_kernel("qsa_select_topk_pools_kernel");
    fn_gqa_attn_     = cuda_.get_kernel("gqa_attn_gated_kernel");
    fn_router_sig_   = cuda_.get_kernel("moe_router_topk_signal_kernel");
    fn_sig_only_     = cuda_.get_kernel("moe_router_signal_only_kernel");
    fn_gpu_moe_gu_   = cuda_.get_kernel("gpu_moe_shexp_gate_up_silu_kernel");
    fn_gpu_moe_quant_= cuda_.get_kernel("gpu_moe_quant_active_kernel");
    fn_gpu_moe_dn_   = cuda_.get_kernel("gpu_moe_shexp_down_kernel");
    fn_mtp_eh_       = cuda_.get_kernel("mtp_fuse_eh_kernel");
    fn_argmax_       = cuda_.get_kernel("argmax_f32_kernel");

    const TensorInfo& te = model_.require_tensor("token_embd.weight");
    tok_embd_base_ = static_cast<const uint8_t*>(te.data);
    tok_embd_row_bytes_ = ggml_type_nbytes(te.type, hp_.n_embd);

    output_weight_  = upload_tensor("output.weight");
    output_hc_norm_ = upload_tensor("output_hc_norm.weight");
    output_hc_down_ = upload_tensor("output_hc_down.weight");
    output_hc_up_   = upload_tensor("output_hc_up.weight");
    model_.release_head_view();

    const int n_all = static_cast<int>(hp_.n_layer_all);
    const int n_main = static_cast<int>(hp_.n_layer);
    const int hc = static_cast<int>(hp_.hc_count);
    const int hc_dim = hc * static_cast<int>(hp_.n_embd);
    const int conv_ch = static_cast<int>(hp_.ssm_state_size * hp_.ssm_group_count * 2 + hp_.ssm_inner_size);
    const int max_pools = (cfg_.max_ctx + static_cast<int>(hp_.indexer_kpool) - 1) / static_cast<int>(hp_.indexer_kpool) + 1;

    layers_.resize(n_all);
    for (int il = 0; il < n_all; ++il) {
        if (il >= n_main && !cfg_.enable_mtp) continue;
        LayerGpu& L = layers_[il];
        L.is_mtp = (il >= n_main);
        L.is_recr = (!L.is_mtp) && (il < static_cast<int>(hp_.is_recurrent.size()) ? hp_.is_recurrent[il] : false);
        L.is_ple = (!L.is_mtp) && (static_cast<uint32_t>(il) == hp_.ple_layer);
        std::fill(std::begin(L.host_slot_map), std::end(L.host_slot_map), -1);

        auto tname = [il](const char* s) {
            return "blk." + std::to_string(il) + "." + s;
        };

        L.hc_attn_norm        = upload_tensor(tname("hc_attn_norm.weight"));
        L.hc_attn_down_inject = upload_tensor(tname("hc_attn_down_inject.weight"));
        L.hc_attn_up          = upload_tensor(tname("hc_attn_up.weight"));
        L.hc_ffn_norm         = upload_tensor(tname("hc_ffn_norm.weight"));
        L.hc_ffn_down_inject  = upload_tensor(tname("hc_ffn_down_inject.weight"));
        L.hc_ffn_up           = upload_tensor(tname("hc_ffn_up.weight"));

        if (L.is_recr) {
            L.attn_qkv_gate  = upload_tensor(tname("attn_qkv_gate.weight"));
            L.ssm_beta_alpha = upload_tensor(tname("ssm_beta_alpha.weight"));
            L.ssm_conv1d     = upload_tensor(tname("ssm_conv1d.weight"));
            L.ssm_a          = upload_tensor(tname("ssm_a"));
            L.ssm_dt         = upload_tensor(tname("ssm_dt.bias"));
            L.ssm_norm       = upload_tensor(tname("ssm_norm.weight"));
            L.ssm_out        = upload_tensor(tname("ssm_out.weight"));

            size_t state_bytes = static_cast<size_t>(hp_.ssm_time_step_rank) * hp_.ssm_state_size * hp_.ssm_state_size * sizeof(float);
            size_t conv_bytes = static_cast<size_t>(conv_ch) * (hp_.ssm_conv_kernel - 1) * sizeof(float);
            L.d_ssm_state = cuda_.alloc(state_bytes);
            L.d_conv_state = cuda_.alloc(conv_bytes);
            if (cfg_.enable_mtp) {
                L.d_ssm_state_snap = cuda_.alloc(state_bytes);
                L.d_conv_state_snap = cuda_.alloc(conv_bytes);
                L.d_qkvz_snap = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * conv_ch * sizeof(float));
                L.d_replay_kv = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.ssm_time_step_rank * 2 * hp_.ssm_state_size * sizeof(float));
                L.d_replay_gb = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.ssm_time_step_rank * 2 * sizeof(float));
            }
        } else {
            L.attn_q      = upload_tensor(tname("attn_q.weight"));
            L.attn_k      = upload_tensor(tname("attn_k.weight"));
            L.attn_v      = upload_tensor(tname("attn_v.weight"));
            L.attn_output = upload_tensor(tname("attn_output.weight"));
            L.attn_q_norm = upload_tensor(tname("attn_q_norm.weight"));
            L.attn_k_norm = upload_tensor(tname("attn_k_norm.weight"));
            L.idx_q_proj  = upload_tensor(tname("indexer.q_proj.weight"));
            L.idx_k_proj  = upload_tensor(tname("indexer.k_proj.weight"));
            L.idx_q_norm  = upload_tensor(tname("indexer.q_norm.weight"));
            L.idx_k_norm  = upload_tensor(tname("indexer.k_norm.weight"));

            size_t kv_bytes = static_cast<size_t>(cfg_.max_ctx) * hp_.n_head_kv * hp_.head_dim * sizeof(uint16_t);
            L.d_k_cache = cuda_.alloc(kv_bytes);
            L.d_v_cache = cuda_.alloc(kv_bytes);
            L.d_idx_k_raw = cuda_.alloc(static_cast<size_t>(cfg_.max_ctx) * hp_.indexer_head_size * sizeof(uint16_t));
            L.d_idx_k_pool = cuda_.alloc(static_cast<size_t>(max_pools) * hp_.indexer_head_size * sizeof(uint16_t));
        }

        if (L.is_ple) {
            L.ple_key        = upload_tensor(tname("ple_key.weight"));
            L.ple_value      = upload_tensor(tname("ple_value.weight"));
            L.ple_norm_key   = upload_tensor(tname("ple_norm_key.weight"));
            L.ple_norm_query = upload_tensor(tname("ple_norm_query.weight"));
            L.ple_norm_conv  = upload_tensor(tname("ple_norm_conv.weight"));
            L.ple_conv1d     = upload_tensor(tname("ple_conv1d.weight"));

            size_t ple_hist = static_cast<size_t>(hp_.ple_conv_kernel - 1) * hp_.ple_ngram_size;
            L.d_ple_conv_state = cuda_.alloc(static_cast<size_t>(hc_dim) * ple_hist * sizeof(float));
            if (cfg_.enable_mtp) {
                L.d_ple_conv_snap = cuda_.alloc(static_cast<size_t>(hc_dim) * ple_hist * sizeof(float));
            }
        }

        L.ffn_gate_inp       = upload_tensor(tname("ffn_gate_inp.weight"));
        L.ffn_gate_inp_shexp = upload_tensor(tname("ffn_gate_inp_shexp.weight"));
        L.ffn_gate_shexp     = upload_tensor(tname("ffn_gate_shexp.weight"));
        L.ffn_up_shexp       = upload_tensor(tname("ffn_up_shexp.weight"));
        L.ffn_down_shexp     = upload_tensor(tname("ffn_down_shexp.weight"));

        const TensorInfo& g_exps = model_.require_tensor(tname("ffn_gate_exps.weight"));
        const TensorInfo& u_exps = model_.require_tensor(tname("ffn_up_exps.weight"));
        const TensorInfo& d_exps = model_.require_tensor(tname("ffn_down_exps.weight"));

        L.down_exp_type = d_exps.type;
        L.cpu_moe.gate_base = static_cast<const uint8_t*>(g_exps.data);
        L.cpu_moe.up_base   = static_cast<const uint8_t*>(u_exps.data);
        L.cpu_moe.down_base = static_cast<const uint8_t*>(d_exps.data);
        L.cpu_moe.down_type = d_exps.type;
        L.cpu_moe.gate_row_bytes = ggml_type_nbytes(g_exps.type, hp_.n_embd);
        L.cpu_moe.up_row_bytes   = ggml_type_nbytes(u_exps.type, hp_.n_embd);
        L.cpu_moe.down_row_bytes = ggml_type_nbytes(d_exps.type, hp_.n_ff_exp);
        L.cpu_moe.gate_exp_stride = L.cpu_moe.gate_row_bytes * hp_.n_ff_exp;
        L.cpu_moe.up_exp_stride   = L.cpu_moe.up_row_bytes * hp_.n_ff_exp;
        L.cpu_moe.down_exp_stride = L.cpu_moe.down_row_bytes * hp_.n_embd;
        std::memset(L.cpu_moe.gpu_mask, 0, sizeof(L.cpu_moe.gpu_mask));

        if (L.is_mtp) {
            L.nextn_eh_proj      = upload_tensor(tname("nextn.eh_proj.weight"));
            L.nextn_enorm        = upload_tensor(tname("nextn.enorm.weight"));
            L.nextn_hnorm        = upload_tensor(tname("nextn.hnorm.weight"));
            L.nextn_hc_head_norm = upload_tensor(tname("nextn.hc_head_norm.weight"));
            L.nextn_hc_head_down = upload_tensor(tname("nextn.hc_head_down.weight"));
            L.nextn_hc_head_up   = upload_tensor(tname("nextn.hc_head_up.weight"));
        }
    }

    d_res_hc_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_xn_           = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_hc_lo_inj_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (hp_.hc_low_rank + hc) * sizeof(float));
    d_hc_gate_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_cur_          = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));
    d_block_out_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));
    d_q8k_hc_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (hc_dim / 256) * sizeof(GpuQ8K));
    d_q8k_lo_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (hp_.hc_low_rank / 256) * sizeof(GpuQ8K));
    d_q8k_mid_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * 4 * (4096 / 256) * sizeof(GpuQ8K));

    d_ple_emb_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));
    d_ple_key_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_ple_val_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));
    d_ple_gated_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_ple_normed_   = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));

    d_qkvz_         = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (conv_ch + hp_.ssm_inner_size) * sizeof(float));
    d_ba_           = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (2 * hp_.ssm_time_step_rank) * sizeof(float));
    d_qkv_conv_     = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * conv_ch * sizeof(float));
    d_ssm_mid_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.ssm_inner_size * sizeof(float));

    d_q_full_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head * hp_.head_dim * 2 * sizeof(float));
    d_q_rot_        = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head * hp_.head_dim * sizeof(float));
    d_attn_gate_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head * hp_.head_dim * sizeof(float));
    d_k_cur_        = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head_kv * hp_.head_dim * sizeof(float));
    d_v_cur_        = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head_kv * hp_.head_dim * sizeof(float));
    d_attn_mid_     = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_head * hp_.head_dim * sizeof(float));
    d_idx_k_raw_tmp_= cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.indexer_head_size * sizeof(float));
    d_idx_q_raw_tmp_= cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.indexer_n_head * hp_.indexer_head_size * sizeof(float));
    d_pool_scores_  = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * max_pools * sizeof(float));
    d_pool_mask_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * max_pools);

    d_router_logits_= cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_expert * sizeof(float));
    d_topk_ids_     = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_expert_used * sizeof(int32_t));
    d_topk_w_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_expert_used * sizeof(float));
    d_shexp_gate_   = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * sizeof(float));
    d_moe_inter_    = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (hp_.n_expert_used + 1) * hp_.n_ff_exp * sizeof(float));
    d_moe_inter_q8_ = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * (hp_.n_expert_used + 1) * (hp_.n_ff_exp / 256) * sizeof(GpuQ8K));
    d_gpu_ffn_out_  = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));
    d_cpu_moe_out_  = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float));

    d_h_trunk_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_mtp_eh_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc * (2 * hp_.n_embd) * sizeof(float));
    d_mtp_h_a_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_mtp_h_b_      = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hc_dim * sizeof(float));
    d_logits_       = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_vocab * sizeof(float));
    d_argmax_ids_   = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * sizeof(int32_t));

    mb_x_stride_f_ = static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd;
    mb_id_stride_i_ = static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_expert_used;
    size_t x_mb_sz   = static_cast<size_t>(n_main) * mb_x_stride_f_ * sizeof(float);
    size_t ids_mb_sz = static_cast<size_t>(n_main) * mb_id_stride_i_ * sizeof(int32_t);
    size_t w_mb_sz   = static_cast<size_t>(n_main) * mb_id_stride_i_ * sizeof(float);
    size_t out_mb_sz = static_cast<size_t>(n_main) * mb_x_stride_f_ * sizeof(float);
    size_t stg_sz    = static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd * sizeof(float);
    size_t total_pin = x_mb_sz + ids_mb_sz + w_mb_sz + out_mb_sz + 512 + stg_sz * 2 + 256;
    if (!cuda_.alloc_pinned_mapped(&h_pinned_block_, &d_pinned_block_, total_pin)) {
        std::fprintf(stderr, "Failed to allocate pinned mapped mailbox\n");
        return false;
    }
    std::memset(h_pinned_block_, 0, total_pin);
    uint8_t* hp_p = static_cast<uint8_t*>(h_pinned_block_);
    CUdeviceptr dp_p = d_pinned_block_;
    auto carve = [&](size_t sz, void** h_out, CUdeviceptr* d_out) {
        size_t aligned = (sz + 63) & ~size_t(63);
        *h_out = hp_p;
        if (d_out) *d_out = dp_p;
        hp_p += aligned;
        dp_p += aligned;
    };
    carve(x_mb_sz, reinterpret_cast<void**>(&h_x_mailbox_), &d_x_mailbox_);
    carve(ids_mb_sz, reinterpret_cast<void**>(&h_ids_mailbox_), &d_ids_mailbox_);
    carve(w_mb_sz, reinterpret_cast<void**>(&h_w_mailbox_), &d_w_mailbox_);
    carve(out_mb_sz, reinterpret_cast<void**>(&h_cpu_moe_out_), &d_cpu_moe_out_mapped_);
    carve(64, reinterpret_cast<void**>(const_cast<int32_t**>(&h_flag_)), &d_flag_);
    carve(64, reinterpret_cast<void**>(const_cast<int32_t**>(&h_cpu_done_)), &d_cpu_done_);
    carve(64, reinterpret_cast<void**>(const_cast<int32_t**>(&h_ple_ready_)), &d_ple_ready_);
    carve(64, reinterpret_cast<void**>(const_cast<int32_t**>(&h_tok_done_)), &d_tok_done_);
    carve(stg_sz, reinterpret_cast<void**>(&h_embd_stage_), nullptr);
    carve(stg_sz, reinterpret_cast<void**>(&h_ple_stage_), &d_ple_stage_mapped_);
    carve(64, reinterpret_cast<void**>(&h_argmax_stage_), &d_argmax_stage_mapped_);

    if (cfg_.enable_mtp && n_all > n_main) {
        LayerGpu& M = layers_[n_main];
        M.n_gpu_experts = static_cast<int>(hp_.n_expert);
        M.d_exp_gate_pool = cuda_.upload(M.cpu_moe.gate_base, static_cast<size_t>(M.n_gpu_experts) * M.cpu_moe.gate_exp_stride);
        M.d_exp_up_pool   = cuda_.upload(M.cpu_moe.up_base,   static_cast<size_t>(M.n_gpu_experts) * M.cpu_moe.up_exp_stride);
        M.d_exp_down_pool = cuda_.upload(M.cpu_moe.down_base, static_cast<size_t>(M.n_gpu_experts) * M.cpu_moe.down_exp_stride);
        M.slot_to_expert.resize(M.n_gpu_experts);
        for (int e = 0; e < M.n_gpu_experts; ++e) {
            M.host_slot_map[e] = e;
            M.slot_to_expert[e] = e;
            M.cpu_moe.gpu_mask[e] = 1;
        }
        M.d_gpu_slot_map = cuda_.upload(M.host_slot_map, sizeof(M.host_slot_map));
    }

    size_t free_vram = 0, total_vram = 0;
    cuda_.query_mem_info(free_vram, total_vram);
    size_t reserve_bytes = static_cast<size_t>(cfg_.vram_reserve_mb) * 1024ULL * 1024ULL;
    size_t avail_for_exps = (free_vram > reserve_bytes) ? (free_vram - reserve_bytes) : 0;

    uint64_t total_per_slot_all_layers = 0;
    for (int il = 0; il < n_main; ++il) {
        total_per_slot_all_layers += layers_[il].cpu_moe.gate_exp_stride +
                                     layers_[il].cpu_moe.up_exp_stride +
                                     layers_[il].cpu_moe.down_exp_stride;
    }

    std::vector<uint64_t> prior_hits(static_cast<size_t>(n_main) * hp_.n_expert, 0);
    bool has_prior = false;
    if (!cfg_.hot_profile_path.empty()) {
        std::ifstream pf(cfg_.hot_profile_path, std::ios::binary);
        if (pf) {
            pf.read(reinterpret_cast<char*>(prior_hits.data()),
                    static_cast<std::streamsize>(prior_hits.size() * sizeof(uint64_t)));
            if (pf.gcount() == static_cast<std::streamsize>(prior_hits.size() * sizeof(uint64_t))) {
                has_prior = true;
            }
        }
    }

    std::vector<std::vector<int>> chosen_per_layer(n_main);
    int total_gpu_exps = 0;

    if (has_prior && cfg_.gpu_experts_per_layer < 0) {
        struct Cand {
            int layer;
            int exp;
            uint64_t bytes;
            double score;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(n_main) * hp_.n_expert);
        for (int il = 0; il < n_main; ++il) {
            uint64_t eb = layers_[il].cpu_moe.gate_exp_stride +
                          layers_[il].cpu_moe.up_exp_stride +
                          layers_[il].cpu_moe.down_exp_stride;
            for (int e = 0; e < static_cast<int>(hp_.n_expert); ++e) {
                uint64_t h = prior_hits[static_cast<size_t>(il) * hp_.n_expert + e];
                layers_[il].expert_hits[e] = h;
                cands.push_back({il, e, eb, static_cast<double>(h) / static_cast<double>(eb)});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.score > b.score;
        });
        size_t used = 0;
        for (const auto& c : cands) {
            if (used + c.bytes > avail_for_exps) continue;
            used += c.bytes;
            chosen_per_layer[c.layer].push_back(c.exp);
            ++total_gpu_exps;
        }
    } else {
        int gpu_per_layer = cfg_.gpu_experts_per_layer;
        if (gpu_per_layer < 0) {
            gpu_per_layer = static_cast<int>(avail_for_exps / total_per_slot_all_layers);
        }
        gpu_per_layer = std::max(0, std::min(gpu_per_layer, static_cast<int>(hp_.n_expert)));
        for (int il = 0; il < n_main; ++il) {
            chosen_per_layer[il].resize(gpu_per_layer);
            for (int s = 0; s < gpu_per_layer; ++s) chosen_per_layer[il][s] = s;
            total_gpu_exps += gpu_per_layer;
        }
    }

    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];
        int cnt = static_cast<int>(chosen_per_layer[il].size());
        L.n_gpu_experts = cnt;
        if (cnt > 0) {
            L.d_exp_gate_pool = cuda_.alloc(static_cast<size_t>(cnt) * L.cpu_moe.gate_exp_stride);
            L.d_exp_up_pool   = cuda_.alloc(static_cast<size_t>(cnt) * L.cpu_moe.up_exp_stride);
            L.d_exp_down_pool = cuda_.alloc(static_cast<size_t>(cnt) * L.cpu_moe.down_exp_stride);
            L.slot_to_expert.resize(cnt);
            for (int s = 0; s < cnt; ++s) {
                int e = chosen_per_layer[il][s];
                L.host_slot_map[e] = s;
                L.slot_to_expert[s] = e;
                L.cpu_moe.gpu_mask[e] = 1;
                cuda_.memcpy_htod_async(L.d_exp_gate_pool + static_cast<size_t>(s) * L.cpu_moe.gate_exp_stride,
                                        L.cpu_moe.gate_base + static_cast<size_t>(e) * L.cpu_moe.gate_exp_stride,
                                        static_cast<size_t>(L.cpu_moe.gate_exp_stride));
                cuda_.memcpy_htod_async(L.d_exp_up_pool + static_cast<size_t>(s) * L.cpu_moe.up_exp_stride,
                                        L.cpu_moe.up_base + static_cast<size_t>(e) * L.cpu_moe.up_exp_stride,
                                        static_cast<size_t>(L.cpu_moe.up_exp_stride));
                cuda_.memcpy_htod_async(L.d_exp_down_pool + static_cast<size_t>(s) * L.cpu_moe.down_exp_stride,
                                        L.cpu_moe.down_base + static_cast<size_t>(e) * L.cpu_moe.down_exp_stride,
                                        static_cast<size_t>(L.cpu_moe.down_exp_stride));
            }
        }
        L.d_gpu_slot_map = cuda_.upload(L.host_slot_map, sizeof(L.host_slot_map));
    }
    cuda_.sync_stream();

    cpu_moe_.init(cfg_.n_threads, static_cast<int>(hp_.n_embd), static_cast<int>(hp_.n_ff_exp),
                  static_cast<int>(hp_.n_expert_used), MAX_STEP_BATCH);
    logits_host_.resize(static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_vocab);
    reset_state();

    if (cfg_.pretouch) {
        pretouch_cpu_experts();
    }

    cuda_.query_mem_info(free_vram, total_vram);
    load_stats_.load_ms = ms_since(t0);
    std::fprintf(stderr,
                 "[qwen4_engine] Loaded on %s (sm_%d%d) in %.1f ms | VRAM used=%.2f/%.2f GB | GPU experts=%d/%d (%s) | MTP=%s | CPU threads=%d (AVX2+FMA)\n",
                 cuda_.device_name().c_str(), cuda_.sm_major(), cuda_.sm_minor(),
                 load_stats_.load_ms,
                 (total_vram - free_vram) / 1e9, total_vram / 1e9,
                 total_gpu_exps, n_main * static_cast<int>(hp_.n_expert),
                 has_prior ? "knapsack" : "uniform",
                 cfg_.enable_mtp ? "ON" : "OFF", cpu_moe_.num_threads());
    return true;
}

void Qwen4Engine::shutdown() {
    cpu_moe_.shutdown();
    for (auto& L : layers_) {
        cuda_.free(L.hc_attn_norm.ptr);
        cuda_.free(L.hc_attn_down_inject.ptr);
        cuda_.free(L.hc_attn_up.ptr);
        cuda_.free(L.hc_ffn_norm.ptr);
        cuda_.free(L.hc_ffn_down_inject.ptr);
        cuda_.free(L.hc_ffn_up.ptr);
        cuda_.free(L.attn_qkv_gate.ptr);
        cuda_.free(L.ssm_beta_alpha.ptr);
        cuda_.free(L.ssm_conv1d.ptr);
        cuda_.free(L.ssm_a.ptr);
        cuda_.free(L.ssm_dt.ptr);
        cuda_.free(L.ssm_norm.ptr);
        cuda_.free(L.ssm_out.ptr);
        cuda_.free(L.attn_q.ptr);
        cuda_.free(L.attn_k.ptr);
        cuda_.free(L.attn_v.ptr);
        cuda_.free(L.attn_output.ptr);
        cuda_.free(L.attn_q_norm.ptr);
        cuda_.free(L.attn_k_norm.ptr);
        cuda_.free(L.idx_q_proj.ptr);
        cuda_.free(L.idx_k_proj.ptr);
        cuda_.free(L.idx_q_norm.ptr);
        cuda_.free(L.idx_k_norm.ptr);
        cuda_.free(L.ple_key.ptr);
        cuda_.free(L.ple_value.ptr);
        cuda_.free(L.ple_norm_key.ptr);
        cuda_.free(L.ple_norm_query.ptr);
        cuda_.free(L.ple_norm_conv.ptr);
        cuda_.free(L.ple_conv1d.ptr);
        cuda_.free(L.ffn_gate_inp.ptr);
        cuda_.free(L.ffn_gate_inp_shexp.ptr);
        cuda_.free(L.ffn_gate_shexp.ptr);
        cuda_.free(L.ffn_up_shexp.ptr);
        cuda_.free(L.ffn_down_shexp.ptr);
        cuda_.free(L.nextn_eh_proj.ptr);
        cuda_.free(L.nextn_enorm.ptr);
        cuda_.free(L.nextn_hnorm.ptr);
        cuda_.free(L.nextn_hc_head_norm.ptr);
        cuda_.free(L.nextn_hc_head_down.ptr);
        cuda_.free(L.nextn_hc_head_up.ptr);
        cuda_.free(L.d_ssm_state);
        cuda_.free(L.d_ssm_state_snap);
        cuda_.free(L.d_conv_state);
        cuda_.free(L.d_conv_state_snap);
        cuda_.free(L.d_qkvz_snap);
        cuda_.free(L.d_replay_kv);
        cuda_.free(L.d_replay_gb);
        cuda_.free(L.d_k_cache);
        cuda_.free(L.d_v_cache);
        cuda_.free(L.d_idx_k_raw);
        cuda_.free(L.d_idx_k_pool);
        cuda_.free(L.d_ple_conv_state);
        cuda_.free(L.d_ple_conv_snap);
        cuda_.free(L.d_exp_gate_pool);
        cuda_.free(L.d_exp_up_pool);
        cuda_.free(L.d_exp_down_pool);
        cuda_.free(L.d_gpu_slot_map);
    }
    layers_.clear();
    cuda_.free(output_weight_.ptr); output_weight_.ptr = 0;
    cuda_.free(output_hc_norm_.ptr); output_hc_norm_.ptr = 0;
    cuda_.free(output_hc_down_.ptr); output_hc_down_.ptr = 0;
    cuda_.free(output_hc_up_.ptr); output_hc_up_.ptr = 0;
    cuda_.free(d_res_hc_); d_res_hc_ = 0;
    cuda_.free(d_xn_); d_xn_ = 0;
    cuda_.free(d_hc_lo_inj_); d_hc_lo_inj_ = 0;
    cuda_.free(d_hc_gate_); d_hc_gate_ = 0;
    cuda_.free(d_cur_); d_cur_ = 0;
    cuda_.free(d_block_out_); d_block_out_ = 0;
    cuda_.free(d_q8k_hc_); d_q8k_hc_ = 0;
    cuda_.free(d_q8k_lo_); d_q8k_lo_ = 0;
    cuda_.free(d_q8k_mid_); d_q8k_mid_ = 0;
    cuda_.free(d_ple_emb_); d_ple_emb_ = 0;
    cuda_.free(d_ple_key_); d_ple_key_ = 0;
    cuda_.free(d_ple_val_); d_ple_val_ = 0;
    cuda_.free(d_ple_gated_); d_ple_gated_ = 0;
    cuda_.free(d_ple_normed_); d_ple_normed_ = 0;
    cuda_.free(d_qkvz_); d_qkvz_ = 0;
    cuda_.free(d_ba_); d_ba_ = 0;
    cuda_.free(d_qkv_conv_); d_qkv_conv_ = 0;
    cuda_.free(d_ssm_mid_); d_ssm_mid_ = 0;
    cuda_.free(d_q_full_); d_q_full_ = 0;
    cuda_.free(d_q_rot_); d_q_rot_ = 0;
    cuda_.free(d_attn_gate_); d_attn_gate_ = 0;
    cuda_.free(d_k_cur_); d_k_cur_ = 0;
    cuda_.free(d_v_cur_); d_v_cur_ = 0;
    cuda_.free(d_attn_mid_); d_attn_mid_ = 0;
    cuda_.free(d_idx_k_raw_tmp_); d_idx_k_raw_tmp_ = 0;
    cuda_.free(d_idx_q_raw_tmp_); d_idx_q_raw_tmp_ = 0;
    cuda_.free(d_pool_scores_); d_pool_scores_ = 0;
    cuda_.free(d_pool_mask_); d_pool_mask_ = 0;
    cuda_.free(d_router_logits_); d_router_logits_ = 0;
    cuda_.free(d_topk_ids_); d_topk_ids_ = 0;
    cuda_.free(d_topk_w_); d_topk_w_ = 0;
    cuda_.free(d_shexp_gate_); d_shexp_gate_ = 0;
    cuda_.free(d_moe_inter_); d_moe_inter_ = 0;
    cuda_.free(d_moe_inter_q8_); d_moe_inter_q8_ = 0;
    cuda_.free(d_gpu_ffn_out_); d_gpu_ffn_out_ = 0;
    cuda_.free(d_cpu_moe_out_); d_cpu_moe_out_ = 0;
    cuda_.free(d_h_trunk_); d_h_trunk_ = 0;
    cuda_.free(d_mtp_eh_); d_mtp_eh_ = 0;
    cuda_.free(d_mtp_h_a_); d_mtp_h_a_ = 0;
    cuda_.free(d_mtp_h_b_); d_mtp_h_b_ = 0;
    cuda_.free(d_logits_); d_logits_ = 0;
    cuda_.free(d_argmax_ids_); d_argmax_ids_ = 0;
    if (h_pinned_block_) {
        cuda_.free_pinned(h_pinned_block_);
        h_pinned_block_ = nullptr;
    }
    ple_cache_.close();
    cuda_.shutdown();
    model_.close();
}

void Qwen4Engine::reset_state() {
    n_past_ = 0;
    mtp_pos_ = 0;
    token_history_.clear();
    const int hc_dim = static_cast<int>(hp_.hc_count * hp_.n_embd);
    const int conv_ch = static_cast<int>(hp_.ssm_state_size * hp_.ssm_group_count * 2 + hp_.ssm_inner_size);
    size_t state_bytes = static_cast<size_t>(hp_.ssm_time_step_rank) * hp_.ssm_state_size * hp_.ssm_state_size * sizeof(float);
    size_t conv_bytes = static_cast<size_t>(conv_ch) * (hp_.ssm_conv_kernel - 1) * sizeof(float);
    size_t ple_bytes = static_cast<size_t>(hc_dim) * (hp_.ple_conv_kernel - 1) * hp_.ple_ngram_size * sizeof(float);

    for (auto& L : layers_) {
        if (L.d_ssm_state) cuda_.memset_zero(L.d_ssm_state, state_bytes);
        if (L.d_conv_state) cuda_.memset_zero(L.d_conv_state, conv_bytes);
        if (L.d_ple_conv_state) cuda_.memset_zero(L.d_ple_conv_state, ple_bytes);
    }
    cuda_.sync_stream();
}

void Qwen4Engine::launch_quant_q8k(CUdeviceptr x, CUdeviceptr out, int K, int x_stride, int B, int use_cv) {
    void* args[] = {&x, &out, &K, &x_stride, &B, &use_cv};
    cuda_.launch(fn_quant_q8k_, static_cast<uint32_t>(K / 256), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, args);
}

void Qwen4Engine::launch_matvec(const GpuTensor& w, CUdeviceptr x_q8, CUdeviceptr y,
                                int N, int K, int B, float scale_out, int y_stride) {
    if (y_stride < 0) y_stride = N;
    CUdeviceptr wp = w.ptr;
    void* args[] = {&wp, &x_q8, &y, &N, &K, &B, &scale_out, &y_stride};
    CUfunction fn = nullptr;
    if (w.type == GgmlType::Q6_K) {
        fn = (B == 1) ? fn_mv_q6k_b1_ : ((B == 2) ? fn_mv_q6k_b2_ : fn_mv_q6k_);
    } else {
        fn = (B == 1) ? fn_mv_q4k_b1_ : ((B == 2) ? fn_mv_q4k_b2_ : fn_mv_q4k_);
    }
    cuda_.launch(fn, static_cast<uint32_t>((N + 15) / 16), 1, 1, 256, 1, 1, 0, nullptr, args);
}

void Qwen4Engine::run_hc_mix(CUdeviceptr res_hc, const GpuTensor& w_norm, const GpuTensor& w_down_inj,
                             const GpuTensor& w_up, CUdeviceptr out_mixed, CUdeviceptr out_mixed_q8, int B, bool has_inject) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int hc = static_cast<int>(hp_.hc_count);
    int hc_dim = n_embd * hc;
    int hc_lr = static_cast<int>(hp_.hc_low_rank);
    int down_n = has_inject ? (hc_lr + hc) : hc_lr;
    float eps = hp_.rms_eps;

    CUdeviceptr wn = w_norm.ptr;
    void* a1[] = {&res_hc, &wn, &d_xn_, &d_q8k_hc_, &n_embd, &hc, &B, &eps};
    cuda_.launch(fn_hc_rmsnorm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, a1);

    launch_matvec(w_down_inj, d_q8k_hc_, d_hc_lo_inj_, down_n, hc_dim, B, 1.0f / static_cast<float>(hc), down_n);

    void* a2[] = {&d_hc_lo_inj_, &d_q8k_lo_, &hc_lr, &down_n, &B};
    cuda_.launch(fn_silu_quant_, static_cast<uint32_t>(hc_lr / 256), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, a2);

    launch_matvec(w_up, d_q8k_lo_, d_hc_gate_, hc_dim, hc_lr, B, 1.0f, hc_dim);

    void* a3[] = {&d_xn_, &d_hc_gate_, &out_mixed, &out_mixed_q8, &n_embd, &hc, &B};
    cuda_.launch(fn_hc_gate_mean_quant_, static_cast<uint32_t>(n_embd / 256), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, a3);
}

void Qwen4Engine::run_gdn_attention(LayerGpu& L, int B, bool save_snap) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int S = static_cast<int>(hp_.ssm_state_size);
    int n_k = static_cast<int>(hp_.ssm_group_count);
    int n_v = static_cast<int>(hp_.ssm_time_step_rank);
    int d_inner = static_cast<int>(hp_.ssm_inner_size);
    int conv_ch = S * n_k * 2 + d_inner;
    int qkvz_n = conv_ch + d_inner;
    int ba_n = 2 * n_v;
    int kern = static_cast<int>(hp_.ssm_conv_kernel);
    int n_qk_heads = 2 * n_k;
    float eps = hp_.rms_eps;
    int snap_i = save_snap ? 1 : 0;

    launch_matvec(L.attn_qkv_gate, d_q8k_mid_, d_qkvz_, qkvz_n, n_embd, B);
    launch_matvec(L.ssm_beta_alpha, d_q8k_mid_, d_ba_, ba_n, n_embd, B);

    CUdeviceptr cw = L.ssm_conv1d.ptr;
    void* ac[] = {&d_qkvz_, &cw, &L.d_conv_state, &L.d_conv_state_snap, &L.d_qkvz_snap, &d_qkv_conv_,
                  &qkvz_n, &conv_ch, &kern, &B, &snap_i};
    cuda_.launch(fn_gdn_conv_, static_cast<uint32_t>((conv_ch + 255) / 256), 1, 1, 256, 1, 1, 0, nullptr, ac);

    void* al2[] = {&d_qkv_conv_, &conv_ch, &S, &n_qk_heads, &B, &eps};
    cuda_.launch(fn_gdn_l2_, static_cast<uint32_t>(n_qk_heads), static_cast<uint32_t>(B), 1,
                 static_cast<uint32_t>(S), 1, 1, 0, nullptr, al2);

    CUdeviceptr sa = L.ssm_a.ptr, sdt = L.ssm_dt.ptr, sn = L.ssm_norm.ptr;
    void* ar[] = {&d_qkv_conv_, &d_qkvz_, &d_ba_, &sa, &sdt, &sn,
                  &L.d_ssm_state, &L.d_ssm_state_snap, &L.d_replay_kv, &L.d_replay_gb, &d_ssm_mid_,
                  &conv_ch, &qkvz_n, &n_k, &n_v, &S, &B, &eps, &snap_i};
    cuda_.launch(fn_gdn_rec_, static_cast<uint32_t>(n_v), 1, 1, 512, 1, 1, 0, nullptr, ar);

    launch_quant_q8k(d_ssm_mid_, d_q8k_mid_, d_inner, d_inner, B);
    launch_matvec(L.ssm_out, d_q8k_mid_, d_block_out_, n_embd, d_inner, B);
}

void Qwen4Engine::run_qsa_attention(LayerGpu& L, int pos0, int B) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int n_head = static_cast<int>(hp_.n_head);
    int n_head_kv = static_cast<int>(hp_.n_head_kv);
    int head_dim = static_cast<int>(hp_.head_dim);
    int rope_dim = static_cast<int>(hp_.rope_dim);
    float freq_base = hp_.rope_freq_base;
    float eps = hp_.rms_eps;
    int idx_dim = static_cast<int>(hp_.indexer_head_size);
    int idx_heads = static_cast<int>(hp_.indexer_n_head);
    int kpool = static_cast<int>(hp_.indexer_kpool);
    int max_ctx = cfg_.max_ctx;
    int max_pools = (max_ctx + kpool - 1) / kpool + 1;

    CUdeviceptr ikp = L.idx_k_proj.ptr;
    void* aik[] = {&ikp, &d_cur_, &d_idx_k_raw_tmp_, &idx_dim, &n_embd, &B};
    cuda_.launch(fn_mv_bf16_, static_cast<uint32_t>((idx_dim + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, aik);

    CUdeviceptr ikn = L.idx_k_norm.ptr;
    void* aip[] = {&d_idx_k_raw_tmp_, &ikn, &L.d_idx_k_raw, &L.d_idx_k_pool,
                   &idx_dim, &rope_dim, &freq_base, &eps, &pos0, &kpool, &B};
    cuda_.launch(fn_qsa_pool_, static_cast<uint32_t>(B), 1, 1, static_cast<uint32_t>(idx_dim), 1, 1, 0, nullptr, aip);

    int use_qsa_mask = ((pos0 + B) > static_cast<int>(hp_.indexer_top_k)) ? 1 : 0;
    if (use_qsa_mask) {
        int q_idx_n = idx_heads * idx_dim;
        CUdeviceptr iqp = L.idx_q_proj.ptr;
        void* aiq[] = {&iqp, &d_cur_, &d_idx_q_raw_tmp_, &q_idx_n, &n_embd, &B};
        cuda_.launch(fn_mv_bf16_, static_cast<uint32_t>((q_idx_n + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, aiq);

        int n_pools_cur = (pos0 + B) / kpool + 1;
        CUdeviceptr iqn = L.idx_q_norm.ptr;
        void* asc[] = {&d_idx_q_raw_tmp_, &iqn, &L.d_idx_k_pool, &d_pool_scores_,
                       &idx_heads, &idx_dim, &rope_dim, &freq_base, &eps, &pos0, &kpool, &max_pools, &B};
        cuda_.launch(fn_qsa_score_, static_cast<uint32_t>((n_pools_cur + 3) / 4), static_cast<uint32_t>(B), 1,
                     32, 4, 1, 0, nullptr, asc);

        int top_pools = static_cast<int>(hp_.indexer_top_k) / kpool;
        void* atk[] = {&d_pool_scores_, &d_pool_mask_, &max_pools, &top_pools, &pos0, &kpool, &B};
        cuda_.launch(fn_qsa_topk_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, atk);
    }

    launch_matvec(L.attn_q, d_q8k_mid_, d_q_full_, n_head * head_dim * 2, n_embd, B);
    launch_matvec(L.attn_k, d_q8k_mid_, d_k_cur_, n_head_kv * head_dim, n_embd, B);
    launch_matvec(L.attn_v, d_q8k_mid_, d_v_cur_, n_head_kv * head_dim, n_embd, B);

    CUdeviceptr qnw = L.attn_q_norm.ptr;
    void* aq[] = {&d_q_full_, &qnw, &d_q_rot_, &d_attn_gate_,
                  &n_head, &head_dim, &rope_dim, &freq_base, &eps, &pos0, &B};
    cuda_.launch(fn_attn_q_, static_cast<uint32_t>(n_head), static_cast<uint32_t>(B), 1,
                 static_cast<uint32_t>(head_dim), 1, 1, 0, nullptr, aq);

    CUdeviceptr knw = L.attn_k_norm.ptr;
    void* akv[] = {&d_k_cur_, &d_v_cur_, &knw, &L.d_k_cache, &L.d_v_cache,
                   &n_head_kv, &head_dim, &rope_dim, &freq_base, &eps, &pos0, &max_ctx, &B};
    cuda_.launch(fn_attn_kv_, static_cast<uint32_t>(n_head_kv), static_cast<uint32_t>(B), 1,
                 static_cast<uint32_t>(head_dim), 1, 1, 0, nullptr, akv);

    void* agqa[] = {&d_q_rot_, &d_attn_gate_, &L.d_k_cache, &L.d_v_cache, &d_pool_mask_, &d_attn_mid_,
                    &n_head, &n_head_kv, &head_dim, &pos0, &kpool, &max_pools, &use_qsa_mask, &B};
    cuda_.launch(fn_gqa_attn_, static_cast<uint32_t>(n_head), static_cast<uint32_t>(B), 1,
                 128, 1, 1, 0, nullptr, agqa);

    int attn_dim = n_head * head_dim;
    launch_quant_q8k(d_attn_mid_, d_q8k_mid_, attn_dim, attn_dim, B);
    launch_matvec(L.attn_output, d_q8k_mid_, d_block_out_, n_embd, attn_dim, B);
}

void Qwen4Engine::run_layer_ffn(LayerGpu& L, int B, bool gpu_only) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int n_exp = static_cast<int>(hp_.n_expert);
    int n_used = static_cast<int>(hp_.n_expert_used);
    int n_ff = static_cast<int>(hp_.n_ff_exp);
    int is_q6 = (L.down_exp_type == GgmlType::Q6_K) ? 1 : 0;

    CUdeviceptr rtw = L.ffn_gate_inp.ptr;
    void* art[] = {&rtw, &d_cur_, &d_router_logits_, &n_exp, &n_embd, &B};
    cuda_.launch(fn_mv_f32_, static_cast<uint32_t>((n_exp + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, art);

    int sig_mode = gpu_only ? 0 : ((B == 1) ? 1 : 2);
    int seq = gpu_only ? 0 : (++signal_seq_);
    CUdeviceptr sgw = L.ffn_gate_inp_shexp.ptr;
    void* ars[] = {&d_router_logits_, &d_cur_, &sgw,
                   &d_topk_ids_, &d_topk_w_, &d_shexp_gate_,
                   &d_x_mailbox_, &d_ids_mailbox_, &d_w_mailbox_, &d_flag_,
                   &n_exp, &n_used, &n_embd, &B, &seq, &sig_mode};
    cuda_.launch(fn_router_sig_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, ars);

    if (!gpu_only && B > 1) {
        void* aso[] = {&d_flag_, &seq};
        cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
    }

    CUdeviceptr shg = L.ffn_gate_shexp.ptr, shu = L.ffn_up_shexp.ptr, shd = L.ffn_down_shexp.ptr;
    void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                   &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                   &n_embd, &n_ff, &n_used, &B};
    cuda_.launch(fn_gpu_moe_gu_, static_cast<uint32_t>((n_ff + 7) / 8),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 128, 1, 1, 0, nullptr, agu);

    void* aqa[] = {&d_moe_inter_, &d_moe_inter_q8_, &L.d_gpu_slot_map, &d_topk_ids_, &n_ff, &n_used};
    cuda_.launch(fn_gpu_moe_quant_, static_cast<uint32_t>(n_ff / 256),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 256, 1, 1, 0, nullptr, aqa);

    void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                   &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                   &n_embd, &n_ff, &n_used, &is_q6, &B};
    uint32_t dn_gy = (B == 2) ? 1u : static_cast<uint32_t>(B);
    cuda_.launch(fn_gpu_moe_dn_, static_cast<uint32_t>((n_embd + 7) / 8), dn_gy, 1,
                 128, 1, 1, 0, nullptr, adn);

    int has_cpu = 0;
    if (!gpu_only) {
        auto tw0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        cuda_.flush_stream();
        while (*h_flag_ != seq) {
            _mm_pause();
        }
        if (prof_active_) prof_wait_gpu_ms_ += ms_since(tw0);

        bool any_cpu = false;
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < n_used; ++k) {
                int e = h_ids_mailbox_[b * n_used + k];
                if (e >= 0 && e < 256) {
                    ++L.expert_hits[e];
                    ++stat_exp_evals_;
                    if (L.cpu_moe.gpu_mask[e]) ++stat_vram_hits_;
                    else any_cpu = true;
                }
            }
        }
        if (any_cpu) {
            auto tc0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cpu_moe_.compute_moe(L.cpu_moe, h_x_mailbox_, h_ids_mailbox_, h_w_mailbox_, B, h_cpu_moe_out_);
            if (prof_active_) prof_cpu_moe_ms_ += ms_since(tc0);
            cuda_.memcpy_htod_async(d_cpu_moe_out_, h_cpu_moe_out_, static_cast<size_t>(B) * n_embd * sizeof(float));
            has_cpu = 1;
        }
    }

    int hc = static_cast<int>(hp_.hc_count);
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);
    void* acb[] = {&d_res_hc_, &d_gpu_ffn_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                   &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
    cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, acb);
}

void Qwen4Engine::enqueue_layer_ffn_pipelined(LayerGpu& L, int il, int B, int seq_id) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int n_exp = static_cast<int>(hp_.n_expert);
    int n_used = static_cast<int>(hp_.n_expert_used);
    int n_ff = static_cast<int>(hp_.n_ff_exp);
    int is_q6 = (L.down_exp_type == GgmlType::Q6_K) ? 1 : 0;

    CUdeviceptr rtw = L.ffn_gate_inp.ptr;
    void* art[] = {&rtw, &d_cur_, &d_router_logits_, &n_exp, &n_embd, &B};
    cuda_.launch(fn_mv_f32_, static_cast<uint32_t>((n_exp + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, art);

    CUdeviceptr d_x_slot   = d_x_mailbox_ + static_cast<size_t>(il) * mb_x_stride_f_ * sizeof(float);
    CUdeviceptr d_id_slot  = d_ids_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_ * sizeof(int32_t);
    CUdeviceptr d_w_slot   = d_w_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_ * sizeof(float);
    CUdeviceptr d_out_slot = d_cpu_moe_out_mapped_ + static_cast<size_t>(il) * mb_x_stride_f_ * sizeof(float);

    int sig_mode = (B == 1) ? 1 : 2;
    CUdeviceptr sgw = L.ffn_gate_inp_shexp.ptr;
    void* ars[] = {&d_router_logits_, &d_cur_, &sgw,
                   &d_topk_ids_, &d_topk_w_, &d_shexp_gate_,
                   &d_x_slot, &d_id_slot, &d_w_slot, &d_flag_,
                   &n_exp, &n_used, &n_embd, &B, &seq_id, &sig_mode};
    cuda_.launch(fn_router_sig_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, ars);

    if (B > 1) {
        void* aso[] = {&d_flag_, &seq_id};
        cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
    }

    CUdeviceptr shg = L.ffn_gate_shexp.ptr, shu = L.ffn_up_shexp.ptr, shd = L.ffn_down_shexp.ptr;
    void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                   &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                   &n_embd, &n_ff, &n_used, &B};
    cuda_.launch(fn_gpu_moe_gu_, static_cast<uint32_t>((n_ff + 7) / 8),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 128, 1, 1, 0, nullptr, agu);

    void* aqa[] = {&d_moe_inter_, &d_moe_inter_q8_, &L.d_gpu_slot_map, &d_topk_ids_, &n_ff, &n_used};
    cuda_.launch(fn_gpu_moe_quant_, static_cast<uint32_t>(n_ff / 256),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 256, 1, 1, 0, nullptr, aqa);

    void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                   &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                   &n_embd, &n_ff, &n_used, &is_q6, &B};
    uint32_t dn_gy = (B == 2) ? 1u : static_cast<uint32_t>(B);
    cuda_.launch(fn_gpu_moe_dn_, static_cast<uint32_t>((n_embd + 7) / 8), dn_gy, 1,
                 128, 1, 1, 0, nullptr, adn);

    void* awc[] = {&d_cpu_done_, &seq_id};
    cuda_.launch(fn_gpu_wait_cpu_, 1, 1, 1, 1, 1, 1, 0, nullptr, awc);

    int hc = static_cast<int>(hp_.hc_count);
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);
    int has_cpu = 2;
    void* acb[] = {&d_res_hc_, &d_gpu_ffn_out_, &d_out_slot, &d_hc_lo_inj_,
                   &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
    cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                 256, 1, 1, 0, nullptr, acb);
}

void Qwen4Engine::forward_trunk_batch_pipelined(const int32_t* tokens, int B, int pos0,
                                                bool save_mtp_snap, bool all_logits, bool greedy_only,
                                                int32_t* out_argmax_ids) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int hc = static_cast<int>(hp_.hc_count);
    int hc_dim = n_embd * hc;
    int n_main = static_cast<int>(hp_.n_layer);
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);
    int n_used = static_cast<int>(hp_.n_expert_used);

    ple_cache_.prefetch_async(tokens, B, token_history_.data(), pos0);

    for (int b = 0; b < B; ++b) {
        int32_t tid = tokens[b];
        if (tid < 0 || tid >= static_cast<int32_t>(hp_.n_vocab)) tid = 0;
        const BlockQ4K* row = reinterpret_cast<const BlockQ4K*>(tok_embd_base_ + static_cast<uint64_t>(tid) * tok_embd_row_bytes_);
        dequantize_row_q4_K(row, h_embd_stage_ + static_cast<size_t>(b) * n_embd, n_embd);
    }
    cuda_.memcpy_htod_async(d_cur_, h_embd_stage_, static_cast<size_t>(B) * n_embd * sizeof(float));
    {
        void* ai[] = {&d_cur_, &d_res_hc_, &n_embd, &hc, &B};
        cuda_.launch(fn_hc_init_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, ai);
    }

    int base_seq = signal_seq_;
    signal_seq_ += n_main;
    int cur_ple_seq = ++ple_seq_;
    int cur_tok_seq = ++tok_seq_;

    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];

        if (L.is_ple) {
            void* awp[] = {&d_ple_ready_, &cur_ple_seq};
            cuda_.launch(fn_gpu_wait_cpu_, 1, 1, 1, 1, 1, 1, 0, nullptr, awp);
            launch_quant_q8k(d_ple_stage_mapped_, d_q8k_mid_, n_embd, n_embd, B, 1);
            launch_matvec(L.ple_key, d_q8k_mid_, d_ple_key_, hc_dim, n_embd, B);
            launch_matvec(L.ple_value, d_q8k_mid_, d_ple_val_, n_embd, n_embd, B);

            CUdeviceptr nk = L.ple_norm_key.ptr, nq = L.ple_norm_query.ptr, nc = L.ple_norm_conv.ptr;
            float eps = hp_.rms_eps;
            void* ap1[] = {&d_ple_key_, &d_ple_val_, &d_res_hc_, &nk, &nq, &nc,
                           &d_ple_gated_, &d_ple_normed_, &n_embd, &hc, &B, &eps};
            cuda_.launch(fn_ple_gate_norm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, ap1);

            CUdeviceptr cw = L.ple_conv1d.ptr;
            int kern = static_cast<int>(hp_.ple_conv_kernel);
            int dil = static_cast<int>(hp_.ple_ngram_size);
            int snap_i = save_mtp_snap ? 1 : 0;
            void* ap2[] = {&d_res_hc_, &d_ple_gated_, &d_ple_normed_, &cw,
                           &L.d_ple_conv_state, &L.d_ple_conv_snap,
                           &hc_dim, &kern, &dil, &B, &snap_i};
            cuda_.launch(fn_ple_conv_add_, static_cast<uint32_t>((hc_dim + 255) / 256), 1, 1,
                         256, 1, 1, 0, nullptr, ap2);
        }

        run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur_, d_q8k_mid_, B, true);

        if (L.is_recr) run_gdn_attention(L, B, save_mtp_snap);
        else           run_qsa_attention(L, pos0, B);

        {
            int has_cpu = 0;
            void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                           &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
            cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, acb);
        }

        run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur_, d_q8k_mid_, B, true);
        enqueue_layer_ffn_pipelined(L, il, B, base_seq + il + 1);
    }

    cuda_.memcpy_dtod_async(d_h_trunk_, d_res_hc_, static_cast<size_t>(B) * hc_dim * sizeof(float));

    int n_out = all_logits ? B : 1;
    CUdeviceptr head_in = all_logits ? d_res_hc_ : (d_res_hc_ + static_cast<size_t>(B - 1) * hc_dim * sizeof(float));
    run_hc_mix(head_in, output_hc_norm_, output_hc_down_, output_hc_up_, d_cur_, d_q8k_mid_, n_out, false);

    int vocab = static_cast<int>(hp_.n_vocab);
    launch_matvec(output_weight_, d_q8k_mid_, d_logits_, vocab, n_embd, n_out);

    if (greedy_only && out_argmax_ids) {
        CUdeviceptr df = (n_out == 1) ? d_tok_done_ : 0;
        void* aam[] = {&d_logits_, &d_argmax_stage_mapped_, &df, &vocab, &n_out, &cur_tok_seq};
        cuda_.launch(fn_argmax_, static_cast<uint32_t>(n_out), 1, 1, 256, 1, 1, 0, nullptr, aam);
        if (n_out > 1) {
            void* aso[] = {&d_tok_done_, &cur_tok_seq};
            cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
        }
    }

    cuda_.flush_stream();

    {
        auto tp0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ple_cache_.collect(h_ple_stage_);
        _mm_sfence();
        *h_ple_ready_ = cur_ple_seq;
        if (prof_active_) prof_ple_ms_ += ms_since(tp0);
    }

    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];
        int want = base_seq + il + 1;
        auto tw0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        while (*h_flag_ < want) {
            _mm_pause();
        }
        if (prof_active_) prof_wait_gpu_ms_ += ms_since(tw0);

        const float* x_slot   = h_x_mailbox_ + static_cast<size_t>(il) * mb_x_stride_f_;
        const int32_t* id_slot = h_ids_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_;
        const float* w_slot   = h_w_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_;
        float* out_slot       = h_cpu_moe_out_ + static_cast<size_t>(il) * mb_x_stride_f_;

        bool any_cpu = false;
        for (int b = 0; b < B; ++b) {
            for (int k = 0; k < n_used; ++k) {
                int e = id_slot[b * n_used + k];
                if (e >= 0 && e < 256) {
                    ++L.expert_hits[e];
                    ++stat_exp_evals_;
                    if (L.cpu_moe.gpu_mask[e]) ++stat_vram_hits_;
                    else any_cpu = true;
                }
            }
        }

        auto tc0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (any_cpu) {
            cpu_moe_.compute_moe(L.cpu_moe, x_slot, id_slot, w_slot, B, out_slot);
        } else {
            std::memset(out_slot, 0, static_cast<size_t>(B) * n_embd * sizeof(float));
        }
        if (prof_active_) prof_cpu_moe_ms_ += ms_since(tc0);

        _mm_sfence();
        *h_cpu_done_ = want;
    }

    auto tl0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (greedy_only && out_argmax_ids) {
        while (*h_tok_done_ < cur_tok_seq) {
            _mm_pause();
        }
        std::memcpy(out_argmax_ids, h_argmax_stage_, static_cast<size_t>(n_out) * sizeof(int32_t));
    } else {
        cuda_.memcpy_dtoh_async(logits_host_.data(), d_logits_, static_cast<size_t>(n_out) * vocab * sizeof(float));
        cuda_.sync_stream();
    }
    if (prof_active_) prof_lm_head_ms_ += ms_since(tl0);
}

void Qwen4Engine::forward_trunk_batch(const int32_t* tokens, int B, int pos0,
                                      bool save_mtp_snap, bool all_logits, bool greedy_only,
                                      int32_t* out_argmax_ids) {
    if (cfg_.pipeline) {
        forward_trunk_batch_pipelined(tokens, B, pos0, save_mtp_snap, all_logits, greedy_only, out_argmax_ids);
        return;
    }
    int n_embd = static_cast<int>(hp_.n_embd);
    int hc = static_cast<int>(hp_.hc_count);
    int hc_dim = n_embd * hc;
    int n_main = static_cast<int>(hp_.n_layer);
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);

    ple_cache_.prefetch_async(tokens, B, token_history_.data(), pos0);

    for (int b = 0; b < B; ++b) {
        int32_t tid = tokens[b];
        if (tid < 0 || tid >= static_cast<int32_t>(hp_.n_vocab)) tid = 0;
        const BlockQ4K* row = reinterpret_cast<const BlockQ4K*>(tok_embd_base_ + static_cast<uint64_t>(tid) * tok_embd_row_bytes_);
        dequantize_row_q4_K(row, h_embd_stage_ + static_cast<size_t>(b) * n_embd, n_embd);
    }
    cuda_.memcpy_htod_async(d_cur_, h_embd_stage_, static_cast<size_t>(B) * n_embd * sizeof(float));
    {
        void* ai[] = {&d_cur_, &d_res_hc_, &n_embd, &hc, &B};
        cuda_.launch(fn_hc_init_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, ai);
    }

    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];

        if (L.is_ple) {
            auto tp0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            ple_cache_.collect(h_ple_stage_);
            if (prof_active_) prof_ple_ms_ += ms_since(tp0);
            cuda_.memcpy_htod_async(d_ple_emb_, h_ple_stage_, static_cast<size_t>(B) * n_embd * sizeof(float));
            launch_quant_q8k(d_ple_emb_, d_q8k_mid_, n_embd, n_embd, B);
            launch_matvec(L.ple_key, d_q8k_mid_, d_ple_key_, hc_dim, n_embd, B);
            launch_matvec(L.ple_value, d_q8k_mid_, d_ple_val_, n_embd, n_embd, B);

            CUdeviceptr nk = L.ple_norm_key.ptr, nq = L.ple_norm_query.ptr, nc = L.ple_norm_conv.ptr;
            float eps = hp_.rms_eps;
            void* ap1[] = {&d_ple_key_, &d_ple_val_, &d_res_hc_, &nk, &nq, &nc,
                           &d_ple_gated_, &d_ple_normed_, &n_embd, &hc, &B, &eps};
            cuda_.launch(fn_ple_gate_norm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, ap1);

            CUdeviceptr cw = L.ple_conv1d.ptr;
            int kern = static_cast<int>(hp_.ple_conv_kernel);
            int dil = static_cast<int>(hp_.ple_ngram_size);
            int snap_i = save_mtp_snap ? 1 : 0;
            void* ap2[] = {&d_res_hc_, &d_ple_gated_, &d_ple_normed_, &cw,
                           &L.d_ple_conv_state, &L.d_ple_conv_snap,
                           &hc_dim, &kern, &dil, &B, &snap_i};
            cuda_.launch(fn_ple_conv_add_, static_cast<uint32_t>((hc_dim + 255) / 256), 1, 1,
                         256, 1, 1, 0, nullptr, ap2);
        }

        run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur_, d_q8k_mid_, B, true);

        if (L.is_recr) run_gdn_attention(L, B, save_mtp_snap);
        else           run_qsa_attention(L, pos0, B);

        {
            int has_cpu = 0;
            void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                           &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
            cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, acb);
        }

        run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur_, d_q8k_mid_, B, true);
        run_layer_ffn(L, B, false);
    }

    cuda_.memcpy_dtod_async(d_h_trunk_, d_res_hc_, static_cast<size_t>(B) * hc_dim * sizeof(float));

    auto tl0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int n_out = all_logits ? B : 1;
    CUdeviceptr head_in = all_logits ? d_res_hc_ : (d_res_hc_ + static_cast<size_t>(B - 1) * hc_dim * sizeof(float));
    run_hc_mix(head_in, output_hc_norm_, output_hc_down_, output_hc_up_, d_cur_, d_q8k_mid_, n_out, false);

    int vocab = static_cast<int>(hp_.n_vocab);
    launch_matvec(output_weight_, d_q8k_mid_, d_logits_, vocab, n_embd, n_out);

    if (greedy_only && out_argmax_ids) {
        CUdeviceptr null_f = 0;
        int zero_seq = 0;
        void* aam[] = {&d_logits_, &d_argmax_ids_, &null_f, &vocab, &n_out, &zero_seq};
        cuda_.launch(fn_argmax_, static_cast<uint32_t>(n_out), 1, 1, 256, 1, 1, 0, nullptr, aam);
        cuda_.memcpy_dtoh_async(h_argmax_stage_, d_argmax_ids_, static_cast<size_t>(n_out) * sizeof(int32_t));
        cuda_.sync_stream();
        std::memcpy(out_argmax_ids, h_argmax_stage_, static_cast<size_t>(n_out) * sizeof(int32_t));
    } else {
        cuda_.memcpy_dtoh_async(logits_host_.data(), d_logits_, static_cast<size_t>(n_out) * vocab * sizeof(float));
        cuda_.sync_stream();
    }
    if (prof_active_) prof_lm_head_ms_ += ms_since(tl0);
}

void Qwen4Engine::rollback_trunk_states(int n_accept) {
    int n_main = static_cast<int>(hp_.n_layer);
    int hc_dim = static_cast<int>(hp_.hc_count * hp_.n_embd);
    int S = static_cast<int>(hp_.ssm_state_size);
    int n_v = static_cast<int>(hp_.ssm_time_step_rank);
    int conv_ch = static_cast<int>(hp_.ssm_state_size * hp_.ssm_group_count * 2 + hp_.ssm_inner_size);
    int ple_hist = static_cast<int>((hp_.ple_conv_kernel - 1) * hp_.ple_ngram_size);

    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];
        if (L.is_ple) {
            void* ap[] = {&L.d_ple_conv_snap, &d_ple_normed_, &L.d_ple_conv_state, &hc_dim, &ple_hist, &n_accept};
            cuda_.launch(fn_ple_conv_rb_, static_cast<uint32_t>((hc_dim + 255) / 256), 1, 1,
                         256, 1, 1, 0, nullptr, ap);
        }
        if (L.is_recr) {
            void* ac[] = {&L.d_conv_state_snap, &L.d_qkvz_snap, &L.d_conv_state, &conv_ch, &n_accept};
            cuda_.launch(fn_gdn_conv_rb_, static_cast<uint32_t>((conv_ch + 255) / 256), 1, 1,
                         256, 1, 1, 0, nullptr, ac);
            void* ar[] = {&L.d_ssm_state_snap, &L.d_replay_kv, &L.d_replay_gb, &L.d_ssm_state, &n_v, &S, &n_accept};
            cuda_.launch(fn_gdn_rb_, static_cast<uint32_t>(n_v), 1, 1, 512, 1, 1, 0, nullptr, ar);
        }
    }
}

void Qwen4Engine::run_mtp_step(const int32_t* tokens, CUdeviceptr d_h_in, int B, int pos0,
                               bool need_logits, bool greedy_only,
                               CUdeviceptr d_h_out, int32_t* out_argmax_ids) {
    LayerGpu& M = layers_[hp_.n_layer];
    int n_embd = static_cast<int>(hp_.n_embd);
    int hc = static_cast<int>(hp_.hc_count);
    int hc_dim = n_embd * hc;
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);
    float eps = hp_.rms_eps;

    for (int b = 0; b < B; ++b) {
        int32_t tid = tokens[b];
        if (tid < 0 || tid >= static_cast<int32_t>(hp_.n_vocab)) tid = 0;
        const BlockQ4K* row = reinterpret_cast<const BlockQ4K*>(tok_embd_base_ + static_cast<uint64_t>(tid) * tok_embd_row_bytes_);
        dequantize_row_q4_K(row, h_embd_stage_ + static_cast<size_t>(b) * n_embd, n_embd);
    }
    cuda_.memcpy_htod_async(d_cur_, h_embd_stage_, static_cast<size_t>(B) * n_embd * sizeof(float));

    CUdeviceptr ew = M.nextn_enorm.ptr, hw = M.nextn_hnorm.ptr;
    void* aeh[] = {&d_cur_, &d_h_in, &ew, &hw, &d_mtp_eh_, &n_embd, &hc, &B, &eps};
    cuda_.launch(fn_mtp_eh_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, aeh);

    int eh_k = 2 * n_embd;
    int total_streams = B * hc;
    for (int off = 0; off < total_streams; off += MAX_STEP_BATCH) {
        int cnt = std::min(MAX_STEP_BATCH, total_streams - off);
        CUdeviceptr in_p = d_mtp_eh_ + static_cast<size_t>(off) * eh_k * sizeof(float);
        CUdeviceptr out_p = d_res_hc_ + static_cast<size_t>(off) * n_embd * sizeof(float);
        launch_quant_q8k(in_p, d_q8k_mid_, eh_k, eh_k, cnt);
        launch_matvec(M.nextn_eh_proj, d_q8k_mid_, out_p, n_embd, eh_k, cnt);
    }

    run_hc_mix(d_res_hc_, M.hc_attn_norm, M.hc_attn_down_inject, M.hc_attn_up, d_cur_, d_q8k_mid_, B, true);
    run_qsa_attention(M, pos0, B);
    {
        int has_cpu = 0;
        void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                       &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
        cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, acb);
    }

    run_hc_mix(d_res_hc_, M.hc_ffn_norm, M.hc_ffn_down_inject, M.hc_ffn_up, d_cur_, d_q8k_mid_, B, true);
    run_layer_ffn(M, B, true);

    if (d_h_out) {
        cuda_.memcpy_dtod_async(d_h_out, d_res_hc_, static_cast<size_t>(B) * hc_dim * sizeof(float));
    }

    if (need_logits) {
        CUdeviceptr head_in = d_res_hc_ + static_cast<size_t>(B - 1) * hc_dim * sizeof(float);
        run_hc_mix(head_in, M.nextn_hc_head_norm, M.nextn_hc_head_down, M.nextn_hc_head_up, d_cur_, d_q8k_mid_, 1, false);
        int vocab = static_cast<int>(hp_.n_vocab);
        launch_matvec(output_weight_, d_q8k_mid_, d_logits_, vocab, n_embd, 1);

        if (greedy_only && out_argmax_ids) {
            int one = 1;
            int cur_tok_seq = ++tok_seq_;
            void* aam[] = {&d_logits_, &d_argmax_stage_mapped_, &d_tok_done_, &vocab, &one, &cur_tok_seq};
            cuda_.launch(fn_argmax_, 1, 1, 1, 256, 1, 1, 0, nullptr, aam);
            cuda_.flush_stream();
            while (*h_tok_done_ < cur_tok_seq) {
                _mm_pause();
            }
            out_argmax_ids[0] = h_argmax_stage_[0];
        } else {
            cuda_.memcpy_dtoh_async(logits_host_.data(), d_logits_, static_cast<size_t>(vocab) * sizeof(float));
            cuda_.sync_stream();
        }
    }
}

void Qwen4Engine::pretouch_cpu_experts() {
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    auto fn = reinterpret_cast<PrefetchFn>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (!fn) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
    const int n_main = static_cast<int>(hp_.n_layer);
    const int n_exp = static_cast<int>(hp_.n_expert);
    ranges.reserve(static_cast<size_t>(n_main) * 64);
    auto add_tensor_cpu_ranges = [&](const uint8_t* base, uint64_t stride, const uint8_t* gpu_mask) {
        int e = 0;
        while (e < n_exp) {
            if (gpu_mask[e]) { ++e; continue; }
            int start = e;
            while (e < n_exp && !gpu_mask[e]) ++e;
            WIN32_MEMORY_RANGE_ENTRY ent;
            ent.VirtualAddress = const_cast<uint8_t*>(base + static_cast<uint64_t>(start) * stride);
            ent.NumberOfBytes = static_cast<SIZE_T>(static_cast<uint64_t>(e - start) * stride);
            ranges.push_back(ent);
        }
    };
    for (int il = 0; il < n_main; ++il) {
        const auto& cm = layers_[il].cpu_moe;
        add_tensor_cpu_ranges(cm.gate_base, cm.gate_exp_stride, cm.gpu_mask);
        add_tensor_cpu_ranges(cm.up_base, cm.up_exp_stride, cm.gpu_mask);
        add_tensor_cpu_ranges(cm.down_base, cm.down_exp_stride, cm.gpu_mask);
    }
    if (!ranges.empty()) {
        auto tp = std::chrono::steady_clock::now();
        fn(GetCurrentProcess(), ranges.size(), ranges.data(), 0);
        std::fprintf(stderr, "[qwen4_engine] Pretouched %zu CPU expert ranges into RAM in %.1f ms\n",
                     ranges.size(), ms_since(tp));
    }
}

void Qwen4Engine::rebalance_vram_experts(int max_swaps_per_layer) {
    const int n_main = static_cast<int>(hp_.n_layer);
    const int n_exp = static_cast<int>(hp_.n_expert);
    int total_swaps = 0;

    cuda_.sync_stream();
    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];
        if (L.n_gpu_experts <= 0 || L.n_gpu_experts >= n_exp) continue;

        std::vector<int> cpu_cands;
        cpu_cands.reserve(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            if (L.host_slot_map[e] < 0 && L.expert_hits[e] > 0) cpu_cands.push_back(e);
        }
        if (cpu_cands.empty()) continue;

        std::sort(cpu_cands.begin(), cpu_cands.end(),
                  [&](int a, int b) { return L.expert_hits[a] > L.expert_hits[b]; });

        std::vector<int> gpu_slots(L.n_gpu_experts);
        std::iota(gpu_slots.begin(), gpu_slots.end(), 0);
        std::sort(gpu_slots.begin(), gpu_slots.end(),
                  [&](int sa, int sb) { return L.expert_hits[L.slot_to_expert[sa]] < L.expert_hits[L.slot_to_expert[sb]]; });

        int swaps = 0;
        for (int i = 0; i < max_swaps_per_layer && i < static_cast<int>(cpu_cands.size()) && i < L.n_gpu_experts; ++i) {
            int hot_e = cpu_cands[i];
            int cold_slot = gpu_slots[i];
            int cold_e = L.slot_to_expert[cold_slot];
            if (L.expert_hits[hot_e] <= L.expert_hits[cold_e] + 1) break;

            L.host_slot_map[cold_e] = -1;
            L.cpu_moe.gpu_mask[cold_e] = 0;
            L.host_slot_map[hot_e] = cold_slot;
            L.cpu_moe.gpu_mask[hot_e] = 1;
            L.slot_to_expert[cold_slot] = hot_e;

            cuda_.memcpy_htod_async(L.d_exp_gate_pool + static_cast<size_t>(cold_slot) * L.cpu_moe.gate_exp_stride,
                                    L.cpu_moe.gate_base + static_cast<size_t>(hot_e) * L.cpu_moe.gate_exp_stride,
                                    static_cast<size_t>(L.cpu_moe.gate_exp_stride));
            cuda_.memcpy_htod_async(L.d_exp_up_pool + static_cast<size_t>(cold_slot) * L.cpu_moe.up_exp_stride,
                                    L.cpu_moe.up_base + static_cast<size_t>(hot_e) * L.cpu_moe.up_exp_stride,
                                    static_cast<size_t>(L.cpu_moe.up_exp_stride));
            cuda_.memcpy_htod_async(L.d_exp_down_pool + static_cast<size_t>(cold_slot) * L.cpu_moe.down_exp_stride,
                                    L.cpu_moe.down_base + static_cast<size_t>(hot_e) * L.cpu_moe.down_exp_stride,
                                    static_cast<size_t>(L.cpu_moe.down_exp_stride));
            ++swaps;
        }
        if (swaps > 0) {
            cuda_.memcpy_htod_async(L.d_gpu_slot_map, L.host_slot_map, sizeof(L.host_slot_map));
            total_swaps += swaps;
        }
    }
    if (total_swaps > 0) cuda_.sync_stream();
}

void Qwen4Engine::save_hot_profile(const std::string& path) const {
    if (path.empty()) return;
    const int n_main = static_cast<int>(hp_.n_layer);
    std::vector<uint64_t> buf(static_cast<size_t>(n_main) * hp_.n_expert, 0);
    for (int il = 0; il < n_main; ++il) {
        for (int e = 0; e < static_cast<int>(hp_.n_expert); ++e) {
            buf[static_cast<size_t>(il) * hp_.n_expert + e] = layers_[il].expert_hits[e];
        }
    }
    std::ofstream out(path, std::ios::binary);
    if (out) {
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(uint64_t)));
    }
}

bool Qwen4Engine::verify_cpu_vs_gpu_moe() {
    int n_embd = static_cast<int>(hp_.n_embd);
    int n_ff = static_cast<int>(hp_.n_ff_exp);
    int n_used = static_cast<int>(hp_.n_expert_used);
    std::vector<float> x(n_embd);
    for (int i = 0; i < n_embd; ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.5f;

    bool all_ok = true;
    int test_layers[2] = {0, 5};
    for (int il : test_layers) {
        LayerGpu& L = layers_[il];
        if (L.n_gpu_experts < n_used) continue;
        int32_t ids[8];
        float wts[8];
        for (int k = 0; k < n_used; ++k) {
            ids[k] = L.slot_to_expert[k];
            wts[k] = 1.0f / static_cast<float>(n_used);
        }

        CpuLayerMoeWeights cpu_all = L.cpu_moe;
        std::memset(cpu_all.gpu_mask, 0, sizeof(cpu_all.gpu_mask));
        std::vector<float> cpu_out(n_embd, 0.0f);
        cpu_moe_.compute_moe(cpu_all, x.data(), ids, wts, 1, cpu_out.data());

        float zero_gate = 0.0f;
        cuda_.memcpy_htod(d_cur_, x.data(), n_embd * sizeof(float));
        cuda_.memcpy_htod(d_topk_ids_, ids, n_used * sizeof(int32_t));
        cuda_.memcpy_htod(d_topk_w_, wts, n_used * sizeof(float));
        cuda_.memcpy_htod(d_shexp_gate_, &zero_gate, sizeof(float));

        int B = 1;
        int is_q6 = (L.down_exp_type == GgmlType::Q6_K) ? 1 : 0;
        launch_quant_q8k(d_cur_, d_q8k_mid_, n_embd, n_embd, 1, 0);
        CUdeviceptr shg = L.ffn_gate_shexp.ptr, shu = L.ffn_up_shexp.ptr, shd = L.ffn_down_shexp.ptr;
        void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                       &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                       &n_embd, &n_ff, &n_used, &B};
        cuda_.launch(fn_gpu_moe_gu_, static_cast<uint32_t>((n_ff + 7) / 8),
                     static_cast<uint32_t>(n_used + 1), 1, 128, 1, 1, 0, nullptr, agu);
        void* aqa[] = {&d_moe_inter_, &d_moe_inter_q8_, &L.d_gpu_slot_map, &d_topk_ids_, &n_ff, &n_used};
        cuda_.launch(fn_gpu_moe_quant_, static_cast<uint32_t>(n_ff / 256),
                     static_cast<uint32_t>(n_used + 1), 1, 256, 1, 1, 0, nullptr, aqa);
        void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                       &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                       &n_embd, &n_ff, &n_used, &is_q6, &B};
        cuda_.launch(fn_gpu_moe_dn_, static_cast<uint32_t>((n_embd + 7) / 8), 1, 1,
                     128, 1, 1, 0, nullptr, adn);
        std::vector<float> gpu_out(n_embd, 0.0f);
        cuda_.memcpy_dtoh(gpu_out.data(), d_gpu_ffn_out_, n_embd * sizeof(float));

        float max_diff = 0.0f, max_mag = 0.0f;
        for (int i = 0; i < n_embd; ++i) {
            max_diff = std::max(max_diff, std::fabs(cpu_out[i] - gpu_out[i]));
            max_mag = std::max(max_mag, std::fabs(cpu_out[i]));
        }
        std::fprintf(stderr, "[VERIFY_MOE] layer=%d (%s) max_abs_diff=%.6g max_mag=%.6g rel=%.6g\n",
                     il, is_q6 ? "Q6_K" : "Q4_K", max_diff, max_mag, max_diff / std::max(max_mag, 1e-6f));
        if (max_diff > 1e-2f * std::max(max_mag, 1.0f)) all_ok = false;
    }
    return all_ok;
}

int32_t Qwen4Engine::sample_logits(const float* logits, const SamplingParams& sp, uint64_t& rng_state) {
    const int V = static_cast<int>(hp_.n_vocab);
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    const int K = std::max(1, std::min(sp.top_k > 0 ? sp.top_k : 64, V));
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(K + 1);
    float inv_t = 1.0f / sp.temperature;

    for (int i = 0; i < V; ++i) {
        float v = logits[i] * inv_t;
        if (static_cast<int>(top.size()) < K) {
            top.emplace_back(v, i);
            if (static_cast<int>(top.size()) == K) {
                std::make_heap(top.begin(), top.end(), std::greater<std::pair<float, int32_t>>());
            }
        } else if (v > top.front().first) {
            std::pop_heap(top.begin(), top.end(), std::greater<std::pair<float, int32_t>>());
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), std::greater<std::pair<float, int32_t>>());
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float mx = top[0].first;
    float sum = 0.0f;
    for (auto& p : top) {
        p.first = std::exp(p.first - mx);
        sum += p.first;
    }
    float cum = 0.0f;
    int cut = static_cast<int>(top.size());
    for (int i = 0; i < static_cast<int>(top.size()); ++i) {
        top[i].first /= sum;
        cum += top[i].first;
        if (cum >= sp.top_p) {
            cut = i + 1;
            break;
        }
    }
    float r = rand_uniform01(rng_state) * cum;
    float acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += top[i].first;
        if (r <= acc) return top[i].second;
    }
    return top[cut - 1].second;
}

std::string Qwen4Engine::generate(const std::string& prompt,
                                  const SamplingParams& sp,
                                  bool use_chat_template,
                                  bool enable_thinking,
                                  const std::function<void(const std::string&)>& on_token,
                                  GenStats& stats,
                                  const std::string& system_prompt) {
    stats = GenStats{};
    stats.load_ms = load_stats_.load_ms;
    stat_vram_hits_ = 0;
    stat_exp_evals_ = 0;
    uint64_t ple_h0 = ple_cache_.hits();
    uint64_t ple_m0 = ple_cache_.misses();
    uint64_t rng_state = sp.seed;

    std::string formatted = use_chat_template ? tok_.format_chat(prompt, system_prompt, enable_thinking) : prompt;
    std::vector<int32_t> prompt_ids = tok_.encode(formatted, true);
    if (prompt_ids.empty()) return "";

    reset_state();
    const int n_prompt = static_cast<int>(prompt_ids.size());
    stats.prompt_tokens = n_prompt;

    const bool greedy = (sp.temperature <= 0.0f);
    const int hc_dim = static_cast<int>(hp_.hc_count * hp_.n_embd);
    const bool use_mtp = cfg_.enable_mtp && cfg_.draft_k > 0 && greedy;

    std::vector<float> prompt_h_host;
    if (use_mtp) prompt_h_host.resize(static_cast<size_t>(n_prompt) * hc_dim);

    auto t_prefill = std::chrono::steady_clock::now();
    int32_t next_tok = 0;

    for (int off = 0; off < n_prompt; off += MAX_STEP_BATCH) {
        int chunk = std::min(MAX_STEP_BATCH, n_prompt - off);
        bool is_last = (off + chunk == n_prompt);
        int32_t argm = 0;
        forward_trunk_batch(prompt_ids.data() + off, chunk, n_past_,
                            false, false, greedy && is_last, is_last ? &argm : nullptr);
        if (use_mtp) {
            cuda_.memcpy_dtoh(prompt_h_host.data() + static_cast<size_t>(off) * hc_dim,
                              d_h_trunk_, static_cast<size_t>(chunk) * hc_dim * sizeof(float));
        }
        for (int i = 0; i < chunk; ++i) token_history_.push_back(prompt_ids[off + i]);
        n_past_ += chunk;
        if (is_last) {
            next_tok = greedy ? argm : sample_logits(logits_host_.data(), sp, rng_state);
        }
    }

    if (use_mtp && n_prompt >= 2) {
        for (int off = 0; off < n_prompt - 1; off += MAX_STEP_BATCH) {
            int chunk = std::min(MAX_STEP_BATCH, (n_prompt - 1) - off);
            cuda_.memcpy_htod_async(d_mtp_h_a_, prompt_h_host.data() + static_cast<size_t>(off) * hc_dim,
                                    static_cast<size_t>(chunk) * hc_dim * sizeof(float));
            run_mtp_step(prompt_ids.data() + off + 1, d_mtp_h_a_, chunk, mtp_pos_, false, true, 0, nullptr);
            mtp_pos_ += chunk;
        }
        cuda_.memcpy_htod_async(d_mtp_h_a_, prompt_h_host.data() + static_cast<size_t>(n_prompt - 1) * hc_dim,
                                static_cast<size_t>(hc_dim) * sizeof(float));
        cuda_.sync_stream();
    }

    stats.prefill_ms = ms_since(t_prefill);

    if (cfg_.adaptive_vram_cache) {
        rebalance_vram_experts(6);
    }

    std::string output;
    auto emit = [&](int32_t tid) -> bool {
        if (tid == tok_.eos_id() || tid == tok_.im_end_id()) return false;
        std::string piece = tok_.decode_token(tid);
        output += piece;
        if (on_token) on_token(piece);
        ++stats.generated_tokens;
        return stats.generated_tokens < sp.max_tokens;
    };

    auto t_decode = std::chrono::steady_clock::now();
    prof_wait_gpu_ms_ = 0.0;
    prof_cpu_moe_ms_ = 0.0;
    prof_ple_ms_ = 0.0;
    prof_lm_head_ms_ = 0.0;
    prof_mtp_draft_ms_ = 0.0;
    prof_mtp_sync_ms_ = 0.0;
    prof_active_ = cfg_.profile;

    if (!emit(next_tok)) {
        stats.decode_ms = ms_since(t_decode);
        return output;
    }

    if (!use_mtp) {
        while (stats.generated_tokens < sp.max_tokens && n_past_ + 1 < cfg_.max_ctx) {
            int32_t argm = 0;
            forward_trunk_batch(&next_tok, 1, n_past_, false, false, greedy, &argm);
            token_history_.push_back(next_tok);
            ++n_past_;
            next_tok = greedy ? argm : sample_logits(logits_host_.data(), sp, rng_state);
            if (!emit(next_tok)) break;
        }
    } else {
        const int K = std::min(cfg_.draft_k, MAX_STEP_BATCH - 1);
        int32_t verify_toks[MAX_STEP_BATCH];
        int32_t verify_out[MAX_STEP_BATCH];
        bool has_pending_mtp = false;
        int pending_mtp_count = 0;
        int32_t pending_mtp_toks[MAX_STEP_BATCH];
        int pending_mtp_pos0 = 0;

        while (stats.generated_tokens < sp.max_tokens && n_past_ + K + 2 < cfg_.max_ctx) {
            verify_toks[0] = next_tok;
            int n_draft = 0;
            int mtp_base_pos = mtp_pos_;
            CUdeviceptr cur_h = d_mtp_h_a_;
            CUdeviceptr nxt_h = d_mtp_h_b_;

            auto td0 = prof_active_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (int d = 0; d < K; ++d) {
                int32_t dt = 0;
                if (d == 0 && has_pending_mtp) {
                    int mB = pending_mtp_count + 1;
                    pending_mtp_toks[pending_mtp_count] = verify_toks[0];
                    run_mtp_step(pending_mtp_toks, d_h_trunk_, mB, pending_mtp_pos0 + cfg_.mtp_pos_offset, true, true, nxt_h, &dt);
                    if (K > 1) {
                        cuda_.memcpy_dtod_async(cur_h,
                                                nxt_h + static_cast<size_t>(mB - 1) * hc_dim * sizeof(float),
                                                static_cast<size_t>(hc_dim) * sizeof(float));
                    }
                    has_pending_mtp = false;
                } else {
                    int32_t in_t = verify_toks[d];
                    run_mtp_step(&in_t, cur_h, 1, mtp_base_pos + d + cfg_.mtp_pos_offset, true, true, nxt_h, &dt);
                    std::swap(cur_h, nxt_h);
                }
                verify_toks[d + 1] = dt;
                ++n_draft;
                if (dt == tok_.eos_id() || dt == tok_.im_end_id()) break;
            }
            if (prof_active_) prof_mtp_draft_ms_ += ms_since(td0);

            int B = 1 + n_draft;
            forward_trunk_batch(verify_toks, B, n_past_, true, true, true, verify_out);

            int n_accept = 0;
            while (n_accept < n_draft && verify_out[n_accept] == verify_toks[n_accept + 1]) {
                ++n_accept;
            }
            for (int d = 0; d < n_draft && d < 8; ++d) {
                ++stats.mtp_depth_total[d];
                if (d < n_accept) ++stats.mtp_depth_accepted[d];
            }
            stats.mtp_draft_total += n_draft;
            stats.mtp_draft_accepted += n_accept;

            int committed = n_accept + 1;
            if (committed < B) {
                rollback_trunk_states(committed);
            }
            for (int i = 0; i < committed; ++i) {
                token_history_.push_back(verify_toks[i]);
            }
            n_past_ += committed;

            bool keep_going = true;
            for (int i = 0; i < n_accept; ++i) {
                if (!emit(verify_toks[i + 1])) {
                    keep_going = false;
                    break;
                }
            }
            int32_t final_tok = verify_out[n_accept];
            if (keep_going) {
                if (!emit(final_tok)) keep_going = false;
            }
            if (!keep_going) break;

            if (n_accept > 0 && n_accept + 1 <= MAX_STEP_BATCH) {
                has_pending_mtp = true;
                pending_mtp_count = n_accept;
                for (int i = 0; i < n_accept; ++i) pending_mtp_toks[i] = verify_toks[i + 1];
                pending_mtp_pos0 = mtp_base_pos + 1;
            } else {
                has_pending_mtp = false;
                cuda_.memcpy_dtod_async(d_mtp_h_a_,
                                        d_h_trunk_ + static_cast<size_t>(n_accept) * hc_dim * sizeof(float),
                                        static_cast<size_t>(hc_dim) * sizeof(float));
            }
            mtp_pos_ = mtp_base_pos + committed;
            next_tok = final_tok;
        }
    }

    prof_active_ = false;
    stats.decode_ms = ms_since(t_decode);
    stats.prof_wait_gpu_ms = prof_wait_gpu_ms_;
    stats.prof_cpu_moe_ms = prof_cpu_moe_ms_;
    stats.prof_ple_ms = prof_ple_ms_;
    stats.prof_lm_head_ms = prof_lm_head_ms_;
    stats.prof_mtp_draft_ms = prof_mtp_draft_ms_;
    stats.prof_mtp_sync_ms = prof_mtp_sync_ms_;
    stats.vram_expert_hits = stat_vram_hits_;
    stats.total_expert_evals = stat_exp_evals_;
    stats.ple_hits = ple_cache_.hits() - ple_h0;
    stats.ple_misses = ple_cache_.misses() - ple_m0;

    if (cfg_.adaptive_vram_cache) {
        rebalance_vram_experts(8);
        if (!cfg_.hot_profile_path.empty()) save_hot_profile(cfg_.hot_profile_path);
    }
    return output;
}
