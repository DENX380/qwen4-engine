#include "engine.h"
#include "hot_experts_prior.h"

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

std::string get_default_cache_dir() {
    char buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableA("LOCALAPPDATA", buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH - 32) {
        std::string dir = std::string(buf, n) + "\\qwen4_engine";
        CreateDirectoryA(dir.c_str(), nullptr);
        return dir;
    }
    return ".";
}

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

GpuTensor Qwen4Engine::upload_tensor_as_f16(const std::string& name) {
    const TensorInfo& ti = model_.require_tensor(name);
    if (ti.type != GgmlType::F32) return upload_tensor(name);
    const size_t n = static_cast<size_t>(ti.nelements());
    const float* src = static_cast<const float*>(ti.data);
    std::vector<uint16_t> tmp(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vf = _mm256_loadu_ps(src + i);
        __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp.data() + i), vh);
    }
    for (; i < n; ++i) {
        __m128 vf = _mm_set_ss(src[i]);
        __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        tmp[i] = static_cast<uint16_t>(_mm_extract_epi16(vh, 0));
    }
    GpuTensor gt;
    gt.type = GgmlType::F16;
    gt.nbytes = n * sizeof(uint16_t);
    gt.ptr = cuda_.upload(tmp.data(), static_cast<size_t>(gt.nbytes));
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
    std::string cache_dir = get_default_cache_dir();
    if (!cuda_.init(cache_dir)) return false;
    resolved_hot_profile_path_ = cfg_.hot_profile_path.empty()
                                     ? (cache_dir + "\\qwen4_hot_experts.bin")
                                     : cfg_.hot_profile_path;

    fn_gpu_wait_cpu_ = cuda_.get_kernel("gpu_wait_cpu_kernel");
    fn_quant_q8k_    = cuda_.get_kernel("quantize_q8k_kernel");
    fn_mv_q4k_       = cuda_.get_kernel("matvec_q4k_q8k_kernel");
    fn_mv_q4k_b1_    = cuda_.get_kernel("matvec_q4k_b1_kernel");
    fn_mv_q4k_b2_    = cuda_.get_kernel("matvec_q4k_b2_kernel");
    fn_mv_q4k_b2_k64_= cuda_.get_kernel("matvec_q4k_b2_k64_kernel");
    fn_mv_q6k_       = cuda_.get_kernel("matvec_q6k_q8k_kernel");
    fn_mv_q6k_b1_    = cuda_.get_kernel("matvec_q6k_b1_kernel");
    fn_mv_q6k_b1_idx_= cuda_.get_kernel("matvec_q6k_b1_indexed_kernel");
    fn_mv_q6k_b2_    = cuda_.get_kernel("matvec_q6k_b2_kernel");
    fn_mv_q6k_b2_k64_= cuda_.get_kernel("matvec_q6k_b2_k64_kernel");
    fn_mv_f16_       = cuda_.get_kernel("matvec_f16_f32_kernel");
    fn_mv_bf16_      = cuda_.get_kernel("matvec_bf16_f32_kernel");
    fn_mv_f32_       = cuda_.get_kernel("matvec_f32_f32_kernel");
    fn_hc_init_      = cuda_.get_kernel("hc_init_repeat_kernel");
    fn_hc_rmsnorm_   = cuda_.get_kernel("hc_grouped_rmsnorm_kernel");
    fn_silu_quant_   = cuda_.get_kernel("silu_prefix_quant_kernel");
    fn_hc_gate_mean_quant_ = cuda_.get_kernel("hc_gate_mean_quant_kernel");
    fn_hc_combine_   = cuda_.get_kernel("hc_combine_kernel");
    fn_hc_combine_rmsnorm_ = cuda_.get_kernel("hc_combine_rmsnorm_quant_kernel");
    fn_hc_combine_rmsnorm_pcie_ = cuda_.get_kernel("hc_combine_rmsnorm_quant_pcie_kernel");
    fn_hc_silu_up_gate_mean_ = cuda_.get_kernel("hc_silu_up_gate_mean_kernel");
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
    fn_gpu_moe_gu_b2_     = cuda_.get_kernel("gpu_moe_gu_b2_kernel");
    fn_gpu_moe_dn_b2_q4k_ = cuda_.get_kernel("gpu_moe_dn_b2_q4k_kernel");
    fn_gpu_moe_dn_b2_q6k_ = cuda_.get_kernel("gpu_moe_dn_b2_q6k_kernel");
    fn_gpu_moe_gu_   = cuda_.get_kernel("gpu_moe_shexp_gate_up_silu_kernel");
    fn_gpu_moe_quant_= cuda_.get_kernel("gpu_moe_quant_active_kernel");
    fn_gpu_moe_dn_   = cuda_.get_kernel("gpu_moe_shexp_down_kernel");
    fn_mtp_eh_       = cuda_.get_kernel("mtp_fuse_eh_kernel");
    fn_argmax_p1_    = cuda_.get_kernel("argmax_f32_p1_kernel");
    fn_argmax_p2_    = cuda_.get_kernel("argmax_f32_p2_kernel");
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

        L.ffn_gate_inp       = upload_tensor_as_f16(tname("ffn_gate_inp.weight"));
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
    d_argmax_vals_  = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * 32 * sizeof(float));
    d_argmax_idxs_  = cuda_.alloc(static_cast<size_t>(MAX_STEP_BATCH) * 32 * sizeof(int32_t));

    if (cfg_.enable_mtp && cfg_.mtp_shortlist) {
        const auto& toks = model_.tokenizer_data().tokens;
        const int V = static_cast<int>(hp_.n_vocab);
        mtp_vocab_present_.assign(V, 0);
        mtp_vocab_ids_host_.clear();
        mtp_vocab_ids_host_.reserve(65536);
        auto add_id = [&](int32_t id) {
            if (id >= 0 && id < V && !mtp_vocab_present_[id]) {
                mtp_vocab_present_[id] = 1;
                mtp_vocab_ids_host_.push_back(id);
            }
        };
        const int base_prefix = std::min(V, 24576);
        for (int i = 0; i < base_prefix; ++i) add_id(i);
        add_id(tok_.eos_id());
        add_id(tok_.im_end_id());
        for (int i = base_prefix; i < V && i < static_cast<int>(toks.size()); ++i) {
            const std::string& piece = tok_.decode_token(i);
            if (piece.empty()) continue;
            bool ascii_only = true;
            bool has_cyrillic = false;
            for (size_t j = 0; j < piece.size(); ++j) {
                unsigned char c = static_cast<unsigned char>(piece[j]);
                if (c >= 0x80) {
                    ascii_only = false;
                    if ((c == 0xD0 || c == 0xD1) && j + 1 < piece.size()) {
                        unsigned char c2 = static_cast<unsigned char>(piece[j + 1]);
                        if (c2 >= 0x80 && c2 <= 0xBF) has_cyrillic = true;
                    }
                }
            }
            if ((ascii_only && i < 60000) || (has_cyrillic && i < 160000)) add_id(i);
        }
        std::sort(mtp_vocab_ids_host_.begin(), mtp_vocab_ids_host_.end());
        mtp_base_vocab_count_ = static_cast<int>(mtp_vocab_ids_host_.size());
        mtp_cur_vocab_count_ = mtp_base_vocab_count_;
        d_mtp_vocab_ids_ = cuda_.alloc(static_cast<size_t>(std::min(V, mtp_base_vocab_count_ + 4096)) * sizeof(int32_t));
        cuda_.memcpy_htod(d_mtp_vocab_ids_, mtp_vocab_ids_host_.data(), static_cast<size_t>(mtp_base_vocab_count_) * sizeof(int32_t));
    }

    mb_xq8_stride_b_ = static_cast<size_t>(MAX_STEP_BATCH) * (hp_.n_embd / 256);
    mb_x_stride_f_ = static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_embd;
    mb_id_stride_i_ = static_cast<size_t>(MAX_STEP_BATCH) * hp_.n_expert_used;
    size_t x_mb_sz   = static_cast<size_t>(n_main) * mb_xq8_stride_b_ * sizeof(BlockQ8K);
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
    carve(x_mb_sz, reinterpret_cast<void**>(&h_xq8_mailbox_), &d_xq8_mailbox_);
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
    size_t nvml_free = 0, nvml_total = 0;
    if (cuda_.query_physical_vram(nvml_free, nvml_total)) {
        free_vram = std::min(free_vram, nvml_free);
        total_vram = nvml_total;
    }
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
    bool loaded_disk_prior = false;
    auto try_load_prior = [&](const std::string& path) -> bool {
        if (path.empty()) return false;
        std::ifstream pf(path, std::ios::binary);
        if (!pf) return false;
        pf.read(reinterpret_cast<char*>(prior_hits.data()),
                static_cast<std::streamsize>(prior_hits.size() * sizeof(uint64_t)));
        return pf.gcount() == static_cast<std::streamsize>(prior_hits.size() * sizeof(uint64_t));
    };
    if (try_load_prior(resolved_hot_profile_path_)) {
        has_prior = true;
        loaded_disk_prior = true;
    } else if (cfg_.hot_profile_path.empty() && try_load_prior("qwen4_hot_experts.bin")) {
        has_prior = true;
        loaded_disk_prior = true;
    } else if (n_main == 40 && hp_.n_expert == 256) {
        for (size_t i = 0; i < prior_hits.size(); ++i) {
            prior_hits[i] = kDefaultHotExpertsPrior[i];
        }
        has_prior = true;
    }

    uint64_t total_prior_hits = 0;
    for (uint64_t v : prior_hits) total_prior_hits += v;
    cold_start_ = (!loaded_disk_prior || total_prior_hits < 50000ULL);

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
                layers_[il].expert_hits[e] = loaded_disk_prior ? h : (h >> 4);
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
    } else if (cfg_.bg_pretouch) {
        start_bg_pretouch();
    }

    cuda_.query_mem_info(free_vram, total_vram);
    if (cuda_.query_physical_vram(nvml_free, nvml_total)) {
        free_vram = nvml_free;
        total_vram = nvml_total;
    }
    load_stats_.load_ms = ms_since(t0);
    const char* prior_mode = loaded_disk_prior ? "knapsack" : (has_prior ? "builtin-knapsack" : "uniform");
    std::fprintf(stderr,
                 "[qwen4_engine] Loaded on %s (sm_%d%d) in %.1f ms | VRAM used=%.2f/%.2f GB | GPU experts=%d/%d (%s) | MTP=%s(%d) | CPU threads=%d (AVX2+FMA)\n",
                 cuda_.device_name().c_str(), cuda_.sm_major(), cuda_.sm_minor(),
                 load_stats_.load_ms,
                 (total_vram - free_vram) / 1e9, total_vram / 1e9,
                 total_gpu_exps, n_main * static_cast<int>(hp_.n_expert),
                 prior_mode,
                 cfg_.enable_mtp ? "ON" : "OFF",
                 mtp_base_vocab_count_,
                 cpu_moe_.num_threads());
    return true;
}

void Qwen4Engine::shutdown() {
    stop_bg_pretouch();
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
    cuda_.free(d_argmax_vals_); d_argmax_vals_ = 0;
    cuda_.free(d_argmax_idxs_); d_argmax_idxs_ = 0;
    cuda_.free(d_mtp_vocab_ids_); d_mtp_vocab_ids_ = 0;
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
    int nb = K >> 8;
    const bool is_q6 = (w.type == GgmlType::Q6_K);
    if (B == 2 && N <= 512 && K >= 2048) {
        CUfunction fn = is_q6 ? fn_mv_q6k_b2_k64_ : fn_mv_q4k_b2_k64_;
        cuda_.launch(fn, static_cast<uint32_t>((N + 3) / 4), 1, 1, 256, 1, 1, 0, nullptr, args);
        return;
    }
    uint32_t smem = 0;
    CUfunction fn = nullptr;
    if (B == 1) {
        fn = is_q6 ? fn_mv_q6k_b1_ : fn_mv_q4k_b1_;
        if (nb <= 16) smem = static_cast<uint32_t>(nb * sizeof(GpuQ8K));
    } else if (B == 2) {
        fn = is_q6 ? fn_mv_q6k_b2_ : fn_mv_q4k_b2_;
        if (nb <= 16) smem = static_cast<uint32_t>(2 * nb * sizeof(GpuQ8K));
    } else {
        fn = is_q6 ? fn_mv_q6k_ : fn_mv_q4k_;
    }
    cuda_.launch(fn, static_cast<uint32_t>((N + 15) / 16), 1, 1, 256, 1, 1, smem, nullptr, args);
}

void Qwen4Engine::launch_argmax(CUdeviceptr d_logits, CUdeviceptr d_out_ids, CUdeviceptr d_done_flag,
                                int vocab, int n_out, int done_seq) {
    int n_chunks = 32;
    void* a1[] = {&d_logits, &d_argmax_vals_, &d_argmax_idxs_, &vocab};
    cuda_.launch(fn_argmax_p1_, static_cast<uint32_t>(n_chunks), static_cast<uint32_t>(n_out), 1,
                 256, 1, 1, 0, nullptr, a1);
    CUdeviceptr df = (n_out == 1) ? d_done_flag : 0;
    void* a2[] = {&d_argmax_vals_, &d_argmax_idxs_, &d_out_ids, &df, &n_chunks, &n_out, &done_seq};
    cuda_.launch(fn_argmax_p2_, static_cast<uint32_t>(n_out), 1, 1, 32, 1, 1, 0, nullptr, a2);
    if (d_done_flag && n_out > 1) {
        void* aso[] = {&d_done_flag, &done_seq};
        cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
    }
}

void Qwen4Engine::run_hc_mix(CUdeviceptr res_hc, const GpuTensor& w_norm, const GpuTensor& w_down_inj,
                             const GpuTensor& w_up, CUdeviceptr out_mixed, CUdeviceptr out_mixed_q8, int B,
                             bool has_inject, bool skip_rmsnorm) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int hc = static_cast<int>(hp_.hc_count);
    int hc_dim = n_embd * hc;
    int hc_lr = static_cast<int>(hp_.hc_low_rank);
    int down_n = has_inject ? (hc_lr + hc) : hc_lr;
    float eps = hp_.rms_eps;

    if (!skip_rmsnorm) {
        CUdeviceptr wn = w_norm.ptr;
        void* a1[] = {&res_hc, &wn, &d_xn_, &d_q8k_hc_, &n_embd, &hc, &B, &eps};
        cuda_.launch(fn_hc_rmsnorm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, a1);
    }

    launch_matvec(w_down_inj, d_q8k_hc_, d_hc_lo_inj_, down_n, hc_dim, B, 1.0f / static_cast<float>(hc), down_n);

    if (hc_lr == 256 && (B == 1 || B == 2)) {
        CUdeviceptr wu = w_up.ptr;
        int is_q6 = (w_up.type == GgmlType::Q6_K) ? 1 : 0;
        void* af[] = {&d_hc_lo_inj_, &wu, &d_xn_, &out_mixed, &n_embd, &hc, &down_n, &is_q6, &B};
        cuda_.launch(fn_hc_silu_up_gate_mean_, static_cast<uint32_t>((n_embd + 15) / 16), 1, 1,
                     256, 1, 1, 0, nullptr, af);
        if (out_mixed_q8) {
            launch_quant_q8k(out_mixed, out_mixed_q8, n_embd, n_embd, B);
        }
        return;
    }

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
    CUfunction fn_rt = (L.ffn_gate_inp.type == GgmlType::F16) ? fn_mv_f16_ : fn_mv_f32_;
    cuda_.launch(fn_rt, static_cast<uint32_t>((n_exp + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, art);

    int sig_mode = gpu_only ? 0 : ((B == 1) ? 1 : 2);
    int seq = gpu_only ? 0 : (++signal_seq_);
    CUdeviceptr sgw = L.ffn_gate_inp_shexp.ptr;
    void* ars[] = {&d_router_logits_, &d_cur_, &d_q8k_mid_, &sgw,
                   &d_topk_ids_, &d_topk_w_, &d_shexp_gate_,
                   &d_xq8_mailbox_, &d_ids_mailbox_, &d_w_mailbox_, &d_flag_,
                   &n_exp, &n_used, &n_embd, &B, &seq, &sig_mode};
    cuda_.launch(fn_router_sig_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, ars);

    if (!gpu_only && B > 1) {
        void* aso[] = {&d_flag_, &seq};
        cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
    }

    CUdeviceptr shg = L.ffn_gate_shexp.ptr, shu = L.ffn_up_shexp.ptr, shd = L.ffn_down_shexp.ptr;
    if (B == 2 && n_embd <= 2048) {
        void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                       &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                       &n_embd, &n_ff, &n_used};
        cuda_.launch(fn_gpu_moe_gu_b2_, static_cast<uint32_t>((n_ff + 15) / 16),
                     static_cast<uint32_t>(n_used + 1), 2, 256, 1, 1, 0, nullptr, agu);
    } else {
        void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                       &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                       &n_embd, &n_ff, &n_used, &B};
        cuda_.launch(fn_gpu_moe_gu_, static_cast<uint32_t>((n_ff + 7) / 8),
                     static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                     128, 1, 1, 0, nullptr, agu);
    }

    void* aqa[] = {&d_moe_inter_, &d_moe_inter_q8_, &L.d_gpu_slot_map, &d_topk_ids_, &n_ff, &n_used};
    cuda_.launch(fn_gpu_moe_quant_, static_cast<uint32_t>(n_ff / 256),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 256, 1, 1, 0, nullptr, aqa);

    if (B == 2) {
        void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                       &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                       &n_embd, &n_ff, &n_used};
        CUfunction fn_dn = is_q6 ? fn_gpu_moe_dn_b2_q6k_ : fn_gpu_moe_dn_b2_q4k_;
        cuda_.launch(fn_dn, static_cast<uint32_t>((n_embd + 15) / 16), 1, 1,
                     256, 1, 1, 0, nullptr, adn);
    } else {
        void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                       &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                       &n_embd, &n_ff, &n_used, &is_q6, &B};
        cuda_.launch(fn_gpu_moe_dn_, static_cast<uint32_t>((n_embd + 7) / 8), static_cast<uint32_t>(B), 1,
                     128, 1, 1, 0, nullptr, adn);
    }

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
            cpu_moe_.compute_moe_q8(L.cpu_moe, h_xq8_mailbox_, h_ids_mailbox_, h_w_mailbox_, B, h_cpu_moe_out_);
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

void Qwen4Engine::enqueue_layer_ffn_pipelined(LayerGpu& L, int il, int B, int seq_id,
                                              CUdeviceptr next_attn_norm_ptr, CUevent* ev_slots) {
    int n_embd = static_cast<int>(hp_.n_embd);
    int n_exp = static_cast<int>(hp_.n_expert);
    int n_used = static_cast<int>(hp_.n_expert_used);
    int n_ff = static_cast<int>(hp_.n_ff_exp);
    int is_q6 = (L.down_exp_type == GgmlType::Q6_K) ? 1 : 0;

    CUdeviceptr rtw = L.ffn_gate_inp.ptr;
    void* art[] = {&rtw, &d_cur_, &d_router_logits_, &n_exp, &n_embd, &B};
    CUfunction fn_rt = (L.ffn_gate_inp.type == GgmlType::F16) ? fn_mv_f16_ : fn_mv_f32_;
    cuda_.launch(fn_rt, static_cast<uint32_t>((n_exp + 3) / 4), 1, 1, 128, 1, 1, 0, nullptr, art);

    CUdeviceptr d_xq8_slot = d_xq8_mailbox_ + static_cast<size_t>(il) * mb_xq8_stride_b_ * sizeof(BlockQ8K);
    CUdeviceptr d_id_slot  = d_ids_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_ * sizeof(int32_t);
    CUdeviceptr d_w_slot   = d_w_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_ * sizeof(float);
    CUdeviceptr d_out_slot = d_cpu_moe_out_mapped_ + static_cast<size_t>(il) * mb_x_stride_f_ * sizeof(float);

    int sig_mode = (B == 1) ? 1 : 2;
    CUdeviceptr sgw = L.ffn_gate_inp_shexp.ptr;
    void* ars[] = {&d_router_logits_, &d_cur_, &d_q8k_mid_, &sgw,
                   &d_topk_ids_, &d_topk_w_, &d_shexp_gate_,
                   &d_xq8_slot, &d_id_slot, &d_w_slot, &d_flag_,
                   &n_exp, &n_used, &n_embd, &B, &seq_id, &sig_mode};
    cuda_.launch(fn_router_sig_, static_cast<uint32_t>(B), 1, 1, 256, 1, 1, 0, nullptr, ars);

    if (B > 1) {
        void* aso[] = {&d_flag_, &seq_id};
        cuda_.launch(fn_sig_only_, 1, 1, 1, 1, 1, 1, 0, nullptr, aso);
    }
    if (ev_slots) cuda_.record_event(ev_slots[5]);

    CUdeviceptr shg = L.ffn_gate_shexp.ptr, shu = L.ffn_up_shexp.ptr, shd = L.ffn_down_shexp.ptr;
    if (B == 2 && n_embd <= 2048) {
        void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                       &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                       &n_embd, &n_ff, &n_used};
        cuda_.launch(fn_gpu_moe_gu_b2_, static_cast<uint32_t>((n_ff + 15) / 16),
                     static_cast<uint32_t>(n_used + 1), 2, 256, 1, 1, 0, nullptr, agu);
    } else {
        void* agu[] = {&L.d_exp_gate_pool, &L.d_exp_up_pool, &shg, &shu,
                       &L.d_gpu_slot_map, &d_topk_ids_, &d_q8k_mid_, &d_moe_inter_,
                       &n_embd, &n_ff, &n_used, &B};
        cuda_.launch(fn_gpu_moe_gu_, static_cast<uint32_t>((n_ff + 7) / 8),
                     static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                     128, 1, 1, 0, nullptr, agu);
    }

    void* aqa[] = {&d_moe_inter_, &d_moe_inter_q8_, &L.d_gpu_slot_map, &d_topk_ids_, &n_ff, &n_used};
    cuda_.launch(fn_gpu_moe_quant_, static_cast<uint32_t>(n_ff / 256),
                 static_cast<uint32_t>(n_used + 1), static_cast<uint32_t>(B),
                 256, 1, 1, 0, nullptr, aqa);

    if (B == 2) {
        void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                       &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                       &n_embd, &n_ff, &n_used};
        CUfunction fn_dn = is_q6 ? fn_gpu_moe_dn_b2_q6k_ : fn_gpu_moe_dn_b2_q4k_;
        cuda_.launch(fn_dn, static_cast<uint32_t>((n_embd + 15) / 16), 1, 1,
                     256, 1, 1, 0, nullptr, adn);
    } else {
        void* adn[] = {&L.d_exp_down_pool, &shd, &L.d_gpu_slot_map, &d_topk_ids_, &d_topk_w_,
                       &d_shexp_gate_, &d_moe_inter_q8_, &d_gpu_ffn_out_,
                       &n_embd, &n_ff, &n_used, &is_q6, &B};
        cuda_.launch(fn_gpu_moe_dn_, static_cast<uint32_t>((n_embd + 7) / 8), static_cast<uint32_t>(B), 1,
                     128, 1, 1, 0, nullptr, adn);
    }
    if (ev_slots) cuda_.record_event(ev_slots[6]);

    void* awc[] = {&d_cpu_done_, &seq_id};
    cuda_.launch(fn_gpu_wait_cpu_, 1, 1, 1, 1, 1, 1, 0, nullptr, awc);
    if (ev_slots) cuda_.record_event(ev_slots[7]);

    int hc = static_cast<int>(hp_.hc_count);
    int inj_stride = static_cast<int>(hp_.hc_low_rank) + hc;
    int inj_off = static_cast<int>(hp_.hc_low_rank);
    int has_cpu = 2;
    if (next_attn_norm_ptr && n_embd == 2048 && hc == 4) {
        float eps = hp_.rms_eps;
        void* acb[] = {&d_res_hc_, &d_gpu_ffn_out_, &d_out_slot, &d_hc_lo_inj_,
                       &next_attn_norm_ptr, &d_xn_, &d_q8k_hc_,
                       &inj_stride, &inj_off, &n_embd, &hc, &B, &eps};
        cuda_.launch(fn_hc_combine_rmsnorm_pcie_, static_cast<uint32_t>(B), 1, 1,
                     1024, 1, 1, 0, nullptr, acb);
    } else {
        void* acb[] = {&d_res_hc_, &d_gpu_ffn_out_, &d_out_slot, &d_hc_lo_inj_,
                       &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
        cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, acb);
    }
    if (ev_slots) cuda_.record_event(ev_slots[8]);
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

    const bool do_gpu_prof = prof_active_ && !gpu_prof_printed_ && B == 2 && n_past_ >= 40;
    std::vector<CUevent> prof_evs;
    if (do_gpu_prof) {
        prof_evs.resize(24, nullptr);
        for (auto& ev : prof_evs) ev = cuda_.create_event();
        cuda_.record_event(prof_evs[22]);
    }

    int base_seq = signal_seq_;
    signal_seq_ += n_main;
    int cur_ple_seq = ++ple_seq_;
    int cur_tok_seq = ++tok_seq_;

    bool attn_normed = false;
    for (int il = 0; il < n_main; ++il) {
        LayerGpu& L = layers_[il];
        CUevent* evl = nullptr;
        if (do_gpu_prof) {
            if (il == 3) evl = prof_evs.data();
            else if (il == 4) evl = prof_evs.data() + 9;
        }

        if (L.is_ple) {
            attn_normed = false;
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

        if (evl) cuda_.record_event(evl[0]);
        run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, d_cur_, d_q8k_mid_, B, true, attn_normed);
        if (evl) cuda_.record_event(evl[1]);

        if (L.is_recr) run_gdn_attention(L, B, save_mtp_snap);
        else           run_qsa_attention(L, pos0, B);
        if (evl) cuda_.record_event(evl[2]);

        bool ffn_normed = false;
        if (n_embd == 2048) {
            int has_cpu = 0;
            float eps = hp_.rms_eps;
            CUdeviceptr fnw = L.hc_ffn_norm.ptr;
            void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                           &fnw, &d_xn_, &d_q8k_hc_,
                           &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu, &eps};
            cuda_.launch(fn_hc_combine_rmsnorm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, acb);
            ffn_normed = true;
        } else {
            int has_cpu = 0;
            void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                           &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
            cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                         256, 1, 1, 0, nullptr, acb);
        }
        if (evl) cuda_.record_event(evl[3]);

        run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, d_cur_, d_q8k_mid_, B, true, ffn_normed);
        if (evl) cuda_.record_event(evl[4]);
        CUdeviceptr next_norm = (il + 1 < n_main && !layers_[il + 1].is_ple && n_embd == 2048)
                                ? layers_[il + 1].hc_attn_norm.ptr : 0;
        enqueue_layer_ffn_pipelined(L, il, B, base_seq + il + 1, next_norm, evl);
        attn_normed = (next_norm != 0);
    }

    cuda_.memcpy_dtod_async(d_h_trunk_, d_res_hc_, static_cast<size_t>(B) * hc_dim * sizeof(float));

    int n_out = all_logits ? B : 1;
    CUdeviceptr head_in = all_logits ? d_res_hc_ : (d_res_hc_ + static_cast<size_t>(B - 1) * hc_dim * sizeof(float));
    CUevent* ev_lm = do_gpu_prof ? (prof_evs.data() + 18) : nullptr;
    if (ev_lm) cuda_.record_event(ev_lm[0]);
    run_hc_mix(head_in, output_hc_norm_, output_hc_down_, output_hc_up_, d_cur_, d_q8k_mid_, n_out, false);
    if (ev_lm) cuda_.record_event(ev_lm[1]);

    int vocab = static_cast<int>(hp_.n_vocab);
    launch_matvec(output_weight_, d_q8k_mid_, d_logits_, vocab, n_embd, n_out);
    if (ev_lm) cuda_.record_event(ev_lm[2]);

    if (greedy_only && out_argmax_ids) {
        launch_argmax(d_logits_, d_argmax_stage_mapped_, d_tok_done_, vocab, n_out, cur_tok_seq);
    }
    if (ev_lm) cuda_.record_event(ev_lm[3]);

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

        const BlockQ8K* xq8_slot = h_xq8_mailbox_ + static_cast<size_t>(il) * mb_xq8_stride_b_;
        const int32_t* id_slot   = h_ids_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_;
        const float* w_slot      = h_w_mailbox_ + static_cast<size_t>(il) * mb_id_stride_i_;
        float* out_slot          = h_cpu_moe_out_ + static_cast<size_t>(il) * mb_x_stride_f_;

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
            cpu_moe_.compute_moe_q8(L.cpu_moe, xq8_slot, id_slot, w_slot, B, out_slot);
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

    if (do_gpu_prof) {
        cuda_.sync_stream();
        CUevent* eq = prof_evs.data();
        CUevent* eg = prof_evs.data() + 9;
        double q_hc_a = cuda_.elapsed_ms(eq[0], eq[1]);
        double q_attn = cuda_.elapsed_ms(eq[1], eq[2]);
        double q_cb_a = cuda_.elapsed_ms(eq[2], eq[3]);
        double q_hc_f = cuda_.elapsed_ms(eq[3], eq[4]);
        double q_rt   = cuda_.elapsed_ms(eq[4], eq[5]);
        double q_gmoe = cuda_.elapsed_ms(eq[5], eq[6]);
        double q_wait = cuda_.elapsed_ms(eq[6], eq[7]);
        double q_cb_f = cuda_.elapsed_ms(eq[7], eq[8]);

        double g_hc_a = cuda_.elapsed_ms(eg[0], eg[1]);
        double g_attn = cuda_.elapsed_ms(eg[1], eg[2]);
        double g_cb_a = cuda_.elapsed_ms(eg[2], eg[3]);
        double g_hc_f = cuda_.elapsed_ms(eg[3], eg[4]);
        double g_rt   = cuda_.elapsed_ms(eg[4], eg[5]);
        double g_gmoe = cuda_.elapsed_ms(eg[5], eg[6]);
        double g_wait = cuda_.elapsed_ms(eg[6], eg[7]);
        double g_cb_f = cuda_.elapsed_ms(eg[7], eg[8]);

        double t_lm_hc = cuda_.elapsed_ms(ev_lm[0], ev_lm[1]);
        double t_lm_mv = cuda_.elapsed_ms(ev_lm[1], ev_lm[2]);
        double t_lm_am = cuda_.elapsed_ms(ev_lm[2], ev_lm[3]);
        double t_all   = cuda_.elapsed_ms(prof_evs[22], ev_lm[3]);
        std::fprintf(stderr,
                     "\n[GPU_STEP B=2] total=%.2f ms | L3(QSA): hc_a=%.3f attn=%.3f cb_a=%.3f hc_f=%.3f rt=%.3f gmoe=%.3f wait=%.3f cb_f=%.3f\n"
                     "               L4(GDN): hc_a=%.3f attn=%.3f cb_a=%.3f hc_f=%.3f rt=%.3f gmoe=%.3f wait=%.3f cb_f=%.3f\n"
                     "               EST 40L: hc=%.2f gdn(30)=%.2f qsa(10)=%.2f rt=%.2f gmoe=%.2f comb=%.2f | lm_hc=%.2f lm_mv=%.2f argmax=%.2f\n"
                     "[REGS] q4k_b1=%d q4k_b2=%d q6k_b1=%d q6k_b2=%d gdn_rec=%d moe_gu=%d moe_dn=%d\n",
                     t_all,
                     q_hc_a, q_attn, q_cb_a, q_hc_f, q_rt, q_gmoe, q_wait, q_cb_f,
                     g_hc_a, g_attn, g_cb_a, g_hc_f, g_rt, g_gmoe, g_wait, g_cb_f,
                     10.0 * (q_hc_a + q_hc_f) + 30.0 * (g_hc_a + g_hc_f),
                     30.0 * g_attn, 10.0 * q_attn,
                     10.0 * q_rt + 30.0 * g_rt,
                     10.0 * q_gmoe + 30.0 * g_gmoe,
                     10.0 * (q_cb_a + q_cb_f) + 30.0 * (g_cb_a + g_cb_f),
                     t_lm_hc, t_lm_mv, t_lm_am,
                     cuda_.get_kernel_num_regs(fn_mv_q4k_b1_), cuda_.get_kernel_num_regs(fn_mv_q4k_b2_),
                     cuda_.get_kernel_num_regs(fn_mv_q6k_b1_), cuda_.get_kernel_num_regs(fn_mv_q6k_b2_),
                     cuda_.get_kernel_num_regs(fn_gdn_rec_), cuda_.get_kernel_num_regs(fn_gpu_moe_gu_b2_),
                     cuda_.get_kernel_num_regs(fn_gpu_moe_dn_b2_q4k_));
        for (auto ev : prof_evs) cuda_.destroy_event(ev);
        gpu_prof_printed_ = true;
    }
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
    bool mtp_ffn_normed = false;
    if (n_embd == 2048) {
        int has_cpu = 0;
        CUdeviceptr fnw = M.hc_ffn_norm.ptr;
        void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                       &fnw, &d_xn_, &d_q8k_hc_,
                       &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu, &eps};
        cuda_.launch(fn_hc_combine_rmsnorm_, static_cast<uint32_t>(hc), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, acb);
        mtp_ffn_normed = true;
    } else {
        int has_cpu = 0;
        void* acb[] = {&d_res_hc_, &d_block_out_, &d_cpu_moe_out_, &d_hc_lo_inj_,
                       &inj_stride, &inj_off, &n_embd, &hc, &B, &has_cpu};
        cuda_.launch(fn_hc_combine_, static_cast<uint32_t>((n_embd + 255) / 256), static_cast<uint32_t>(B), 1,
                     256, 1, 1, 0, nullptr, acb);
    }

    run_hc_mix(d_res_hc_, M.hc_ffn_norm, M.hc_ffn_down_inject, M.hc_ffn_up, d_cur_, d_q8k_mid_, B, true, mtp_ffn_normed);
    run_layer_ffn(M, B, true);

    if (d_h_out) {
        cuda_.memcpy_dtod_async(d_h_out, d_res_hc_, static_cast<size_t>(B) * hc_dim * sizeof(float));
    }

    if (need_logits) {
        CUdeviceptr head_in = d_res_hc_ + static_cast<size_t>(B - 1) * hc_dim * sizeof(float);
        run_hc_mix(head_in, M.nextn_hc_head_norm, M.nextn_hc_head_down, M.nextn_hc_head_up, d_cur_, d_q8k_mid_, 1, false);
        int vocab = static_cast<int>(hp_.n_vocab);
        if (greedy_only && out_argmax_ids && cfg_.mtp_shortlist && d_mtp_vocab_ids_ && output_weight_.type == GgmlType::Q6_K) {
            int M_sub = mtp_cur_vocab_count_;
            float sc = 1.0f;
            CUdeviceptr wp = output_weight_.ptr;
            void* amv[] = {&wp, &d_q8k_mid_, &d_mtp_vocab_ids_, &d_logits_, &M_sub, &n_embd, &sc};
            uint32_t smem = static_cast<uint32_t>((n_embd >> 8) * sizeof(GpuQ8K));
            cuda_.launch(fn_mv_q6k_b1_idx_, static_cast<uint32_t>((M_sub + 15) / 16), 1, 1,
                         256, 1, 1, smem, nullptr, amv);
            int cur_tok_seq = ++tok_seq_;
            launch_argmax(d_logits_, d_argmax_stage_mapped_, d_tok_done_, M_sub, 1, cur_tok_seq);
            cuda_.flush_stream();
            while (*h_tok_done_ < cur_tok_seq) {
                _mm_pause();
            }
            int32_t best_sub = h_argmax_stage_[0];
            out_argmax_ids[0] = (best_sub >= 0 && best_sub < M_sub) ? mtp_vocab_ids_host_[best_sub] : 0;
        } else {
            launch_matvec(output_weight_, d_q8k_mid_, d_logits_, vocab, n_embd, 1);

            if (greedy_only && out_argmax_ids) {
                int cur_tok_seq = ++tok_seq_;
                launch_argmax(d_logits_, d_argmax_stage_mapped_, d_tok_done_, vocab, 1, cur_tok_seq);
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
}

void Qwen4Engine::start_bg_pretouch() {
    stop_bg_pretouch();
    bg_pretouch_stop_.store(false, std::memory_order_release);
    bg_pretouch_pause_.store(false, std::memory_order_release);
    bg_pretouch_done_.store(false, std::memory_order_release);
    bg_pretouch_thread_ = std::thread(&Qwen4Engine::bg_pretouch_worker, this);
}

void Qwen4Engine::stop_bg_pretouch() {
    bg_pretouch_stop_.store(true, std::memory_order_release);
    bg_pretouch_pause_.store(false, std::memory_order_release);
    if (bg_pretouch_thread_.joinable()) {
        bg_pretouch_thread_.join();
    }
}

void Qwen4Engine::bg_pretouch_worker() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    auto fn = reinterpret_cast<PrefetchFn>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (!fn) {
        bg_pretouch_done_.store(true, std::memory_order_release);
        return;
    }

    struct ExpItem {
        int layer;
        int exp;
        uint64_t hits;
    };
    const int n_main = static_cast<int>(hp_.n_layer);
    const int n_exp = static_cast<int>(hp_.n_expert);
    std::vector<ExpItem> items;
    items.reserve(static_cast<size_t>(n_main) * n_exp);
    for (int il = 0; il < n_main; ++il) {
        const auto& L = layers_[il];
        for (int e = 0; e < n_exp; ++e) {
            if (!L.cpu_moe.gpu_mask[e]) {
                items.push_back({il, e, L.expert_hits[e]});
            }
        }
    }
    std::sort(items.begin(), items.end(), [](const ExpItem& a, const ExpItem& b) {
        return a.hits > b.hits;
    });

    constexpr size_t BATCH_EXPS = 32;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> batch;
    batch.reserve(BATCH_EXPS * 3);
    for (size_t idx = 0; idx < items.size(); idx += BATCH_EXPS) {
        if (bg_pretouch_stop_.load(std::memory_order_acquire)) return;
        while (bg_pretouch_pause_.load(std::memory_order_acquire)) {
            if (bg_pretouch_stop_.load(std::memory_order_acquire)) return;
            Sleep(10);
        }
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys < (3ULL << 30)) {
            break;
        }
        batch.clear();
        size_t end = std::min(items.size(), idx + BATCH_EXPS);
        for (size_t i = idx; i < end; ++i) {
            const auto& cm = layers_[items[i].layer].cpu_moe;
            uint64_t e = static_cast<uint64_t>(items[i].exp);
            batch.push_back({const_cast<uint8_t*>(cm.gate_base + e * cm.gate_exp_stride),
                             static_cast<SIZE_T>(cm.gate_exp_stride)});
            batch.push_back({const_cast<uint8_t*>(cm.up_base + e * cm.up_exp_stride),
                             static_cast<SIZE_T>(cm.up_exp_stride)});
            batch.push_back({const_cast<uint8_t*>(cm.down_base + e * cm.down_exp_stride),
                             static_cast<SIZE_T>(cm.down_exp_stride)});
        }
        if (!batch.empty()) {
            fn(GetCurrentProcess(), batch.size(), batch.data(), 0);
        }
    }
    bg_pretouch_done_.store(true, std::memory_order_release);
}

void Qwen4Engine::pretouch_cpu_experts() {
    using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    auto fn = reinterpret_cast<PrefetchFn>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (!fn) return;
    struct ExpItem {
        int layer;
        int exp;
        uint64_t hits;
    };
    const int n_main = static_cast<int>(hp_.n_layer);
    const int n_exp = static_cast<int>(hp_.n_expert);
    std::vector<ExpItem> items;
    items.reserve(static_cast<size_t>(n_main) * n_exp);
    for (int il = 0; il < n_main; ++il) {
        const auto& L = layers_[il];
        for (int e = 0; e < n_exp; ++e) {
            if (!L.cpu_moe.gpu_mask[e]) {
                items.push_back({il, e, L.expert_hits[e]});
            }
        }
    }
    std::sort(items.begin(), items.end(), [](const ExpItem& a, const ExpItem& b) {
        return a.hits > b.hits;
    });
    auto tp = std::chrono::steady_clock::now();
    constexpr size_t BATCH_EXPS = 256;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> batch;
    batch.reserve(BATCH_EXPS * 3);
    size_t touched_exps = 0;
    for (size_t idx = 0; idx < items.size(); idx += BATCH_EXPS) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys < (2ULL << 30)) {
            break;
        }
        batch.clear();
        size_t end = std::min(items.size(), idx + BATCH_EXPS);
        for (size_t i = idx; i < end; ++i) {
            const auto& cm = layers_[items[i].layer].cpu_moe;
            uint64_t e = static_cast<uint64_t>(items[i].exp);
            batch.push_back({const_cast<uint8_t*>(cm.gate_base + e * cm.gate_exp_stride),
                             static_cast<SIZE_T>(cm.gate_exp_stride)});
            batch.push_back({const_cast<uint8_t*>(cm.up_base + e * cm.up_exp_stride),
                             static_cast<SIZE_T>(cm.up_exp_stride)});
            batch.push_back({const_cast<uint8_t*>(cm.down_base + e * cm.down_exp_stride),
                             static_cast<SIZE_T>(cm.down_exp_stride)});
        }
        if (!batch.empty()) {
            fn(GetCurrentProcess(), batch.size(), batch.data(), 0);
            touched_exps += (end - idx);
        }
    }
    std::fprintf(stderr, "[qwen4_engine] Pretouched %zu/%zu CPU experts into RAM in %.1f ms\n",
                 touched_exps, items.size(), ms_since(tp));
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

void Qwen4Engine::compute_top_probs(const float* logits, const SamplingParams& sp,
                                    std::vector<std::pair<float, int32_t>>& probs_out) {
    const int V = static_cast<int>(hp_.n_vocab);
    const int K = std::max(1, std::min(sp.top_k > 0 ? sp.top_k : 64, V));
    probs_out.clear();
    probs_out.reserve(static_cast<size_t>(K) + 1);

    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (static_cast<int>(probs_out.size()) < K) {
            probs_out.emplace_back(v, i);
            if (static_cast<int>(probs_out.size()) == K) {
                std::make_heap(probs_out.begin(), probs_out.end(), std::greater<std::pair<float, int32_t>>());
            }
        } else if (v > probs_out.front().first) {
            std::pop_heap(probs_out.begin(), probs_out.end(), std::greater<std::pair<float, int32_t>>());
            probs_out.back() = {v, i};
            std::push_heap(probs_out.begin(), probs_out.end(), std::greater<std::pair<float, int32_t>>());
        }
    }
    std::sort(probs_out.begin(), probs_out.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float inv_t = 1.0f / std::max(sp.temperature, 1e-6f);
    float mx = probs_out[0].first * inv_t;
    float sum = 0.0f;
    for (auto& p : probs_out) {
        p.first = std::exp(p.first * inv_t - mx);
        sum += p.first;
    }
    float inv_sum = 1.0f / sum;
    float cum = 0.0f;
    int cut = static_cast<int>(probs_out.size());
    for (int i = 0; i < static_cast<int>(probs_out.size()); ++i) {
        probs_out[i].first *= inv_sum;
        cum += probs_out[i].first;
        if (cum >= sp.top_p) {
            cut = i + 1;
            break;
        }
    }
    probs_out.resize(static_cast<size_t>(cut));
    if (cum > 0.0f) {
        float inv_cum = 1.0f / cum;
        for (auto& p : probs_out) p.first *= inv_cum;
    }
}

int32_t Qwen4Engine::sample_residual_without(const std::vector<std::pair<float, int32_t>>& probs,
                                             int32_t exclude_id, uint64_t& rng_state) {
    float rem = 0.0f;
    int32_t last_valid = probs.empty() ? 0 : probs[0].second;
    for (const auto& p : probs) {
        if (p.second != exclude_id) {
            rem += p.first;
            last_valid = p.second;
        }
    }
    if (rem <= 1e-7f) return last_valid;
    float r = rand_uniform01(rng_state) * rem;
    float acc = 0.0f;
    for (const auto& p : probs) {
        if (p.second == exclude_id) continue;
        acc += p.first;
        if (r <= acc) return p.second;
    }
    return last_valid;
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

    std::vector<std::pair<float, int32_t>> probs;
    compute_top_probs(logits, sp, probs);
    float r = rand_uniform01(rng_state);
    float acc = 0.0f;
    for (const auto& p : probs) {
        acc += p.first;
        if (r <= acc) return p.second;
    }
    return probs.back().second;
}

std::string Qwen4Engine::generate(const std::string& prompt,
                                  const SamplingParams& sp,
                                  bool use_chat_template,
                                  bool enable_thinking,
                                  const std::function<void(const std::string&)>& on_token,
                                  GenStats& stats,
                                  const std::string& system_prompt) {
    std::string formatted = use_chat_template ? tok_.format_chat(prompt, system_prompt, enable_thinking) : prompt;
    std::function<bool(const std::string&)> cb;
    if (on_token) {
        cb = [&on_token](const std::string& tok) {
            on_token(tok);
            return true;
        };
    }
    return generate_formatted(formatted, sp, cb, stats);
}

std::string Qwen4Engine::generate_messages(const std::vector<ChatMessage>& messages,
                                           const SamplingParams& sp,
                                           bool enable_thinking,
                                           const std::function<bool(const std::string&)>& on_token,
                                           GenStats& stats) {
    std::string formatted = tok_.format_messages(messages, enable_thinking);
    return generate_formatted(formatted, sp, on_token, stats);
}

std::string Qwen4Engine::generate_formatted(const std::string& formatted,
                                            const SamplingParams& sp,
                                            const std::function<bool(const std::string&)>& on_token,
                                            GenStats& stats) {
    struct PauseBgGuard {
        std::atomic<bool>& flag;
        explicit PauseBgGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
        ~PauseBgGuard() { flag.store(false, std::memory_order_release); }
    } bg_pause_guard(bg_pretouch_pause_);

    cuda_.bind_context();
    stats = GenStats{};
    stats.load_ms = load_stats_.load_ms;
    stat_vram_hits_ = 0;
    stat_exp_evals_ = 0;
    uint64_t ple_h0 = ple_cache_.hits();
    uint64_t ple_m0 = ple_cache_.misses();
    uint64_t rng_state = sp.seed;

    std::vector<int32_t> prompt_ids = tok_.encode(formatted, true);
    if (prompt_ids.empty()) return "";
    const int max_prompt_toks = std::max(16, cfg_.max_ctx - 32);
    if (static_cast<int>(prompt_ids.size()) > max_prompt_toks) {
        prompt_ids.erase(prompt_ids.begin(), prompt_ids.end() - max_prompt_toks);
    }

    reset_state();
    const int n_prompt = static_cast<int>(prompt_ids.size());
    stats.prompt_tokens = n_prompt;

    const bool greedy = (sp.temperature <= 0.0f);
    const int hc_dim = static_cast<int>(hp_.hc_count * hp_.n_embd);
    const bool use_mtp = cfg_.enable_mtp && cfg_.draft_k > 0;

    if (use_mtp && cfg_.mtp_shortlist && d_mtp_vocab_ids_) {
        const int max_cap = std::min(static_cast<int>(hp_.n_vocab), mtp_base_vocab_count_ + 4096);
        int added = 0;
        for (int32_t pid : prompt_ids) {
            if (pid >= 0 && pid < static_cast<int32_t>(hp_.n_vocab) && !mtp_vocab_present_[pid] &&
                mtp_cur_vocab_count_ < max_cap) {
                mtp_vocab_present_[pid] = 1;
                mtp_vocab_ids_host_.push_back(pid);
                ++mtp_cur_vocab_count_;
                ++added;
            }
        }
        if (added > 0) {
            cuda_.memcpy_htod_async(d_mtp_vocab_ids_ + static_cast<size_t>(mtp_cur_vocab_count_ - added) * sizeof(int32_t),
                                    mtp_vocab_ids_host_.data() + (mtp_cur_vocab_count_ - added),
                                    static_cast<size_t>(added) * sizeof(int32_t));
        }
    }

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
        rebalance_vram_experts(cold_start_ ? 16 : 6);
    }

    std::string output;
    auto emit = [&](int32_t tid) -> bool {
        if (tid == tok_.eos_id() || tid == tok_.im_end_id()) return false;
        std::string piece = tok_.decode_token(tid);
        output += piece;
        ++stats.generated_tokens;
        if (on_token && !on_token(piece)) return false;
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
    gpu_prof_printed_ = false;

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
            forward_trunk_batch(verify_toks, B, n_past_, true, true, greedy, greedy ? verify_out : nullptr);

            int n_accept = 0;
            int32_t final_tok = 0;
            if (greedy) {
                while (n_accept < n_draft && verify_out[n_accept] == verify_toks[n_accept + 1]) {
                    ++n_accept;
                }
                final_tok = verify_out[n_accept];
            } else {
                const int V = static_cast<int>(hp_.n_vocab);
                std::vector<std::pair<float, int32_t>> probs;
                bool rejected = false;
                for (int d = 0; d < n_draft; ++d) {
                    compute_top_probs(logits_host_.data() + static_cast<size_t>(d) * V, sp, probs);
                    int32_t dt = verify_toks[d + 1];
                    float p_dt = 0.0f;
                    for (const auto& kv : probs) {
                        if (kv.second == dt) { p_dt = kv.first; break; }
                    }
                    float u = rand_uniform01(rng_state);
                    if (u < p_dt) {
                        ++n_accept;
                    } else {
                        final_tok = sample_residual_without(probs, dt, rng_state);
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    final_tok = sample_logits(logits_host_.data() + static_cast<size_t>(n_draft) * V, sp, rng_state);
                }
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
            if (cfg_.mtp_shortlist && d_mtp_vocab_ids_ && final_tok >= 0 &&
                final_tok < static_cast<int32_t>(hp_.n_vocab) && !mtp_vocab_present_[final_tok]) {
                const int max_cap = std::min(static_cast<int>(hp_.n_vocab), mtp_base_vocab_count_ + 4096);
                if (mtp_cur_vocab_count_ < max_cap) {
                    mtp_vocab_present_[final_tok] = 1;
                    mtp_vocab_ids_host_.push_back(final_tok);
                    cuda_.memcpy_htod_async(d_mtp_vocab_ids_ + static_cast<size_t>(mtp_cur_vocab_count_) * sizeof(int32_t),
                                            &mtp_vocab_ids_host_.back(), sizeof(int32_t));
                    ++mtp_cur_vocab_count_;
                }
            }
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
        rebalance_vram_experts(cold_start_ ? 24 : 8);
        cold_start_ = false;
        if (!resolved_hot_profile_path_.empty()) save_hot_profile(resolved_hot_profile_path_);
    }
    return output;
}
