#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30
};

struct TensorInfo {
    std::string name;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t n_dims = 0;
    GgmlType type = GgmlType::F32;
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
    const void* data = nullptr;

    uint64_t nelements() const {
        return dims[0] * dims[1] * dims[2] * dims[3];
    }
};

struct ModelHParams {
    uint32_t n_layer_all = 41;
    uint32_t n_layer = 40;
    uint32_t n_layer_nextn = 1;
    uint32_t context_length = 1048576;
    uint32_t n_embd = 2048;
    uint32_t n_vocab = 248320;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    uint32_t rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;

    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;

    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_time_step_rank = 32;
    uint32_t ssm_inner_size = 4096;

    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 256;

    uint32_t indexer_n_head = 4;
    uint32_t indexer_head_size = 128;
    uint32_t indexer_top_k = 2048;
    uint32_t indexer_kpool = 4;

    uint32_t ple_layer = 1;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 16;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_head_dim = 128;
    int32_t ple_eos_token_id = 248044;
    int32_t ple_image_token_id = 248056;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    std::vector<bool> is_recurrent;
    std::vector<uint32_t> compress_ratios;

    int32_t eos_token_id = 248046;
    int32_t pad_token_id = 248044;
};

struct TokenizerData {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::vector<int32_t> token_types;
    int32_t eos_token_id = 248046;
    int32_t pad_token_id = 248044;
};

uint64_t ggml_type_nbytes(GgmlType t, uint64_t nel);

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();

    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

    bool open(const std::string& path);
    void close();
    void release_head_view();

    const TensorInfo* find_tensor(const std::string& name) const;
    const TensorInfo& require_tensor(const std::string& name) const;

    const ModelHParams& hparams() const { return hp_; }
    const TokenizerData& tokenizer_data() const { return tok_; }
    const std::string& file_path() const { return path_; }
    uint64_t file_size() const { return file_size_; }

    static std::string discover_ollama_qwen4();

private:
    std::string path_;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    void* head_view_base_ = nullptr;
    uint64_t head_view_offset_ = 0;
    uint64_t head_view_size_ = 0;
    void* body_view_base_ = nullptr;
    uint64_t body_view_offset_ = 0;
    uint64_t body_view_size_ = 0;

    ModelHParams hp_;
    TokenizerData tok_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};
