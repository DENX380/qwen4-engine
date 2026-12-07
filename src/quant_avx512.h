#pragma once

#include "gguf_loader.h"
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct BlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)

struct alignas(16) BlockQ8K {
    int8_t qs[256];
    int16_t bsums[16];
    float d;
    uint32_t pad[3];
};

static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K size mismatch");
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K size mismatch");
static_assert(sizeof(BlockQ8K) == 304, "BlockQ8K size mismatch");

void quantize_row_q8_K_avx512(const float* x, BlockQ8K* y, int n);
void dequantize_row_q4_K(const BlockQ4K* x, float* y, int n);
void dequantize_row_q6_K(const BlockQ6K* x, float* y, int n);

float vec_dot_q4_K_q8_K_avx512(int nb, const BlockQ4K* x, const BlockQ8K* y);
float vec_dot_q6_K_q8_K_avx512(int nb, const BlockQ6K* x, const BlockQ8K* y);

void vec_dot_q4_K_q8_K_multi_avx512(int nb, const BlockQ4K* x, const BlockQ8K* const* ys, int m, float* out);
void vec_dot_q6_K_q8_K_multi_avx512(int nb, const BlockQ6K* x, const BlockQ8K* const* ys, int m, float* out);

struct CpuLayerMoeWeights {
    const uint8_t* gate_base = nullptr;
    const uint8_t* up_base = nullptr;
    const uint8_t* down_base = nullptr;
    GgmlType down_type = GgmlType::Q4_K;
    uint64_t gate_exp_stride = 0;
    uint64_t up_exp_stride = 0;
    uint64_t down_exp_stride = 0;
    uint64_t gate_row_bytes = 0;
    uint64_t up_row_bytes = 0;
    uint64_t down_row_bytes = 0;
    uint8_t gpu_mask[256] = {};
};

class CpuMoeExecutor {
public:
    CpuMoeExecutor() = default;
    ~CpuMoeExecutor();

    CpuMoeExecutor(const CpuMoeExecutor&) = delete;
    CpuMoeExecutor& operator=(const CpuMoeExecutor&) = delete;

    void init(int n_threads, int n_embd, int n_ff_exp, int n_expert_used, int max_batch);
    void shutdown();

    void compute_moe(const CpuLayerMoeWeights& w,
                     const float* x_batch,
                     const int32_t* topk_ids,
                     const float* topk_weights,
                     int n_tokens,
                     float* out_batch);

    void compute_moe_q8(const CpuLayerMoeWeights& w,
                        const BlockQ8K* x_q8_batch,
                        const int32_t* topk_ids,
                        const float* topk_weights,
                        int n_tokens,
                        float* out_batch);

    int num_threads() const { return n_threads_; }

private:
    static constexpr int MAX_MULTI = 8;

    struct ActiveExpert {
        int expert_id = 0;
        int count = 0;
        int offset = 0;
    };

    struct Job {
        const CpuLayerMoeWeights* w = nullptr;
        const BlockQ8K* x_q8_ptr = nullptr;
        int n_tokens = 0;
        int n_unique = 0;
        int phase = 0;
        float* out_batch = nullptr;
    };

    int n_threads_ = 12;
    int n_embd_ = 2048;
    int n_ff_exp_ = 512;
    int n_expert_used_ = 8;
    int max_batch_ = 64;

    std::vector<std::thread> workers_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> job_gen_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> next_task_{0};
    std::atomic<int> sleeping_{0};
    Job cur_job_;

    std::vector<BlockQ8K> x_q8_;
    std::vector<ActiveExpert> active_exps_;
    std::vector<int> exp_tok_indices_;
    std::vector<float> exp_tok_weights_;
    std::vector<float> inter_fp32_;
    std::vector<BlockQ8K> inter_q8_;
    int exp_bucket_head_[256];
    std::vector<int> exp_bucket_next_;
    std::vector<int> exp_bucket_tok_;
    std::vector<float> exp_bucket_w_;

    void worker_loop(int tid);
    void run_phase_work(int tid);
    void dispatch_phase(int phase);
    void execute_active(const CpuLayerMoeWeights& w,
                        const BlockQ8K* x_q8_ptr,
                        const int32_t* topk_ids,
                        const float* topk_weights,
                        int n_tokens,
                        float* out_batch);
};
