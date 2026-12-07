#pragma once

#include "gguf_loader.h"
#include <cstdint>
#include <vector>

class PleCache {
public:
    PleCache() = default;
    ~PleCache();

    PleCache(const PleCache&) = delete;
    PleCache& operator=(const PleCache&) = delete;

    bool init(const GgufModel& model, size_t cache_slots_pow2 = 19);
    void close();

    void prefetch_async(const int32_t* tokens, int n_tokens,
                        const int32_t* prev_tokens, int n_prev_avail);
    void collect(float* out_2048_x_n);

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    static constexpr size_t ROW_BYTES = 88;
    static constexpr size_t SECTOR_BYTES = 4096;
    static constexpr size_t IO_BUF_BYTES = 8192;
    static constexpr size_t MAX_ASYNC_IO = 256;

    struct CacheSlot {
        uint32_t row_id = 0xFFFFFFFFu;
        uint8_t raw[ROW_BYTES];
    };

    struct PendingIo {
        uint32_t row_id = 0;
        uint32_t offset_in_buf = 0;
        bool active = false;
        void* ov_storage = nullptr;
        void* event_handle = nullptr;
        uint8_t* aligned_buf = nullptr;
    };

    void* file_handle_ = nullptr;
    uint64_t ple_file_offset_ = 0;
    uint64_t file_size_ = 0;
    ModelHParams hp_;

    std::vector<CacheSlot> cache_;
    size_t cache_mask_ = 0;

    uint8_t* io_arena_ = nullptr;
    std::vector<PendingIo> io_pool_;
    size_t io_used_ = 0;

    std::vector<uint32_t> batch_rows_;
    std::vector<uint32_t> overflow_rows_;
    int batch_n_tokens_ = 0;

    uint64_t hits_ = 0;
    uint64_t misses_ = 0;

    void flush_pending_io();
    void submit_row_read(uint32_t row_id);
    static void dequant_q5_0_row(const uint8_t* src, float* dst);
};
