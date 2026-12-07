#include "ple_cache.h"

#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <immintrin.h>

namespace {

inline float fp16_to_fp32_scalar(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

std::wstring utf8_to_wide_ple(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

inline size_t hash_row(uint32_t row_id, size_t mask) {
    return (static_cast<size_t>(row_id) * 2654435761ULL) & mask;
}

}

PleCache::~PleCache() {
    close();
}

void PleCache::close() {
    for (auto& io : io_pool_) {
        if (io.event_handle) {
            CloseHandle(static_cast<HANDLE>(io.event_handle));
            io.event_handle = nullptr;
        }
        if (io.ov_storage) {
            delete static_cast<OVERLAPPED*>(io.ov_storage);
            io.ov_storage = nullptr;
        }
    }
    io_pool_.clear();
    if (io_arena_) {
        VirtualFree(io_arena_, 0, MEM_RELEASE);
        io_arena_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    cache_.clear();
}

bool PleCache::init(const GgufModel& model, size_t cache_slots_pow2) {
    close();
    hp_ = model.hparams();
    file_size_ = model.file_size();
    const TensorInfo* ple_t = model.find_tensor("per_layer_token_embd.weight");
    if (!ple_t) return false;
    ple_file_offset_ = ple_t->file_offset;

    std::wstring wpath = utf8_to_wide_ple(model.file_path());
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
    }
    file_handle_ = h;

    size_t n_slots = 1ULL << cache_slots_pow2;
    cache_.resize(n_slots);
    cache_mask_ = n_slots - 1;

    io_arena_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, MAX_ASYNC_IO * IO_BUF_BYTES,
                                                   MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!io_arena_) {
        close();
        return false;
    }
    io_pool_.resize(MAX_ASYNC_IO);
    for (size_t i = 0; i < MAX_ASYNC_IO; ++i) {
        io_pool_[i].aligned_buf = io_arena_ + i * IO_BUF_BYTES;
        io_pool_[i].ov_storage = new OVERLAPPED();
        io_pool_[i].event_handle = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    return true;
}

void PleCache::submit_row_read(uint32_t row_id) {
    if (io_used_ >= MAX_ASYNC_IO) {
        flush_pending_io();
    }
    PendingIo& io = io_pool_[io_used_];
    uint64_t abs_off = ple_file_offset_ + static_cast<uint64_t>(row_id) * ROW_BYTES;
    uint64_t aligned_off = abs_off & ~(static_cast<uint64_t>(SECTOR_BYTES) - 1ULL);
    uint32_t delta = static_cast<uint32_t>(abs_off - aligned_off);
    DWORD read_len = (delta + ROW_BYTES > SECTOR_BYTES) ? static_cast<DWORD>(IO_BUF_BYTES) : static_cast<DWORD>(SECTOR_BYTES);
    if (aligned_off + read_len > file_size_) {
        uint64_t rem = file_size_ - aligned_off;
        read_len = static_cast<DWORD>(((rem + SECTOR_BYTES - 1ULL) / SECTOR_BYTES) * SECTOR_BYTES);
        if (read_len > IO_BUF_BYTES) read_len = static_cast<DWORD>(IO_BUF_BYTES);
    }

    OVERLAPPED* ov = static_cast<OVERLAPPED*>(io.ov_storage);
    std::memset(ov, 0, sizeof(OVERLAPPED));
    ResetEvent(static_cast<HANDLE>(io.event_handle));
    ov->Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
    ov->OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
    ov->hEvent = static_cast<HANDLE>(io.event_handle);

    io.row_id = row_id;
    io.offset_in_buf = delta;
    io.active = true;

    DWORD bytes_read = 0;
    BOOL ok = ReadFile(static_cast<HANDLE>(file_handle_), io.aligned_buf, read_len, &bytes_read, ov);
    if (!ok) {
        DWORD err = GetLastError();
        if (err == ERROR_IO_PENDING) {
            ++io_used_;
            return;
        }
        io.active = false;
        return;
    }
    CacheSlot& slot = cache_[hash_row(row_id, cache_mask_)];
    slot.row_id = row_id;
    std::memcpy(slot.raw, io.aligned_buf + delta, ROW_BYTES);
    io.active = false;
}

void PleCache::flush_pending_io() {
    for (size_t i = 0; i < io_used_; ++i) {
        PendingIo& io = io_pool_[i];
        if (!io.active) continue;
        OVERLAPPED* ov = static_cast<OVERLAPPED*>(io.ov_storage);
        DWORD got = 0;
        GetOverlappedResult(static_cast<HANDLE>(file_handle_), ov, &got, TRUE);
        CacheSlot& slot = cache_[hash_row(io.row_id, cache_mask_)];
        slot.row_id = io.row_id;
        std::memcpy(slot.raw, io.aligned_buf + io.offset_in_buf, ROW_BYTES);
        io.active = false;
    }
    io_used_ = 0;
}

void PleCache::prefetch_async(const int32_t* tokens, int n_tokens,
                              const int32_t* prev_tokens, int n_prev_avail) {
    batch_n_tokens_ = n_tokens;
    const uint32_t n_gram = hp_.ple_ngram_size;
    const uint32_t n_heads = hp_.ple_n_heads;
    const uint32_t per_gram = hp_.ple_heads_per_ngram;
    const int32_t eos = hp_.ple_eos_token_id;

    batch_rows_.resize(static_cast<size_t>(n_tokens) * n_heads);
    overflow_rows_.clear();
    io_used_ = 0;

    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (uint32_t s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                int idx = i - static_cast<int>(s);
                if (idx >= 0) {
                    t = tokens[idx];
                } else {
                    int pidx = n_prev_avail + idx;
                    if (pidx >= 0 && pidx < n_prev_avail) {
                        t = prev_tokens[pidx];
                    }
                }
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (uint32_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.ple_layer_multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.ple_layer_multipliers[j];
            }
            uint32_t base = (n - 2) * per_gram;
            for (uint32_t g = 0; g < per_gram; ++g) {
                uint32_t h_i = base + g;
                uint32_t row = static_cast<uint32_t>(mixed % hp_.ple_head_vocab_sizes[h_i] + hp_.ple_head_offsets[h_i]);
                batch_rows_[static_cast<size_t>(i) * n_heads + h_i] = row;
                CacheSlot& slot = cache_[hash_row(row, cache_mask_)];
                if (slot.row_id == row) {
                    ++hits_;
                } else {
                    ++misses_;
                    if (io_used_ < MAX_ASYNC_IO) {
                        submit_row_read(row);
                    } else {
                        overflow_rows_.push_back(row);
                    }
                }
            }
        }
    }
}

void PleCache::dequant_q5_0_row(const uint8_t* src, float* dst) {
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = src + b * 22;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        float d = fp16_to_fp32_scalar(d_bits);
        uint32_t qh;
        std::memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        float* out = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            uint32_t xh_0 = ((qh >> j) << 4) & 0x10u;
            uint32_t xh_1 = (qh >> (j + 12)) & 0x10u;
            int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0) - 16;
            int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh_1) - 16;
            out[j]      = static_cast<float>(x0) * d;
            out[j + 16] = static_cast<float>(x1) * d;
        }
    }
}

void PleCache::collect(float* out_2048_x_n) {
    flush_pending_io();
    if (!overflow_rows_.empty()) {
        for (uint32_t row : overflow_rows_) {
            if (cache_[hash_row(row, cache_mask_)].row_id != row) {
                submit_row_read(row);
            }
        }
        flush_pending_io();
        overflow_rows_.clear();
    }

    const uint32_t n_heads = hp_.ple_n_heads;
    const uint32_t head_dim = hp_.ple_head_dim;
    for (int i = 0; i < batch_n_tokens_; ++i) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            uint32_t row = batch_rows_[static_cast<size_t>(i) * n_heads + h];
            CacheSlot& slot = cache_[hash_row(row, cache_mask_)];
            if (slot.row_id != row) {
                submit_row_read(row);
                flush_pending_io();
            }
            dequant_q5_0_row(slot.raw, out_2048_x_n + (static_cast<size_t>(i) * n_heads + h) * head_dim);
        }
    }
}
