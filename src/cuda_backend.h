#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;

struct GpuQ8K {
    int8_t qs[256];
    int16_t bsums[16];
    float d;
    uint32_t pad[3];
};
static_assert(sizeof(GpuQ8K) == 304, "GpuQ8K size mismatch");

class CudaBackend {
public:
    CudaBackend() = default;
    ~CudaBackend();

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    bool init(const std::string& cache_dir = ".");
    void shutdown();

    void query_mem_info(size_t& free_bytes, size_t& total_bytes) const;
    bool query_physical_vram(size_t& free_bytes, size_t& total_bytes) const;
    int sm_major() const { return sm_major_; }
    int sm_minor() const { return sm_minor_; }
    const std::string& device_name() const { return dev_name_; }

    CUdeviceptr alloc(size_t bytes);
    void free(CUdeviceptr ptr);
    CUdeviceptr upload(const void* host_data, size_t bytes);

    bool alloc_pinned_mapped(void** host_ptr, CUdeviceptr* dev_ptr, size_t bytes);
    void free_pinned(void* host_ptr);

    void memset_zero(CUdeviceptr dst, size_t bytes, CUstream s = nullptr);
    void memcpy_htod(CUdeviceptr dst, const void* src, size_t bytes);
    void memcpy_htod_async(CUdeviceptr dst, const void* src, size_t bytes, CUstream s = nullptr);
    void memcpy_dtoh(void* dst, CUdeviceptr src, size_t bytes);
    void memcpy_dtoh_async(void* dst, CUdeviceptr src, size_t bytes, CUstream s = nullptr);
    void memcpy_dtod_async(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream s = nullptr);

    void flush_stream(CUstream s = nullptr);
    void sync_stream(CUstream s = nullptr);
    void bind_context();
    CUstream default_stream() const { return stream_; }

    CUfunction get_kernel(const char* name) const;
    int get_kernel_num_regs(CUfunction fn) const;
    CUevent create_event();
    void destroy_event(CUevent ev);
    void record_event(CUevent ev, CUstream s = nullptr);
    float elapsed_ms(CUevent start, CUevent end) const;
    void launch(CUfunction fn,
                uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t smem_bytes, CUstream s, void** args);

private:
    void* nvcuda_dll_ = nullptr;
    void* nvrtc_dll_ = nullptr;
    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    CUstream stream_ = nullptr;
    int dev_ = 0;
    int sm_major_ = 8;
    int sm_minor_ = 6;
    std::string dev_name_;
    std::unordered_map<std::string, CUfunction> kernels_;

    bool compile_or_load_kernels(const std::string& cache_dir);
};
