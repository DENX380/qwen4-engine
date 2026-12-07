#include "cuda_backend.h"
#include "cuda_kernels_src.h"

#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

using CUresult = int;
using nvrtcResult = int;
using nvrtcProgram = void*;

constexpr unsigned int CU_MEMHOSTALLOC_DEVICEMAP = 0x02;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct CudaApi {
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(int*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, int) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, int) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemHostGetDevicePointer_v2)(CUdeviceptr*, void*, unsigned int) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamQuery)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuFuncGetAttribute)(int*, int, CUfunction) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
};

struct NvrtcApi {
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
};

CudaApi g_cu;
NvrtcApi g_nvrtc;

template <typename Fn>
bool load_sym(HMODULE dll, const char* name, Fn& fn) {
    fn = reinterpret_cast<Fn>(GetProcAddress(dll, name));
    return fn != nullptr;
}

uint64_t fnv1a_hash(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

void cu_check(CUresult rc, const char* where) {
    if (rc != 0) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "CUDA error %d at %s", rc, where);
        throw std::runtime_error(buf);
    }
}

HMODULE load_nvrtc_dll() {
    char user_profile[MAX_PATH] = {};
    GetEnvironmentVariableA("USERPROFILE", user_profile, MAX_PATH);
    std::string up(user_profile);

    struct Candidate {
        std::string dir;
        std::string dll;
    };
    std::vector<Candidate> cands = {
        {up + "\\AppData\\Local\\Programs\\Ollama\\lib\\ollama\\cuda_v13", "nvrtc64_130_0.dll"},
        {up + "\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\torch\\lib", "nvrtc64_120_0.dll"},
        {"", "nvrtc64_130_0.dll"},
        {"", "nvrtc64_120_0.dll"},
    };
    for (const auto& c : cands) {
        if (!c.dir.empty()) {
            SetDllDirectoryA(c.dir.c_str());
            std::string full = c.dir + "\\" + c.dll;
            HMODULE m = LoadLibraryA(full.c_str());
            if (m) return m;
        } else {
            HMODULE m = LoadLibraryA(c.dll.c_str());
            if (m) return m;
        }
    }
    return nullptr;
}

}

CudaBackend::~CudaBackend() {
    shutdown();
}

bool CudaBackend::init(const std::string& cache_dir) {
    shutdown();
    HMODULE cu = LoadLibraryA("nvcuda.dll");
    if (!cu) {
        std::fprintf(stderr, "Failed to load nvcuda.dll\n");
        return false;
    }
    nvcuda_dll_ = cu;

    bool ok = true;
    ok &= load_sym(cu, "cuInit", g_cu.cuInit);
    ok &= load_sym(cu, "cuDeviceGet", g_cu.cuDeviceGet);
    ok &= load_sym(cu, "cuDeviceGetName", g_cu.cuDeviceGetName);
    ok &= load_sym(cu, "cuDeviceGetAttribute", g_cu.cuDeviceGetAttribute);
    ok &= load_sym(cu, "cuCtxCreate_v2", g_cu.cuCtxCreate_v2);
    ok &= load_sym(cu, "cuCtxDestroy_v2", g_cu.cuCtxDestroy_v2);
    ok &= load_sym(cu, "cuCtxSetCurrent", g_cu.cuCtxSetCurrent);
    ok &= load_sym(cu, "cuMemGetInfo_v2", g_cu.cuMemGetInfo_v2);
    ok &= load_sym(cu, "cuMemAlloc_v2", g_cu.cuMemAlloc_v2);
    ok &= load_sym(cu, "cuMemFree_v2", g_cu.cuMemFree_v2);
    ok &= load_sym(cu, "cuMemHostAlloc", g_cu.cuMemHostAlloc);
    ok &= load_sym(cu, "cuMemFreeHost", g_cu.cuMemFreeHost);
    ok &= load_sym(cu, "cuMemHostGetDevicePointer_v2", g_cu.cuMemHostGetDevicePointer_v2);
    ok &= load_sym(cu, "cuMemsetD8Async", g_cu.cuMemsetD8Async);
    ok &= load_sym(cu, "cuMemcpyHtoD_v2", g_cu.cuMemcpyHtoD_v2);
    ok &= load_sym(cu, "cuMemcpyHtoDAsync_v2", g_cu.cuMemcpyHtoDAsync_v2);
    ok &= load_sym(cu, "cuMemcpyDtoH_v2", g_cu.cuMemcpyDtoH_v2);
    ok &= load_sym(cu, "cuMemcpyDtoHAsync_v2", g_cu.cuMemcpyDtoHAsync_v2);
    ok &= load_sym(cu, "cuMemcpyDtoDAsync_v2", g_cu.cuMemcpyDtoDAsync_v2);
    ok &= load_sym(cu, "cuStreamCreate", g_cu.cuStreamCreate);
    ok &= load_sym(cu, "cuStreamDestroy_v2", g_cu.cuStreamDestroy_v2);
    ok &= load_sym(cu, "cuStreamQuery", g_cu.cuStreamQuery);
    ok &= load_sym(cu, "cuStreamSynchronize", g_cu.cuStreamSynchronize);
    ok &= load_sym(cu, "cuModuleLoadData", g_cu.cuModuleLoadData);
    ok &= load_sym(cu, "cuModuleUnload", g_cu.cuModuleUnload);
    ok &= load_sym(cu, "cuModuleGetFunction", g_cu.cuModuleGetFunction);
    ok &= load_sym(cu, "cuFuncGetAttribute", g_cu.cuFuncGetAttribute);
    ok &= load_sym(cu, "cuEventCreate", g_cu.cuEventCreate);
    ok &= load_sym(cu, "cuEventDestroy_v2", g_cu.cuEventDestroy_v2);
    ok &= load_sym(cu, "cuEventRecord", g_cu.cuEventRecord);
    ok &= load_sym(cu, "cuEventElapsedTime", g_cu.cuEventElapsedTime);
    ok &= load_sym(cu, "cuLaunchKernel", g_cu.cuLaunchKernel);
    if (!ok) {
        std::fprintf(stderr, "Missing CUDA driver API symbol\n");
        return false;
    }

    cu_check(g_cu.cuInit(0), "cuInit");
    cu_check(g_cu.cuDeviceGet(&dev_, 0), "cuDeviceGet");
    char name_buf[256] = {};
    g_cu.cuDeviceGetName(name_buf, sizeof(name_buf), dev_);
    dev_name_ = name_buf;
    g_cu.cuDeviceGetAttribute(&sm_major_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev_);
    g_cu.cuDeviceGetAttribute(&sm_minor_, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev_);

    cu_check(g_cu.cuCtxCreate_v2(&ctx_, 0, dev_), "cuCtxCreate_v2");
    cu_check(g_cu.cuStreamCreate(&stream_, 0), "cuStreamCreate");

    if (!compile_or_load_kernels(cache_dir)) {
        return false;
    }
    return true;
}

bool CudaBackend::compile_or_load_kernels(const std::string& cache_dir) {
    std::string full_src;
    full_src.reserve(40000);
    full_src += kCudaKernelsPart1;
    full_src += kCudaKernelsPart2;
    full_src += kCudaKernelsPart3;
    full_src += kCudaKernelsPart4;
    full_src += kCudaKernelsPart5;

    uint64_t h = fnv1a_hash(full_src);
    char fname[1024];
    std::snprintf(fname, sizeof(fname), "%s\\qwen4_sm%d%d_%016llx.cubin",
                  cache_dir.c_str(), sm_major_, sm_minor_, static_cast<unsigned long long>(h));

    std::vector<char> bin;
    {
        std::ifstream f(fname, std::ios::binary | std::ios::ate);
        if (f) {
            std::streamsize sz = f.tellg();
            if (sz > 64) {
                f.seekg(0, std::ios::beg);
                bin.resize(static_cast<size_t>(sz));
                f.read(bin.data(), sz);
            }
        }
    }

    if (bin.empty()) {
        HMODULE rtc = load_nvrtc_dll();
        if (!rtc) {
            std::fprintf(stderr, "Failed to load NVRTC DLL\n");
            return false;
        }
        nvrtc_dll_ = rtc;
        load_sym(rtc, "nvrtcCreateProgram", g_nvrtc.nvrtcCreateProgram);
        load_sym(rtc, "nvrtcCompileProgram", g_nvrtc.nvrtcCompileProgram);
        load_sym(rtc, "nvrtcDestroyProgram", g_nvrtc.nvrtcDestroyProgram);
        load_sym(rtc, "nvrtcGetCUBINSize", g_nvrtc.nvrtcGetCUBINSize);
        load_sym(rtc, "nvrtcGetCUBIN", g_nvrtc.nvrtcGetCUBIN);
        load_sym(rtc, "nvrtcGetPTXSize", g_nvrtc.nvrtcGetPTXSize);
        load_sym(rtc, "nvrtcGetPTX", g_nvrtc.nvrtcGetPTX);
        load_sym(rtc, "nvrtcGetProgramLogSize", g_nvrtc.nvrtcGetProgramLogSize);
        load_sym(rtc, "nvrtcGetProgramLog", g_nvrtc.nvrtcGetProgramLog);

        nvrtcProgram prog = nullptr;
        if (g_nvrtc.nvrtcCreateProgram(&prog, full_src.c_str(), "qwen4_kernels.cu", 0, nullptr, nullptr) != 0) {
            return false;
        }
        char arch_opt[64];
        std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=sm_%d%d", sm_major_, sm_minor_);
        const char* opts[] = {arch_opt, "--use_fast_math"};
        int rc = g_nvrtc.nvrtcCompileProgram(prog, 2, opts);
        size_t log_sz = 0;
        g_nvrtc.nvrtcGetProgramLogSize(prog, &log_sz);
        if (log_sz > 1) {
            std::string log(log_sz, '\0');
            g_nvrtc.nvrtcGetProgramLog(prog, log.data());
            if (rc != 0) {
                std::fprintf(stderr, "NVRTC compile failed (rc=%d):\n%s\n", rc, log.c_str());
                g_nvrtc.nvrtcDestroyProgram(&prog);
                return false;
            }
        }
        if (rc != 0) {
            g_nvrtc.nvrtcDestroyProgram(&prog);
            return false;
        }

        size_t cubin_sz = 0;
        if (g_nvrtc.nvrtcGetCUBINSize && g_nvrtc.nvrtcGetCUBINSize(prog, &cubin_sz) == 0 && cubin_sz > 0) {
            bin.resize(cubin_sz);
            g_nvrtc.nvrtcGetCUBIN(prog, bin.data());
        } else {
            size_t ptx_sz = 0;
            g_nvrtc.nvrtcGetPTXSize(prog, &ptx_sz);
            bin.resize(ptx_sz);
            g_nvrtc.nvrtcGetPTX(prog, bin.data());
        }
        g_nvrtc.nvrtcDestroyProgram(&prog);

        std::ofstream out(fname, std::ios::binary);
        if (out) out.write(bin.data(), static_cast<std::streamsize>(bin.size()));
    }

    cu_check(g_cu.cuModuleLoadData(&mod_, bin.data()), "cuModuleLoadData");

    static const char* kNames[] = {
        "gpu_wait_cpu_kernel",
        "quantize_q8k_kernel",
        "matvec_q4k_q8k_kernel",
        "matvec_q4k_b1_kernel",
        "matvec_q4k_b2_kernel",
        "matvec_q4k_b2_k64_kernel",
        "matvec_q6k_q8k_kernel",
        "matvec_q6k_b1_kernel",
        "matvec_q6k_b1_indexed_kernel",
        "matvec_q6k_b2_kernel",
        "matvec_q6k_b2_k64_kernel",
        "matvec_f16_f32_kernel",
        "matvec_bf16_f32_kernel",
        "matvec_f32_f32_kernel",
        "hc_init_repeat_kernel",
        "hc_grouped_rmsnorm_kernel",
        "silu_prefix_quant_kernel",
        "hc_gate_mean_quant_kernel",
        "hc_combine_kernel",
        "hc_combine_rmsnorm_quant_kernel",
        "hc_combine_rmsnorm_quant_pcie_kernel",
        "hc_silu_up_gate_mean_kernel",
        "ple_gate_norm_kernel",
        "ple_dilated_conv_add_kernel",
        "ple_conv_rollback_kernel",
        "gdn_conv_silu_kernel",
        "gdn_conv_rollback_kernel",
        "gdn_l2_norm_qk_kernel",
        "gdn_delta_recurrence_kernel",
        "gdn_rollback_replay_kernel",
        "attn_q_norm_rope_split_kernel",
        "attn_k_norm_rope_store_kv_kernel",
        "qsa_store_idx_k_and_pool_kernel",
        "qsa_score_pools_kernel",
        "qsa_select_topk_pools_kernel",
        "gqa_attn_gated_kernel",
        "moe_router_topk_signal_kernel",
        "moe_router_signal_only_kernel",
        "gpu_moe_gu_b2_kernel",
        "gpu_moe_dn_b2_q4k_kernel",
        "gpu_moe_dn_b2_q6k_kernel",
        "gpu_moe_shexp_gate_up_silu_kernel",
        "gpu_moe_quant_active_kernel",
        "gpu_moe_shexp_down_kernel",
        "mtp_fuse_eh_kernel",
        "argmax_f32_p1_kernel",
        "argmax_f32_p2_kernel",
        "argmax_f32_kernel"
    };

    kernels_.clear();
    for (const char* name : kNames) {
        CUfunction fn = nullptr;
        cu_check(g_cu.cuModuleGetFunction(&fn, mod_, name), name);
        kernels_.emplace(name, fn);
    }
    return true;
}

void CudaBackend::shutdown() {
    kernels_.clear();
    if (mod_) { g_cu.cuModuleUnload(mod_); mod_ = nullptr; }
    if (stream_) { g_cu.cuStreamDestroy_v2(stream_); stream_ = nullptr; }
    if (ctx_) { g_cu.cuCtxDestroy_v2(ctx_); ctx_ = nullptr; }
    if (nvrtc_dll_) { FreeLibrary(static_cast<HMODULE>(nvrtc_dll_)); nvrtc_dll_ = nullptr; }
    if (nvcuda_dll_) { FreeLibrary(static_cast<HMODULE>(nvcuda_dll_)); nvcuda_dll_ = nullptr; }
}

void CudaBackend::query_mem_info(size_t& free_bytes, size_t& total_bytes) const {
    cu_check(g_cu.cuMemGetInfo_v2(&free_bytes, &total_bytes), "cuMemGetInfo_v2");
}

bool CudaBackend::query_physical_vram(size_t& free_bytes, size_t& total_bytes) const {
    struct NvmlMemory {
        uint64_t total;
        uint64_t free;
        uint64_t used;
    };
    using InitFn = int (*)();
    using ShutFn = int (*)();
    using HandleFn = int (*)(unsigned int, void**);
    using MemFn = int (*)(void*, NvmlMemory*);

    HMODULE nvml = LoadLibraryA("nvml.dll");
    if (!nvml) return false;
    auto fn_init = reinterpret_cast<InitFn>(GetProcAddress(nvml, "nvmlInit_v2"));
    auto fn_shut = reinterpret_cast<ShutFn>(GetProcAddress(nvml, "nvmlShutdown"));
    auto fn_hdl  = reinterpret_cast<HandleFn>(GetProcAddress(nvml, "nvmlDeviceGetHandleByIndex_v2"));
    auto fn_mem  = reinterpret_cast<MemFn>(GetProcAddress(nvml, "nvmlDeviceGetMemoryInfo"));
    bool ok = false;
    if (fn_init && fn_hdl && fn_mem && fn_init() == 0) {
        void* dev = nullptr;
        NvmlMemory mem{};
        if (fn_hdl(static_cast<unsigned int>(dev_), &dev) == 0 && fn_mem(dev, &mem) == 0) {
            free_bytes = static_cast<size_t>(mem.free);
            total_bytes = static_cast<size_t>(mem.total);
            ok = true;
        }
        if (fn_shut) fn_shut();
    }
    FreeLibrary(nvml);
    return ok;
}

CUdeviceptr CudaBackend::alloc(size_t bytes) {
    CUdeviceptr p = 0;
    cu_check(g_cu.cuMemAlloc_v2(&p, bytes ? bytes : 16), "cuMemAlloc_v2");
    return p;
}

void CudaBackend::free(CUdeviceptr ptr) {
    if (ptr) g_cu.cuMemFree_v2(ptr);
}

CUdeviceptr CudaBackend::upload(const void* host_data, size_t bytes) {
    CUdeviceptr p = alloc(bytes);
    if (bytes > 0) memcpy_htod(p, host_data, bytes);
    return p;
}

bool CudaBackend::alloc_pinned_mapped(void** host_ptr, CUdeviceptr* dev_ptr, size_t bytes) {
    if (g_cu.cuMemHostAlloc(host_ptr, bytes, CU_MEMHOSTALLOC_DEVICEMAP) != 0) return false;
    if (g_cu.cuMemHostGetDevicePointer_v2(dev_ptr, *host_ptr, 0) != 0) {
        g_cu.cuMemFreeHost(*host_ptr);
        *host_ptr = nullptr;
        return false;
    }
    return true;
}

void CudaBackend::free_pinned(void* host_ptr) {
    if (host_ptr) g_cu.cuMemFreeHost(host_ptr);
}

void CudaBackend::memset_zero(CUdeviceptr dst, size_t bytes, CUstream s) {
    cu_check(g_cu.cuMemsetD8Async(dst, 0, bytes, s ? s : stream_), "cuMemsetD8Async");
}

void CudaBackend::memcpy_htod(CUdeviceptr dst, const void* src, size_t bytes) {
    cu_check(g_cu.cuMemcpyHtoD_v2(dst, src, bytes), "cuMemcpyHtoD_v2");
}

void CudaBackend::memcpy_htod_async(CUdeviceptr dst, const void* src, size_t bytes, CUstream s) {
    cu_check(g_cu.cuMemcpyHtoDAsync_v2(dst, src, bytes, s ? s : stream_), "cuMemcpyHtoDAsync_v2");
}

void CudaBackend::memcpy_dtoh(void* dst, CUdeviceptr src, size_t bytes) {
    cu_check(g_cu.cuMemcpyDtoH_v2(dst, src, bytes), "cuMemcpyDtoH_v2");
}

void CudaBackend::memcpy_dtoh_async(void* dst, CUdeviceptr src, size_t bytes, CUstream s) {
    cu_check(g_cu.cuMemcpyDtoHAsync_v2(dst, src, bytes, s ? s : stream_), "cuMemcpyDtoHAsync_v2");
}

void CudaBackend::memcpy_dtod_async(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream s) {
    cu_check(g_cu.cuMemcpyDtoDAsync_v2(dst, src, bytes, s ? s : stream_), "cuMemcpyDtoDAsync_v2");
}

void CudaBackend::flush_stream(CUstream s) {
    g_cu.cuStreamQuery(s ? s : stream_);
}

void CudaBackend::sync_stream(CUstream s) {
    cu_check(g_cu.cuStreamSynchronize(s ? s : stream_), "cuStreamSynchronize");
}

void CudaBackend::bind_context() {
    if (ctx_ && g_cu.cuCtxSetCurrent) {
        cu_check(g_cu.cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
    }
}

CUfunction CudaBackend::get_kernel(const char* name) const {
    auto it = kernels_.find(name);
    if (it == kernels_.end()) throw std::runtime_error(std::string("Missing kernel: ") + name);
    return it->second;
}

int CudaBackend::get_kernel_num_regs(CUfunction fn) const {
    int regs = 0;
    if (g_cu.cuFuncGetAttribute) g_cu.cuFuncGetAttribute(&regs, 4, fn);
    return regs;
}

CUevent CudaBackend::create_event() {
    CUevent ev = nullptr;
    cu_check(g_cu.cuEventCreate(&ev, 0), "cuEventCreate");
    return ev;
}

void CudaBackend::destroy_event(CUevent ev) {
    if (ev && g_cu.cuEventDestroy_v2) g_cu.cuEventDestroy_v2(ev);
}

void CudaBackend::record_event(CUevent ev, CUstream s) {
    cu_check(g_cu.cuEventRecord(ev, s ? s : stream_), "cuEventRecord");
}

float CudaBackend::elapsed_ms(CUevent start, CUevent end) const {
    float ms = 0.0f;
    cu_check(g_cu.cuEventElapsedTime(&ms, start, end), "cuEventElapsedTime");
    return ms;
}

void CudaBackend::launch(CUfunction fn,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t bx, uint32_t by, uint32_t bz,
                         uint32_t smem_bytes, CUstream s, void** args) {
    cu_check(g_cu.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes,
                                 s ? s : stream_, args, nullptr), "cuLaunchKernel");
}
