#include "gguf_loader.h"

#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

uint64_t ggml_type_nbytes(GgmlType t, uint64_t nel) {
    switch (t) {
        case GgmlType::F32:  return nel * 4ULL;
        case GgmlType::F16:  return nel * 2ULL;
        case GgmlType::BF16: return nel * 2ULL;
        case GgmlType::Q4_0: return (nel / 32ULL) * 18ULL;
        case GgmlType::Q4_1: return (nel / 32ULL) * 20ULL;
        case GgmlType::Q5_0: return (nel / 32ULL) * 22ULL;
        case GgmlType::Q5_1: return (nel / 32ULL) * 24ULL;
        case GgmlType::Q8_0: return (nel / 32ULL) * 34ULL;
        case GgmlType::Q8_1: return (nel / 32ULL) * 36ULL;
        case GgmlType::Q2_K: return (nel / 256ULL) * 84ULL;
        case GgmlType::Q3_K: return (nel / 256ULL) * 110ULL;
        case GgmlType::Q4_K: return (nel / 256ULL) * 144ULL;
        case GgmlType::Q5_K: return (nel / 256ULL) * 176ULL;
        case GgmlType::Q6_K: return (nel / 256ULL) * 210ULL;
        case GgmlType::Q8_K: return (nel / 256ULL) * 292ULL;
        default: throw std::runtime_error("Unsupported GGML type");
    }
}

namespace {

struct BufferedFileReader {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::vector<uint8_t> buf;
    size_t pos = 0;
    size_t len = 0;
    uint64_t file_pos = 0;

    explicit BufferedFileReader(HANDLE handle) : h(handle), buf(4 * 1024 * 1024) {}

    void refill() {
        DWORD got = 0;
        if (!ReadFile(h, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) || got == 0) {
            throw std::runtime_error("Unexpected EOF reading GGUF");
        }
        pos = 0;
        len = got;
    }

    void read_bytes(void* dst, size_t n) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos == len) refill();
            size_t take = std::min(n, len - pos);
            std::memcpy(out, buf.data() + pos, take);
            pos += take;
            file_pos += take;
            out += take;
            n -= take;
        }
    }

    void skip(uint64_t n) {
        if (n <= len - pos) {
            pos += static_cast<size_t>(n);
            file_pos += n;
            return;
        }
        file_pos += n;
        LARGE_INTEGER li;
        li.QuadPart = static_cast<LONGLONG>(file_pos);
        SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
        pos = 0;
        len = 0;
    }

    template <typename T>
    T read_pod() {
        T v;
        read_bytes(&v, sizeof(T));
        return v;
    }

    std::string read_str() {
        uint64_t n = read_pod<uint64_t>();
        std::string s(static_cast<size_t>(n), '\0');
        if (n > 0) read_bytes(s.data(), static_cast<size_t>(n));
        return s;
    }

    void skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: skip(1); break;
            case 2: case 3: skip(2); break;
            case 4: case 5: case 6: skip(4); break;
            case 10: case 11: case 12: skip(8); break;
            case 8: {
                uint64_t n = read_pod<uint64_t>();
                skip(n);
                break;
            }
            case 9: {
                uint32_t et = read_pod<uint32_t>();
                uint64_t cnt = read_pod<uint64_t>();
                if (et == 8) {
                    for (uint64_t i = 0; i < cnt; ++i) {
                        uint64_t n = read_pod<uint64_t>();
                        skip(n);
                    }
                } else {
                    static const uint64_t sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                    skip(cnt * sz[et]);
                }
                break;
            }
            default: throw std::runtime_error("Unknown GGUF value type");
        }
    }

    uint64_t read_u64_any(uint32_t vt) {
        switch (vt) {
            case 0: case 7: return read_pod<uint8_t>();
            case 1: return static_cast<uint64_t>(read_pod<int8_t>());
            case 2: return read_pod<uint16_t>();
            case 3: return static_cast<uint64_t>(read_pod<int16_t>());
            case 4: return read_pod<uint32_t>();
            case 5: return static_cast<uint64_t>(read_pod<int32_t>());
            case 10: return read_pod<uint64_t>();
            case 11: return static_cast<uint64_t>(read_pod<int64_t>());
            default: skip_value(vt); return 0;
        }
    }

    float read_f32_any(uint32_t vt) {
        if (vt == 6) return read_pod<float>();
        if (vt == 12) return static_cast<float>(read_pod<double>());
        return static_cast<float>(read_u64_any(vt));
    }
};

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

}

GgufModel::~GgufModel() {
    close();
}

void GgufModel::release_head_view() {
    if (head_view_base_) {
        for (auto& kv : tensors_) {
            if (kv.second.file_offset >= head_view_offset_ &&
                kv.second.file_offset < head_view_offset_ + head_view_size_) {
                kv.second.data = nullptr;
            }
        }
        UnmapViewOfFile(head_view_base_);
        head_view_base_ = nullptr;
        head_view_size_ = 0;
    }
}

void GgufModel::close() {
    release_head_view();
    if (body_view_base_) {
        UnmapViewOfFile(body_view_base_);
        body_view_base_ = nullptr;
        body_view_size_ = 0;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    tensors_.clear();
}

bool GgufModel::open(const std::string& path) {
    close();
    path_ = path;

    std::wstring wpath = utf8_to_wide(path);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "Failed to open GGUF: %s (err=%lu)\n", path.c_str(), GetLastError());
        return false;
    }
    file_handle_ = h;

    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(h, &fsz)) {
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(fsz.QuadPart);

    BufferedFileReader rd(h);
    char magic[4];
    rd.read_bytes(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Invalid GGUF magic\n");
        close();
        return false;
    }
    uint32_t version = rd.read_pod<uint32_t>();
    (void)version;
    uint64_t n_tensors = rd.read_pod<uint64_t>();
    uint64_t n_kv = rd.read_pod<uint64_t>();
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = rd.read_str();
        uint32_t vt = rd.read_pod<uint32_t>();

        if (key == "general.alignment") alignment = rd.read_u64_any(vt);
        else if (key == "qwen4exp.block_count") hp_.n_layer_all = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.nextn_predict_layers") hp_.n_layer_nextn = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.context_length") hp_.context_length = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.embedding_length") hp_.n_embd = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.head_count") hp_.n_head = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.head_count_kv") hp_.n_head_kv = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.key_length") hp_.head_dim = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.rope.dimension_count") hp_.rope_dim = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.rope.freq_base") hp_.rope_freq_base = rd.read_f32_any(vt);
        else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") hp_.rms_eps = rd.read_f32_any(vt);
        else if (key == "qwen4exp.expert_count") hp_.n_expert = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.expert_used_count") hp_.n_expert_used = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.expert_feed_forward_length") hp_.n_ff_exp = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.expert_shared_feed_forward_length") hp_.n_ff_shexp = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ssm.conv_kernel") hp_.ssm_conv_kernel = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ssm.state_size") hp_.ssm_state_size = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ssm.group_count") hp_.ssm_group_count = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ssm.time_step_rank") hp_.ssm_time_step_rank = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ssm.inner_size") hp_.ssm_inner_size = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.hyper_connection.count") hp_.hc_count = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.hyper_connection.low_rank") hp_.hc_low_rank = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.indexer.head_count") hp_.indexer_n_head = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.indexer.key_length") hp_.indexer_head_size = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.attention.indexer.top_k") hp_.indexer_top_k = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ple.ngram_size") hp_.ple_ngram_size = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ple.heads_per_ngram") hp_.ple_heads_per_ngram = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ple.conv_kernel") hp_.ple_conv_kernel = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ple.eos_token_id") hp_.ple_eos_token_id = static_cast<int32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.ple.image_token_id") hp_.ple_image_token_id = static_cast<int32_t>(rd.read_u64_any(vt));
        else if (key == "qwen4exp.embedding_length_per_layer_input") hp_.ple_head_dim = static_cast<uint32_t>(rd.read_u64_any(vt));
        else if (key == "tokenizer.ggml.eos_token_id") {
            hp_.eos_token_id = static_cast<int32_t>(rd.read_u64_any(vt));
            tok_.eos_token_id = hp_.eos_token_id;
        } else if (key == "tokenizer.ggml.padding_token_id") {
            hp_.pad_token_id = static_cast<int32_t>(rd.read_u64_any(vt));
            tok_.pad_token_id = hp_.pad_token_id;
        } else if (key == "qwen4exp.attention.recurrent_layers" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            hp_.is_recurrent.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) hp_.is_recurrent[j] = (rd.read_u64_any(et) != 0);
        } else if (key == "qwen4exp.attention.compress_ratios" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            hp_.compress_ratios.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                uint32_t r = static_cast<uint32_t>(rd.read_u64_any(et));
                hp_.compress_ratios[j] = r;
                if (r > 0) hp_.indexer_kpool = r;
            }
        } else if (key == "qwen4exp.ple.layers" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) hp_.ple_layer = static_cast<uint32_t>(rd.read_u64_any(et));
        } else if (key == "qwen4exp.ple.layer_multipliers" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            hp_.ple_layer_multipliers.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) hp_.ple_layer_multipliers[j] = rd.read_u64_any(et);
        } else if (key == "qwen4exp.ple.head_offsets" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            hp_.ple_head_offsets.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) hp_.ple_head_offsets[j] = static_cast<uint32_t>(rd.read_u64_any(et));
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            hp_.ple_head_vocab_sizes.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) hp_.ple_head_vocab_sizes[j] = static_cast<uint32_t>(rd.read_u64_any(et));
        } else if (key == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            (void)et;
            tok_.tokens.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) tok_.tokens[j] = rd.read_str();
            hp_.n_vocab = static_cast<uint32_t>(cnt);
        } else if (key == "tokenizer.ggml.merges" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            (void)et;
            tok_.merges.resize(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) tok_.merges[j] = rd.read_str();
        } else if (key == "tokenizer.ggml.token_type" && vt == 9) {
            uint32_t et = rd.read_pod<uint32_t>();
            uint64_t cnt = rd.read_pod<uint64_t>();
            (void)et;
            tok_.token_types.resize(static_cast<size_t>(cnt));
            rd.read_bytes(tok_.token_types.data(), static_cast<size_t>(cnt * 4));
        } else {
            rd.skip_value(vt);
        }
    }

    hp_.n_layer = hp_.n_layer_all - hp_.n_layer_nextn;
    hp_.ple_n_heads = (hp_.ple_ngram_size - 1) * hp_.ple_heads_per_ngram;

    std::vector<TensorInfo> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = rd.read_str();
        ti.n_dims = rd.read_pod<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims; ++d) ti.dims[d] = rd.read_pod<uint64_t>();
        for (uint32_t d = ti.n_dims; d < 4; ++d) ti.dims[d] = 1;
        ti.type = static_cast<GgmlType>(rd.read_pod<uint32_t>());
        ti.file_offset = rd.read_pod<uint64_t>();
        ti.nbytes = ggml_type_nbytes(ti.type, ti.nelements());
        list.push_back(std::move(ti));
    }

    data_offset_ = (rd.file_pos + alignment - 1ULL) / alignment * alignment;

    uint64_t ple_start = file_size_;
    uint64_t ple_end = 0;
    for (auto& ti : list) {
        ti.file_offset += data_offset_;
        if (ti.name == "per_layer_token_embd.weight") {
            ple_start = ti.file_offset;
            ple_end = ti.file_offset + ti.nbytes;
        }
    }

    HANDLE hm = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        std::fprintf(stderr, "CreateFileMappingW failed (err=%lu)\n", GetLastError());
        close();
        return false;
    }
    map_handle_ = hm;

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint64_t gran = si.dwAllocationGranularity;

    if (ple_start > data_offset_ && ple_end > ple_start) {
        uint64_t h_off = (data_offset_ / gran) * gran;
        uint64_t h_end = std::min(file_size_, ((ple_start + gran - 1ULL) / gran) * gran);
        head_view_offset_ = h_off;
        head_view_size_ = h_end - h_off;
        head_view_base_ = MapViewOfFile(hm, FILE_MAP_READ,
                                        static_cast<DWORD>(h_off >> 32),
                                        static_cast<DWORD>(h_off & 0xFFFFFFFFULL),
                                        static_cast<SIZE_T>(head_view_size_));
        if (!head_view_base_) {
            std::fprintf(stderr, "MapViewOfFile(head) failed (err=%lu)\n", GetLastError());
            close();
            return false;
        }

        uint64_t b_off = (ple_end / gran) * gran;
        body_view_offset_ = b_off;
        body_view_size_ = file_size_ - b_off;
        body_view_base_ = MapViewOfFile(hm, FILE_MAP_READ,
                                        static_cast<DWORD>(b_off >> 32),
                                        static_cast<DWORD>(b_off & 0xFFFFFFFFULL),
                                        static_cast<SIZE_T>(body_view_size_));
        if (!body_view_base_) {
            std::fprintf(stderr, "MapViewOfFile(body) failed (err=%lu)\n", GetLastError());
            close();
            return false;
        }
    } else {
        body_view_offset_ = 0;
        body_view_size_ = file_size_;
        body_view_base_ = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(file_size_));
        if (!body_view_base_) {
            close();
            return false;
        }
    }

    for (auto& ti : list) {
        if (ti.name == "per_layer_token_embd.weight") {
            ti.data = nullptr;
        } else if (head_view_base_ && ti.file_offset >= head_view_offset_ &&
                   ti.file_offset + ti.nbytes <= head_view_offset_ + head_view_size_) {
            ti.data = static_cast<const uint8_t*>(head_view_base_) + (ti.file_offset - head_view_offset_);
        } else if (body_view_base_ && ti.file_offset >= body_view_offset_ &&
                   ti.file_offset + ti.nbytes <= body_view_offset_ + body_view_size_) {
            ti.data = static_cast<const uint8_t*>(body_view_base_) + (ti.file_offset - body_view_offset_);
        }
        tensors_.emplace(ti.name, std::move(ti));
    }
    return true;
}

const TensorInfo* GgufModel::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& GgufModel::require_tensor(const std::string& name) const {
    const TensorInfo* t = find_tensor(name);
    if (!t) throw std::runtime_error("Missing tensor: " + name);
    return *t;
}

std::string GgufModel::discover_ollama_qwen4() {
    char user_profile[MAX_PATH] = {};
    DWORD len = GetEnvironmentVariableA("USERPROFILE", user_profile, MAX_PATH);
    if (len == 0) return "";
    std::string base = std::string(user_profile) + "\\.ollama\\models\\";
    std::string manifest = base + "manifests\\registry.ollama.ai\\library\\qwen4\\35b-a3b";
    std::ifstream f(manifest);
    if (!f) return "";
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = content.find("application/vnd.ollama.image.model");
    if (pos == std::string::npos) return "";
    size_t dpos = content.find("\"digest\"", pos);
    if (dpos == std::string::npos) return "";
    size_t q1 = content.find("sha256:", dpos);
    if (q1 == std::string::npos) return "";
    size_t q2 = content.find('"', q1);
    if (q2 == std::string::npos) return "";
    std::string digest = content.substr(q1, q2 - q1);
    std::replace(digest.begin(), digest.end(), ':', '-');
    return base + "blobs\\" + digest;
}
