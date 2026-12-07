#include "http_server.h"

#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

size_t utf8_complete_prefix_len(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 1;
        if ((c & 0x80u) == 0) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else { ++i; continue; }
        if (i + need > n) break;
        i += need;
    }
    return i;
}

struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s), pos_(0) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_val(out, 0)) return false;
        return true;
    }

private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    int hex_val(char c) const {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int d = hex_val(s_[pos_ + i]);
            if (d < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos_ += 4;
        out = v;
        return true;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            size_t save = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                pos_ = save;
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JVal& out, int depth) {
        if (depth > 64) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            out = JVal{};
            out.type = JVal::Str;
            return parse_str(out.str);
        }
        if (c == '{') {
            ++pos_;
            out = JVal{};
            out.type = JVal::Obj;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                JVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++pos_;
            out = JVal{};
            out.type = JVal::Arr;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                JVal v;
                if (!parse_val(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = JVal{};
            out.type = JVal::Bool;
            out.b = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = JVal{};
            out.type = JVal::Bool;
            out.b = false;
            return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out = JVal{};
            out.type = JVal::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            double v = std::strtod(s_.c_str() + pos_, &endp);
            if (!endp || endp == s_.c_str() + pos_) return false;
            pos_ = static_cast<size_t>(endp - s_.c_str());
            out = JVal{};
            out.type = JVal::Num;
            out.num = v;
            return true;
        }
        return false;
    }
};

std::string extract_content_text(const JVal* content_val) {
    if (!content_val) return "";
    if (content_val->type == JVal::Str) return content_val->str;
    if (content_val->type == JVal::Arr) {
        std::string out;
        for (const auto& item : content_val->arr) {
            if (item.type == JVal::Str) {
                if (!out.empty()) out.push_back('\n');
                out += item.str;
            } else if (item.type == JVal::Obj) {
                const JVal* t = item.get("text");
                if (t && t->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += t->str;
                }
            }
        }
        return out;
    }
    return "";
}

bool send_all(SOCKET s, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t eol = raw.find("\r\n", pos);
        if (eol == std::string::npos) return false;
        std::string sz_str = raw.substr(pos, eol - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str.resize(semi);
        size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_str.c_str(), nullptr, 16));
        pos = eol + 2;
        if (chunk_sz == 0) return true;
        if (pos + chunk_sz + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
    return false;
}

void send_json_response(SOCKET cli, int status, const char* status_text, const std::string& json) {
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr),
                  "HTTP/1.1 %d %s\r\n"
                  "Access-Control-Allow-Origin: *\r\n"
                  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                  "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                  "Content-Type: application/json; charset=utf-8\r\n"
                  "Content-Length: %zu\r\n"
                  "Connection: close\r\n\r\n",
                  status, status_text, json.size());
    send_all(cli, std::string(hdr) + json);
}

std::string build_timings_json(const GenStats& st) {
    double prompt_tps = st.prefill_ms > 0.0 ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    double pred_tps = st.decode_ms > 0.0 ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
                  "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,\"cache_n\":0}",
                  st.prompt_tokens, st.prefill_ms, prompt_tps,
                  st.generated_tokens, st.decode_ms, pred_tps);
    return std::string(buf);
}

void handle_client(SOCKET cli, Qwen4Engine& engine, std::mutex& gen_mtx,
                   std::atomic<uint64_t>& req_counter, bool default_think) {
    int nodelay = 1;
    setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    DWORD timeout_ms = 30000;
    setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));

    std::string req;
    char buf[8192];
    size_t header_end = std::string::npos;
    size_t content_len = 0;
    bool is_chunked = false;
    constexpr size_t MAX_REQ_BYTES = 16 * 1024 * 1024;

    while (req.size() < MAX_REQ_BYTES) {
        int n = recv(cli, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, n);
        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = to_lower_ascii(req.substr(0, header_end));
                size_t cl = hdrs.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
                }
                if (hdrs.find("transfer-encoding: chunked") != std::string::npos) {
                    is_chunked = true;
                }
            }
        }
        if (header_end != std::string::npos) {
            if (is_chunked) {
                if (req.find("\r\n0\r\n\r\n", header_end) != std::string::npos ||
                    req.find("0\r\n\r\n", header_end + 4) == header_end + 4) {
                    break;
                }
            } else if (req.size() >= header_end + 4 + content_len) {
                break;
            }
        }
    }

    if (header_end == std::string::npos) {
        closesocket(cli);
        return;
    }

    size_t line_end = req.find("\r\n");
    std::string req_line = req.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    std::string method = (sp1 != std::string::npos) ? req_line.substr(0, sp1) : "";
    std::string full_path = (sp1 != std::string::npos && sp2 != std::string::npos)
                                ? req_line.substr(sp1 + 1, sp2 - sp1 - 1) : "/";
    std::string path = full_path;
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    if (method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        send_all(cli, resp);
        closesocket(cli);
        return;
    }

    const int max_ctx = engine.max_ctx();
    const auto& hp = engine.hparams();

    if (method == "GET" && (path == "/health" || path == "/v1/health")) {
        send_json_response(cli, 200, "OK", "{\"status\":\"ok\"}");
        closesocket(cli);
        return;
    }

    if (method == "GET" && (path == "/v1/models" || path == "/models")) {
        char json_buf[768];
        std::snprintf(json_buf, sizeof(json_buf),
                      "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4:35b-a3b\",\"object\":\"model\","
                      "\"created\":1700000000,\"owned_by\":\"llamacpp\",\"max_model_len\":%d,"
                      "\"meta\":{\"vocab_type\":2,\"n_vocab\":%u,\"n_ctx_train\":262144,"
                      "\"n_ctx\":%d,\"n_embd\":%u,\"n_params\":35000000000}}]}",
                      max_ctx, hp.n_vocab, max_ctx, hp.n_embd);
        send_json_response(cli, 200, "OK", json_buf);
        closesocket(cli);
        return;
    }

    if (method == "GET" && path == "/props") {
        std::string tmpl =
            "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{%- endfor %}"
            "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined and enable_thinking is false %}<think></think>{%- else %}<think>{%- endif %}{%- endif %}";
        char json_buf[1024];
        std::snprintf(json_buf, sizeof(json_buf),
                      "{\"default_generation_settings\":{\"n_ctx\":%d},\"total_slots\":1,"
                      "\"model_path\":\"qwen4:35b-a3b\",\"chat_template\":\"%s\"}",
                      max_ctx, json_escape(tmpl).c_str());
        send_json_response(cli, 200, "OK", json_buf);
        closesocket(cli);
        return;
    }

    if (method != "POST" || (path != "/v1/chat/completions" && path != "/chat/completions")) {
        send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
        closesocket(cli);
        return;
    }

    std::string raw_body = req.substr(header_end + 4);
    std::string body;
    if (is_chunked) {
        if (!decode_chunked_body(raw_body, body)) body = raw_body;
    } else {
        body = (content_len > 0 && raw_body.size() > content_len) ? raw_body.substr(0, content_len) : raw_body;
    }

    JVal root;
    JsonParser parser(body);
    if (!parser.parse(root) || root.type != JVal::Obj) {
        send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
        closesocket(cli);
        return;
    }

    std::string model_id = "qwen4:35b-a3b";
    if (const JVal* mv = root.get("model"); mv && mv->type == JVal::Str && !mv->str.empty()) {
        model_id = mv->str;
    }

    std::vector<ChatMessage> messages;
    if (const JVal* mlist = root.get("messages"); mlist && mlist->type == JVal::Arr) {
        for (const auto& m : mlist->arr) {
            if (m.type != JVal::Obj) continue;
            ChatMessage cm;
            if (const JVal* rv = m.get("role"); rv && rv->type == JVal::Str) cm.role = rv->str;
            else cm.role = "user";
            cm.content = extract_content_text(m.get("content"));
            messages.push_back(std::move(cm));
        }
    }
    if (messages.empty()) {
        std::string p;
        if (const JVal* pv = root.get("prompt"); pv && pv->type == JVal::Str) p = pv->str;
        else if (const JVal* cv = root.get("content"); cv) p = extract_content_text(cv);
        messages.push_back({"user", p});
    }

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.max_tokens = 2048;

    if (const JVal* v = root.get("temperature"); v && v->type == JVal::Num) sp.temperature = static_cast<float>(v->num);
    if (const JVal* v = root.get("top_p"); v && v->type == JVal::Num) sp.top_p = static_cast<float>(v->num);
    if (const JVal* v = root.get("top_k"); v && v->type == JVal::Num) sp.top_k = static_cast<int>(v->num);
    if (const JVal* v = root.get("max_tokens"); v && v->type == JVal::Num && v->num > 0) sp.max_tokens = static_cast<int>(v->num);
    if (const JVal* v = root.get("max_completion_tokens"); v && v->type == JVal::Num && v->num > 0) sp.max_tokens = static_cast<int>(v->num);
    sp.max_tokens = std::max(1, std::min(sp.max_tokens, max_ctx));

    if (const JVal* v = root.get("seed"); v && v->type == JVal::Num) {
        sp.seed = static_cast<uint64_t>(v->num);
    } else if (sp.temperature > 0.0f) {
        sp.seed = static_cast<uint64_t>(GetTickCount64()) ^ (req_counter.fetch_add(1) * 0x9E3779B97F4A7C15ULL);
    }

    bool stream = false;
    if (const JVal* v = root.get("stream"); v && v->type == JVal::Bool) stream = v->b;

    bool think = default_think;
    if (const JVal* ctk = root.get("chat_template_kwargs"); ctk && ctk->type == JVal::Obj) {
        if (const JVal* et = ctk->get("enable_thinking"); et && et->type == JVal::Bool) think = et->b;
    }
    if (const JVal* et = root.get("enable_thinking"); et && et->type == JVal::Bool) think = et->b;
    if (const JVal* th = root.get("think"); th && th->type == JVal::Bool) think = th->b;
    if (const JVal* re = root.get("reasoning_effort"); re && re->type == JVal::Str) {
        if (re->str == "none" || re->str == "off") think = false;
        else if (!re->str.empty()) think = true;
    }

    std::vector<std::string> stop_seqs;
    if (const JVal* sv = root.get("stop"); sv) {
        if (sv->type == JVal::Str && !sv->str.empty()) stop_seqs.push_back(sv->str);
        else if (sv->type == JVal::Arr) {
            for (const auto& item : sv->arr) {
                if (item.type == JVal::Str && !item.str.empty()) stop_seqs.push_back(item.str);
            }
        }
    }

    uint64_t cid = req_counter.fetch_add(1);
    long long created_ts = static_cast<long long>(std::time(nullptr));
    char id_buf[64];
    std::snprintf(id_buf, sizeof(id_buf), "chatcmpl-qwen4-%llu", static_cast<unsigned long long>(cid));
    std::string cmpl_id = id_buf;
    std::string model_esc = json_escape(model_id);

    std::lock_guard<std::mutex> lk(gen_mtx);
    GenStats st;

    if (stream) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(cli, hdr)) {
            closesocket(cli);
            return;
        }

        auto emit_delta = [&](const char* field, const std::string& text) -> bool {
            if (text.empty()) return true;
            char pfx[256];
            std::snprintf(pfx, sizeof(pfx),
                          "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                          "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                          cmpl_id.c_str(), created_ts, model_esc.c_str(), field);
            std::string chunk = std::string(pfx) + json_escape(text) + "\"},\"finish_reason\":null}]}\n\n";
            return send_all(cli, chunk);
        };

        {
            char init_buf[256];
            std::snprintf(init_buf, sizeof(init_buf),
                          "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                          "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
                          cmpl_id.c_str(), created_ts, model_esc.c_str());
            if (!send_all(cli, init_buf)) {
                closesocket(cli);
                return;
            }
        }

        bool in_think = think;
        bool strip_post_think_nl = false;
        std::string think_buf;
        std::string utf8_buf;
        std::string tail_window;
        size_t max_stop_len = 0;
        for (const auto& s : stop_seqs) max_stop_len = std::max(max_stop_len, s.size());
        bool client_ok = true;

        auto flush_utf8 = [&](const char* field, const std::string& add, bool force_all) -> bool {
            utf8_buf += add;
            size_t len = force_all ? utf8_buf.size() : utf8_complete_prefix_len(utf8_buf);
            if (len == 0) return true;
            std::string piece = utf8_buf.substr(0, len);
            utf8_buf.erase(0, len);
            return emit_delta(field, piece);
        };

        engine.generate_messages(messages, sp, think, [&](const std::string& tok) -> bool {
            if (!client_ok) return false;

            if (in_think) {
                think_buf += tok;
                size_t close_pos = think_buf.find("</think>");
                if (close_pos != std::string::npos) {
                    std::string before = think_buf.substr(0, close_pos);
                    std::string after = think_buf.substr(close_pos + 8);
                    think_buf.clear();
                    in_think = false;
                    strip_post_think_nl = true;
                    if (!before.empty()) {
                        client_ok = flush_utf8("reasoning_content", before, true);
                        if (!client_ok) return false;
                    } else if (!utf8_buf.empty()) {
                        client_ok = flush_utf8("reasoning_content", "", true);
                        if (!client_ok) return false;
                    }
                    while (strip_post_think_nl && !after.empty() && (after[0] == '\n' || after[0] == '\r')) {
                        after.erase(after.begin());
                    }
                    if (!after.empty()) {
                        strip_post_think_nl = false;
                        client_ok = flush_utf8("content", after, false);
                    }
                    return client_ok;
                }
                if (think_buf.size() > 8) {
                    size_t safe = think_buf.size() - 8;
                    std::string to_send = think_buf.substr(0, safe);
                    think_buf.erase(0, safe);
                    client_ok = flush_utf8("reasoning_content", to_send, false);
                }
                return client_ok;
            }

            std::string cur = tok;
            if (strip_post_think_nl) {
                while (!cur.empty() && (cur[0] == '\n' || cur[0] == '\r')) cur.erase(cur.begin());
                if (!cur.empty()) strip_post_think_nl = false;
                else return true;
            }

            if (max_stop_len > 0) {
                tail_window += cur;
                for (const auto& stp : stop_seqs) {
                    if (tail_window.find(stp) != std::string::npos) {
                        return false;
                    }
                }
                if (tail_window.size() > max_stop_len * 2) {
                    tail_window.erase(0, tail_window.size() - max_stop_len * 2);
                }
            }

            client_ok = flush_utf8("content", cur, false);
            return client_ok;
        }, st);

        if (client_ok) {
            if (in_think && !think_buf.empty()) {
                client_ok = flush_utf8("reasoning_content", think_buf, true);
            } else if (!utf8_buf.empty()) {
                client_ok = flush_utf8(in_think ? "reasoning_content" : "content", "", true);
            }
        }

        if (client_ok) {
            const char* finish_reason = (st.generated_tokens >= sp.max_tokens) ? "length" : "stop";
            char fin_buf[320];
            std::snprintf(fin_buf, sizeof(fin_buf),
                          "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                          "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                          cmpl_id.c_str(), created_ts, model_esc.c_str(), finish_reason);
            send_all(cli, fin_buf);

            std::string timings = build_timings_json(st);
            char use_buf[512];
            std::snprintf(use_buf, sizeof(use_buf),
                          "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                          "\"model\":\"%s\",\"choices\":[],"
                          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                          "\"timings\":%s}\n\n"
                          "data: [DONE]\n\n",
                          cmpl_id.c_str(), created_ts, model_esc.c_str(),
                          st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens,
                          timings.c_str());
            send_all(cli, use_buf);
        }
    } else {
        std::string raw_text = engine.generate_messages(messages, sp, think, nullptr, st);
        std::string reasoning;
        std::string content = raw_text;
        if (think) {
            size_t close_pos = raw_text.find("</think>");
            if (close_pos != std::string::npos) {
                reasoning = raw_text.substr(0, close_pos);
                content = raw_text.substr(close_pos + 8);
                while (!content.empty() && (content[0] == '\n' || content[0] == '\r')) {
                    content.erase(content.begin());
                }
            } else {
                reasoning = raw_text;
                content.clear();
            }
        }
        for (const auto& stp : stop_seqs) {
            size_t sp_pos = content.find(stp);
            if (sp_pos != std::string::npos) content.resize(sp_pos);
        }

        const char* finish_reason = (st.generated_tokens >= sp.max_tokens) ? "length" : "stop";
        std::string timings = build_timings_json(st);
        std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
        if (!reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
        }
        msg_json += "}";

        char pfx[256];
        std::snprintf(pfx, sizeof(pfx),
                      "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,"
                      "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":",
                      cmpl_id.c_str(), created_ts, model_esc.c_str());
        char sfx[512];
        std::snprintf(sfx, sizeof(sfx),
                      ",\"finish_reason\":\"%s\"}],"
                      "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                      "\"timings\":%s}",
                      finish_reason,
                      st.prompt_tokens, st.generated_tokens, st.prompt_tokens + st.generated_tokens,
                      timings.c_str());
        send_json_response(cli, 200, "OK", std::string(pfx) + msg_json + std::string(sfx));
    }

    closesocket(cli);
}

}

int run_http_server(Qwen4Engine& engine, int port, bool default_think) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        WSACleanup();
        return 1;
    }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<u_short>(port));

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR ||
        listen(srv, 32) == SOCKET_ERROR) {
        closesocket(srv);
        WSACleanup();
        std::fprintf(stderr, "Failed to bind HTTP server on port %d\n", port);
        return 1;
    }

    std::printf("[qwen4_engine] OpenAI-compatible API listening on http://127.0.0.1:%d/v1 (ctx=%d)\n",
                port, engine.max_ctx());
    std::fflush(stdout);

    std::mutex gen_mtx;
    std::atomic<uint64_t> req_counter{1};

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;
        std::thread([cli, &engine, &gen_mtx, &req_counter, default_think]() {
            try {
                handle_client(cli, engine, gen_mtx, req_counter, default_think);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[http_server] request error: %s\n", e.what());
                send_json_response(cli, 500, "Internal Server Error",
                                   "{\"error\":{\"message\":\"" + json_escape(e.what()) + "\",\"type\":\"server_error\"}}");
                closesocket(cli);
            } catch (...) {
                closesocket(cli);
            }
        }).detach();
    }

    closesocket(srv);
    WSACleanup();
    return 0;
}
