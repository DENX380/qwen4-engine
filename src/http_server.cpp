#include "http_server.h"

#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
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

std::string extract_json_string_pos(const std::string& body, const std::string& key, size_t from, size_t& end_pos) {
    std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle, from);
    if (pos == std::string::npos) { end_pos = std::string::npos; return ""; }
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) { end_pos = std::string::npos; return ""; }
    pos = body.find('"', pos + 1);
    if (pos == std::string::npos) { end_pos = std::string::npos; return ""; }
    ++pos;
    std::string out;
    while (pos < body.size() && body[pos] != '"') {
        if (body[pos] == '\\' && pos + 1 < body.size()) {
            char n = body[++pos];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(body[pos]);
        }
        ++pos;
    }
    end_pos = (pos < body.size()) ? (pos + 1) : body.size();
    return out;
}

std::string extract_json_string(const std::string& body, const std::string& key, size_t from = 0) {
    size_t end_pos = 0;
    return extract_json_string_pos(body, key, from, end_pos);
}

void extract_chat_messages(const std::string& body, std::string& system_out, std::string& user_out) {
    size_t cur = 0;
    while (cur < body.size()) {
        size_t role_end = 0;
        std::string role = extract_json_string_pos(body, "role", cur, role_end);
        if (role_end == std::string::npos) break;
        size_t cont_end = 0;
        std::string content = extract_json_string_pos(body, "content", role_end, cont_end);
        if (cont_end == std::string::npos) break;
        if (role == "system") system_out = content;
        else if (role == "user") user_out = content;
        cur = cont_end;
    }
    if (user_out.empty()) user_out = extract_json_string(body, "content");
    if (user_out.empty()) user_out = extract_json_string(body, "prompt");
}

double extract_json_number(const std::string& body, const std::string& key, double def_val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle);
    if (pos == std::string::npos) return def_val;
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) return def_val;
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) ++pos;
    return std::strtod(body.c_str() + pos, nullptr);
}

bool extract_json_bool(const std::string& body, const std::string& key, bool def_val) {
    std::string needle = "\"" + key + "\"";
    size_t pos = body.find(needle);
    if (pos == std::string::npos) return def_val;
    pos = body.find(':', pos + needle.size());
    if (pos == std::string::npos) return def_val;
    size_t t = body.find("true", pos);
    size_t f = body.find("false", pos);
    if (t != std::string::npos && (f == std::string::npos || t < f) && t - pos < 16) return true;
    if (f != std::string::npos && (t == std::string::npos || f < t) && f - pos < 16) return false;
    return def_val;
}

void send_all(SOCKET s, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

}

int run_http_server(Qwen4Engine& engine, int port, bool default_think) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) return 1;

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<u_short>(port));

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR ||
        listen(srv, 16) == SOCKET_ERROR) {
        closesocket(srv);
        WSACleanup();
        std::fprintf(stderr, "Failed to bind HTTP server on port %d\n", port);
        return 1;
    }

    std::printf("[qwen4_engine] OpenAI-compatible API listening on http://127.0.0.1:%d/v1/chat/completions\n", port);
    std::fflush(stdout);

    while (true) {
        SOCKET cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;

        std::string req;
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < header_end) {
                        content_len = static_cast<size_t>(std::strtoull(req.c_str() + cl + 15, nullptr, 10));
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }

        if (header_end == std::string::npos) {
            closesocket(cli);
            continue;
        }

        std::string body = req.substr(header_end + 4);
        if (req.find("OPTIONS ") == 0) {
            std::string resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(cli, resp);
            closesocket(cli);
            continue;
        }
        if (req.find("GET /v1/models") == 0) {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4:35b-a3b\",\"object\":\"model\"}]}";
            std::string resp = "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json;
            send_all(cli, resp);
            closesocket(cli);
            continue;
        }

        std::string sys_prompt, prompt;
        extract_chat_messages(body, sys_prompt, prompt);

        SamplingParams sp;
        sp.temperature = static_cast<float>(extract_json_number(body, "temperature", 0.0));
        sp.top_p = static_cast<float>(extract_json_number(body, "top_p", 0.95));
        sp.top_k = static_cast<int>(extract_json_number(body, "top_k", 20));
        sp.max_tokens = static_cast<int>(extract_json_number(body, "max_tokens", 1024));
        if (body.find("\"seed\"") != std::string::npos) {
            sp.seed = static_cast<uint64_t>(extract_json_number(body, "seed", 42.0));
        } else if (sp.temperature > 0.0f) {
            sp.seed = static_cast<uint64_t>(GetTickCount64()) ^ reinterpret_cast<uintptr_t>(&sp);
        }
        bool stream = extract_json_bool(body, "stream", false);
        bool think = extract_json_bool(body, "think", default_think);

        GenStats st;
        if (stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            send_all(cli, hdr);
            engine.generate(prompt, sp, true, think, [&](const std::string& tok) {
                std::string chunk = "data: {\"id\":\"qwen4\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                    json_escape(tok) + "\"},\"finish_reason\":null}]}\n\n";
                send_all(cli, chunk);
            }, st, sys_prompt);
            send_all(cli, "data: {\"id\":\"qwen4\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        } else {
            std::string text = engine.generate(prompt, sp, true, think, nullptr, st, sys_prompt);
            double tps = st.decode_ms > 0.0 ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
            char stats_buf[256];
            std::snprintf(stats_buf, sizeof(stats_buf),
                          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d},\"timings\":{\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"tok_per_sec\":%.2f}",
                          st.prompt_tokens, st.generated_tokens, st.prefill_ms, st.decode_ms, tps);
            std::string json = "{\"id\":\"qwen4\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                               json_escape(text) + "\"},\"finish_reason\":\"stop\"}]," + std::string(stats_buf) + "}";
            std::string resp = "HTTP/1.1 200 OK\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json;
            send_all(cli, resp);
        }
        closesocket(cli);
    }

    closesocket(srv);
    WSACleanup();
    return 0;
}
