#include "engine.h"
#include "http_server.h"

#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string wide_to_utf8(const wchar_t* ws, int len = -1) {
    if (!ws) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, ws, len, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    if (len < 0) --n;
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, len, out.data(), n, nullptr, nullptr);
    return out;
}

bool read_console_line_utf8(std::string& out) {
    HANDLE hin = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (GetConsoleMode(hin, &mode)) {
        wchar_t wbuf[4096];
        DWORD read_chars = 0;
        if (!ReadConsoleW(hin, wbuf, 4095, &read_chars, nullptr) || read_chars == 0) return false;
        while (read_chars > 0 && (wbuf[read_chars - 1] == L'\r' || wbuf[read_chars - 1] == L'\n')) --read_chars;
        out = wide_to_utf8(wbuf, static_cast<int>(read_chars));
        return true;
    }
    return static_cast<bool>(std::getline(std::cin, out));
}

void print_usage() {
    std::printf(
        "qwen4_engine - High-speed native AVX2+FMA + CUDA sm_86 engine for Qwen4-35B-A3B\n"
        "Options:\n"
        "  --model <path>        Path to GGUF file (auto-discovers Ollama qwen4:35b-a3b if omitted)\n"
        "  --prompt <text>       Run single prompt and print speed stats\n"
        "  --prompt-file <path>  Read UTF-8 prompt from file\n"
        "  --raw                 Do not apply Qwen4 chat template\n"
        "  --interactive         Interactive streaming chat mode\n"
        "  --serve [port]        Run OpenAI-compatible HTTP server (default port 8080)\n"
        "  --max-tokens <N>      Max generated tokens (default 128)\n"
        "  --ctx <N>             Context length (default 4096)\n"
        "  --threads <N>         CPU MoE threads (default 8)\n"
        "  --gpu-experts <N>     MoE experts pinned in VRAM per layer (-1 = auto fill VRAM)\n"
        "  --vram-reserve <MB>   Physical VRAM headroom to keep free (default 1200)\n"
        "  --draft <K>           MTP speculative draft count (default 1, 0 disables MTP)\n"
        "  --no-mtp              Disable MTP speculative decoding\n"
        "  --no-mtp-shortlist    Evaluate full 248K vocab in MTP draft head\n"
        "  --no-rebal            Disable adaptive hot-expert VRAM promotion\n"
        "  --no-pipeline         Disable single-submission GPU-CPU pipelining\n"
        "  --pretouch            Block on startup until CPU-resident MoE weights are prefetched into RAM\n"
        "  --no-pretouch         Disable automatic background RAM prefetch\n"
        "  --hot-profile <path>  Path to expert hotness profile (default %LOCALAPPDATA%\\qwen4_engine\\qwen4_hot_experts.bin)\n"
        "  --profile             Print per-stage ms/tok profiling breakdown\n"
        "  --verify-moe          Run CPU vs GPU MoE numerical exactness self-test\n"
        "  --temp <F>            Temperature (default 0.0 = greedy; MTP works at any temp)\n"
        "  --top-k <N>           Top-K sampling (default 20)\n"
        "  --top-p <F>           Top-P sampling (default 0.95)\n"
        "  --think               Enable Qwen4 thinking mode\n"
        "  --repeat <N>          Run prompt N times to benchmark warm throughput\n");
}

void print_stats(const GenStats& st) {
    double ptps = st.prefill_ms > 0.0 ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
    double dtps = st.decode_ms > 0.0 ? (st.generated_tokens * 1000.0 / st.decode_ms) : 0.0;
    double vram_pct = st.total_expert_evals > 0 ? (100.0 * st.vram_expert_hits / st.total_expert_evals) : 0.0;
    double ple_pct = (st.ple_hits + st.ple_misses) > 0 ? (100.0 * st.ple_hits / (st.ple_hits + st.ple_misses)) : 0.0;
    std::fprintf(stderr,
                 "\n--- STATS ---\n"
                 "prefill : %d tok in %.1f ms (%.2f tok/s)\n"
                 "decode  : %d tok in %.1f ms (%.2f tok/s)\n"
                 "VRAM exp: %.1f%% hits (%llu/%llu) | PLE cache: %.1f%% hits (%llu/%llu)\n",
                 st.prompt_tokens, st.prefill_ms, ptps,
                 st.generated_tokens, st.decode_ms, dtps,
                 vram_pct,
                 static_cast<unsigned long long>(st.vram_expert_hits),
                 static_cast<unsigned long long>(st.total_expert_evals),
                 ple_pct,
                 static_cast<unsigned long long>(st.ple_hits),
                 static_cast<unsigned long long>(st.ple_hits + st.ple_misses));
    if (st.mtp_draft_total > 0) {
        double acc = 100.0 * st.mtp_draft_accepted / st.mtp_draft_total;
        std::fprintf(stderr, "MTP spec: accepted %d/%d draft tokens (%.1f%%) [",
                     st.mtp_draft_accepted, st.mtp_draft_total, acc);
        for (int d = 0; d < 8 && st.mtp_depth_total[d] > 0; ++d) {
            std::fprintf(stderr, "%sd%d=%.0f%%", d ? " " : "", d,
                         100.0 * st.mtp_depth_accepted[d] / st.mtp_depth_total[d]);
        }
        std::fprintf(stderr, "]\n");
    }
    if (st.prof_wait_gpu_ms > 0.0 || st.prof_cpu_moe_ms > 0.0) {
        double n = std::max(1, st.generated_tokens);
        std::fprintf(stderr,
                     "PROFILE (ms/tok): wait_gpu=%.2f | cpu_moe=%.2f | lm_head=%.2f | ple=%.2f | mtp_draft=%.2f | mtp_sync=%.2f | total=%.2f\n",
                     st.prof_wait_gpu_ms / n, st.prof_cpu_moe_ms / n, st.prof_lm_head_ms / n,
                     st.prof_ple_ms / n, st.prof_mtp_draft_ms / n, st.prof_mtp_sync_ms / n,
                     st.decode_ms / n);
    }
}

}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(wargc));
    for (int i = 0; i < wargc; ++i) args.push_back(wide_to_utf8(wargv[i]));
    if (wargv) LocalFree(wargv);

    EngineConfig cfg;
    SamplingParams sp;
    sp.max_tokens = 128;
    bool max_tokens_set = false;
    bool ctx_set = false;

    std::string prompt;
    bool use_chat = true;
    bool enable_thinking = false;
    bool interactive = false;
    bool serve = false;
    bool verify_moe = false;
    int port = 8080;
    int repeat = 1;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--model" && i + 1 < args.size()) cfg.model_path = args[++i];
        else if (a == "--prompt" && i + 1 < args.size()) prompt = args[++i];
        else if (a == "--prompt-file" && i + 1 < args.size()) {
            std::ifstream pf(args[++i], std::ios::binary);
            if (pf) prompt.assign((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
        }
        else if (a == "--raw") use_chat = false;
        else if (a == "--interactive") interactive = true;
        else if (a == "--serve") {
            serve = true;
            if (i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-') port = std::atoi(args[++i].c_str());
        }
        else if (a == "--max-tokens" && i + 1 < args.size()) { sp.max_tokens = std::atoi(args[++i].c_str()); max_tokens_set = true; }
        else if (a == "--ctx" && i + 1 < args.size()) { cfg.max_ctx = std::atoi(args[++i].c_str()); ctx_set = true; }
        else if (a == "--threads" && i + 1 < args.size()) cfg.n_threads = std::atoi(args[++i].c_str());
        else if (a == "--gpu-experts" && i + 1 < args.size()) cfg.gpu_experts_per_layer = std::atoi(args[++i].c_str());
        else if (a == "--vram-reserve" && i + 1 < args.size()) cfg.vram_reserve_mb = std::atoi(args[++i].c_str());
        else if (a == "--draft" && i + 1 < args.size()) {
            cfg.draft_k = std::atoi(args[++i].c_str());
            cfg.enable_mtp = (cfg.draft_k > 0);
        }
        else if (a == "--no-mtp") { cfg.enable_mtp = false; cfg.draft_k = 0; }
        else if (a == "--no-mtp-shortlist") cfg.mtp_shortlist = false;
        else if (a == "--no-rebal") cfg.adaptive_vram_cache = false;
        else if (a == "--mtp-pos-off" && i + 1 < args.size()) cfg.mtp_pos_offset = std::atoi(args[++i].c_str());
        else if (a == "--hot-profile" && i + 1 < args.size()) cfg.hot_profile_path = args[++i];
        else if (a == "--no-pipeline") cfg.pipeline = false;
        else if (a == "--pretouch") cfg.pretouch = true;
        else if (a == "--no-pretouch") { cfg.pretouch = false; cfg.bg_pretouch = false; }
        else if (a == "--verify-moe") verify_moe = true;
        else if (a == "--profile") cfg.profile = true;
        else if (a == "--temp" && i + 1 < args.size()) sp.temperature = static_cast<float>(std::atof(args[++i].c_str()));
        else if (a == "--top-k" && i + 1 < args.size()) sp.top_k = std::atoi(args[++i].c_str());
        else if (a == "--top-p" && i + 1 < args.size()) sp.top_p = static_cast<float>(std::atof(args[++i].c_str()));
        else if (a == "--think") enable_thinking = true;
        else if (a == "--repeat" && i + 1 < args.size()) repeat = std::max(1, std::atoi(args[++i].c_str()));
    }

    if (serve && !ctx_set) {
        cfg.max_ctx = 8192;
    }

    try {
        Qwen4Engine engine;
        if (!engine.init(cfg)) return 1;

        if (verify_moe) {
            bool ok = engine.verify_cpu_vs_gpu_moe();
            std::printf("VERIFY_MOE: %s\n", ok ? "PASS" : "FAIL");
            return ok ? 0 : 1;
        }

        if (serve) {
            return run_http_server(engine, port, enable_thinking);
        }

        if (interactive || prompt.empty()) {
            if (!max_tokens_set) sp.max_tokens = 1024;
            std::printf("\nInteractive Qwen4-35B-A3B ready (max_tokens=%d, background RAM warmup active). Type 'exit' to quit.\n", sp.max_tokens);
            std::string line;
            while (true) {
                std::printf("\n> ");
                std::fflush(stdout);
                if (!read_console_line_utf8(line)) break;
                if (line == "exit" || line == "quit") break;
                if (line.empty()) continue;
                GenStats st;
                engine.generate(line, sp, use_chat, enable_thinking, [](const std::string& tok) {
                    std::fwrite(tok.data(), 1, tok.size(), stdout);
                    std::fflush(stdout);
                }, st);
                std::printf("\n");
                print_stats(st);
            }
            return 0;
        }

        for (int r = 0; r < repeat; ++r) {
            GenStats st;
            engine.generate(prompt, sp, use_chat, enable_thinking, [](const std::string& tok) {
                std::fwrite(tok.data(), 1, tok.size(), stdout);
                std::fflush(stdout);
            }, st);
            std::printf("\n");
            print_stats(st);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
}
