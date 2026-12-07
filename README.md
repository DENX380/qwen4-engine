# qwen4_engine

High-speed native C++20 + AVX2/FMA + CUDA (`sm_86`, NVRTC JIT) hybrid inference engine specifically engineered for **Qwen4-35B-A3B (`qwen4exp`, GGUF `Q4_K_M`)** on consumer Windows hardware (8 GB VRAM GPU + 32 GB RAM + NVMe SSD).

## Key Features

- **Zero-dependency CUDA via `nvcuda.dll` + NVRTC JIT:** Compiles native `sm_86` CUBIN kernels at first launch and caches them on disk — no full CUDA Toolkit installation required (uses Ollama's bundled `nvrtc64_130_0.dll` or system NVRTC).
- **Direct NVMe PLE Cache (`14.08 GB` bypassed from RAM):** Leaves `per_layer_token_embd.weight` completely unmapped from OS page cache and reads only the 16 active `Q5_0` rows/token via overlapped unbuffered NVMe I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) + 48 MB direct-mapped RAM cache, prefetched asynchronously before Layer 0.
- **Global Knapsack Hot-Expert VRAM Cache:** Places 100% of dense weights across all 40 layers, `output.weight`, and the entire MTP Layer 40 (dense + all 256 experts) in VRAM, then packs the remaining VRAM with the highest `hits/bytes` MoE experts across layers (persisted in `qwen4_hot_experts.bin` and rebalanced adaptively).
- **Single-Submission GPU↔CPU Pipeline:** Enqueues all 40 layers + LM head + argmax in one WDDM submission and synchronizes with a persistent 12-thread AVX2+FMA CPU MoE pool through pinned mapped host mailboxes (`ld.acquire.sys.global.s32` / `ld.global.cv.f32`), overlapping GPU shared/VRAM experts with CPU routed experts.
- **Fused `sm_86` CUDA Kernels:**
  - Dedicated low-register `B=1` and `B=2` `Q4_K`/`Q6_K × Q8_K` `dp4a` kernels with shared-memory activation caching.
  - Deduplicated `B=2` VRAM MoE `gate`/`up`/`down` projections.
  - Register-resident Gated DeltaNet state recurrence (`512` threads, `float m[32]` in registers).
  - Fused Hyper-Connections, Qwen Sparse Attention (QSA), and Layer-1 PLE dilated convolution.
- **Native MTP Speculative Decoding (`blk.40`):** Built-in Multi-Token Prediction draft head running entirely in VRAM with exact O(1) KV/conv/GDN rollback (`~76–84%` acceptance rate).
- **OpenAI-Compatible HTTP/SSE Server + UTF-8 CLI:** Auto-discovers Ollama's `qwen4:35b-a3b` GGUF blob and exposes `/v1/models` and `/v1/chat/completions` (`stream: true/false`).

## Benchmarks

Measured on **Intel Core i9-11900F + 32 GB DDR4-3200 + NVIDIA RTX 3050 8 GB + NVMe SSD** (`qwen4:35b-a3b`, `Q4_K_M`, `temp=0`, `think=false`):

| Benchmark | Ollama `0.40.21` | `qwen4_engine` | Speedup |
|---|---:|---:|---:|
| Cold model load | 24.24 s | **2.17 s** | **11.2×** |
| English BST (cold process) | 26.35 tok/s | **41.17 tok/s** | **1.56×** |
| English BST (warm) | 24.71 tok/s | **53.86 – 56.27 tok/s** | **2.18× – 2.28×** |
| Unseen Russian prompt (160 tok, `--pretouch`) | — | **36.12 tok/s** (1st) / **46.86 tok/s** (2nd) | — |
| HTTP `/v1/chat/completions` (cold) | — | **42.68 tok/s** | — |

## Requirements

- Windows 10/11 x64
- CPU with AVX2 + FMA + F16C
- NVIDIA GPU (Ampere `sm_86` or newer recommended) + up-to-date NVIDIA driver (`nvcuda.dll`)
- `nvrtc64_130_0.dll` (auto-discovered from Ollama installation or PATH)
- Visual Studio C++ x64 build tools (`cl.exe`)
- `qwen4:35b-a3b` GGUF model (auto-discovered from `~/.ollama/models` or passed via `--model <path>`)

## Build

```powershell
.\build.bat
```

Outputs `build\qwen4_engine.exe`.

## Usage

```powershell
# Interactive streaming chat (UTF-8)
.\build\qwen4_engine.exe --interactive --pretouch

# Single prompt with profiling stats
.\build\qwen4_engine.exe --prompt "Explain what a binary search tree is." --max-tokens 128 --profile

# OpenAI-compatible HTTP server (usable in Unsloth Studio, Open WebUI, etc.)
.\build\qwen4_engine.exe --serve 8080 --pretouch

# CPU vs GPU MoE numerical exactness self-test
.\build\qwen4_engine.exe --verify-moe
```

### Key CLI Options

| Flag | Default | Description |
|---|---|---|
| `--model <path>` | auto | Path to GGUF file (auto-discovers Ollama `qwen4:35b-a3b`) |
| `--prompt <text>` | — | Run a single prompt |
| `--prompt-file <path>` | — | Read UTF-8 prompt from file |
| `--interactive` | off | Interactive UTF-8 console chat |
| `--serve [port]` | `8080` | Run OpenAI-compatible HTTP server |
| `--pretouch` | off | Prefetch CPU-resident MoE weights into RAM via `PrefetchVirtualMemory` |
| `--threads <N>` | `12` | CPU MoE worker threads |
| `--vram-reserve <MB>` | `1600` | VRAM headroom reserved for OS/WDDM |
| `--draft <K>` | `1` | MTP speculative draft length (`0` disables MTP) |
| `--think` | off | Enable Qwen4 `<think>` reasoning mode |
| `--temp <F>` | `0.0` | Sampling temperature (`0.0` = greedy + MTP) |
| `--profile` | off | Print per-stage `ms/tok` latency breakdown |
| `--verify-moe` | off | Verify AVX2 CPU MoE matches CUDA GPU MoE |
