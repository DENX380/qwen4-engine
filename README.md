# qwen4_engine

High-speed native C++20 + AVX2/FMA + CUDA (`sm_86`, NVRTC JIT) hybrid inference engine specifically engineered for **Qwen4-35B-A3B (`qwen4exp`, GGUF `Q4_K_M`)** on consumer Windows hardware (8 GB VRAM GPU + 32 GB RAM + NVMe SSD).

## Key Features

- **Zero-Config Out-of-the-Box Launch:** Just double-click `qwen4_engine.exe` from any folder. Compiled `sm_86` CUBINs and adaptive `qwen4_hot_experts.bin` live cleanly in `%LOCALAPPDATA%\qwen4_engine\`, backed by a built-in 40×256 hot-expert prior table (immediate 65–72% VRAM hit rate on first run) and automatic non-blocking background RAM warmup (hot experts prefetched first, pauses automatically during generation and guards free RAM headroom).
- **Zero-dependency CUDA via `nvcuda.dll` + NVRTC JIT + NVML:** Compiles native `sm_86` CUBIN kernels at first launch and caches them on disk — no full CUDA Toolkit installation required. Uses `nvml.dll` to measure true physical VRAM headroom and prevent WDDM shared-RAM paging.
- **Direct NVMe PLE Cache (`14.08 GB` bypassed from RAM):** Leaves `per_layer_token_embd.weight` completely unmapped from OS page cache and reads only the 16 active `Q5_0` rows/token via overlapped unbuffered NVMe I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) + 48 MB direct-mapped RAM cache, prefetched asynchronously before Layer 0.
- **Global Knapsack Hot-Expert VRAM Cache:** Places 100% of dense weights across all 40 layers, `output.weight`, and the entire MTP Layer 40 (dense + all 256 experts) in VRAM, then packs the remaining VRAM with the highest `hits/bytes` MoE experts across layers (persisted in `qwen4_hot_experts.bin` and rebalanced adaptively).
- **Single-Submission GPU↔CPU Pipeline + Unified `Q8_K` Mailbox:** Enqueues all 40 layers + LM head + 2-stage `float4` argmax in one WDDM submission and synchronizes with a persistent 8-thread physical-core AVX2+FMA CPU MoE pool through pinned mapped host mailboxes (`ld.acquire.sys.global.s32` / `ld.global.cv.f32`). Sends pre-quantized 304-byte `BlockQ8K`/`GpuQ8K` bursts over PCIe (3.4× less PCIe write traffic, zero CPU input quantization).
- **Fused `sm_86` CUDA Kernels (up to 200.5 GB/s / 89.5% RTX 3050 GDDR6 peak):**
  - Vectorized `LDG.E.128` (`uint4`) `Q4_K` header loads + branchless 32-bit scale/min unpacking across split low-register `B=1`/`B=2`/`B>=3` `dp4a` kernels (40 regs).
  - Compile-time alignment-specialized `Q6_K` `dp4a` kernels reaching `200.5 GB/s` on `output.weight` (`417 MB` in `2.08 ms`).
  - Split-K 64-lane `B=2` matvec kernels for small-`N`/large-`K` projections (`hc_down_inj`, `ssm_beta_alpha`, `attn_k/v`) to saturate all SMs.
  - FP16 MoE router (`42 MB` VRAM saved) + warp-parallel top-8 selection.
  - Dedicated low-register `B=2` deduplicated VRAM MoE `gate`/`up` (40 regs) and split `Q4_K`/`Q6_K` `down` (48 regs) kernels.
  - Register-resident Gated DeltaNet state recurrence (`512` threads, `float m[32]` in registers) with fused Q/K L2-normalization (`0.195 ms/layer`).
  - Fused Hyper-Connections (`hc_silu_up_gate_mean`, single-read PCIe `hc_combine_rmsnorm_quant_pcie`), Qwen Sparse Attention (QSA), and Layer-1 PLE dilated convolution.
- **Zero-`vpmulld` AVX2 + FMA CPU MoE Pool:** Multiplies quantized scales directly inside `vpmaddwd`, uses 2-row sequential streaming microkernels + AVX2 vectorized SiLU (`fast_exp_avx2`), zero-syscall futex wake, and physical-core pinning (`--threads 8` saturates DDR4-3200 with zero SMT contention).
- **Lossless MTP Speculative Decoding at Any Temperature (`blk.40` + 62K Vocab Shortlist):** Built-in Multi-Token Prediction draft head running entirely in VRAM with exact O(1) KV/conv/GDN rollback (`~78–84%` acceptance rate at greedy, `~63–81%` via exact rejection sampling at `temperature > 0`) and a lossless dynamically updated 62K vocabulary shortlist for the draft LM head (`0.83 ms/tok`, full 248K exact verification on trunk).
- **OpenAI-Compatible HTTP/SSE Server + UTF-8 CLI:** Auto-discovers Ollama's `qwen4:35b-a3b` GGUF blob and exposes `/v1/models` and `/v1/chat/completions` (`stream: true/false`).

## Benchmarks

Measured on **Intel Core i9-11900F + 32 GB DDR4-3200 + NVIDIA RTX 3050 8 GB + NVMe SSD** (`qwen4:35b-a3b`, `Q4_K_M`, `temp=0`, `think=false`):

| Benchmark | Ollama `0.40.21` | `qwen4_engine` | Speedup |
|---|---:|---:|---:|
| Cold model load | 24.24 s | **1.84 – 2.20 s** | **11× – 13.2×** |
| English BST (warm) | 24.71 tok/s | **49.5 – 63.05 tok/s** | **2.0× – 2.55×** |
| Russian Quicksort (160 tok, zero flags) | — | **40.61 tok/s** (1st) / **53.77 tok/s** (2nd, 99.8 tok/s prefill) | — |
| Interactive double-click (366–739 tok, Russian + English) | — | **42.1 – 42.8 tok/s** (1st prompt, 70.8% VRAM hits) | — |
| Stochastic sampling (`--temp 0.6`, lossless MTP) | — | **42.4 – 48.2 tok/s** (80–81% MTP acceptance) | — |
| `output.weight` LM head (`417 MB Q6_K`) | — | **2.08 ms** (`200.5 GB/s`, 89.5% peak) | — |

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
.\build\qwen4_engine.exe --serve 8080

# One-click launcher: starts Qwen4 Engine server (port 8080) + opens Unsloth Studio
.\start_unsloth_qwen4.bat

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
| `--pretouch` | off | Block on startup until CPU-resident MoE weights are prefetched into RAM |
| `--no-pretouch` | off | Disable automatic background RAM warmup |
| `--threads <N>` | `8` | CPU MoE worker threads (physical cores) |
| `--vram-reserve <MB>` | `1200` | Physical VRAM headroom reserved for OS/WDDM (via NVML) |
| `--draft <K>` | `1` | MTP speculative draft length (`0` disables MTP) |
| `--no-mtp-shortlist` | off | Evaluate full 248K vocab in MTP draft head instead of 62K shortlist |
| `--think` | off | Enable Qwen4 `<think>` reasoning mode |
| `--temp <F>` | `0.0` | Sampling temperature (`0.0` = greedy; lossless MTP works at any temp) |
| `--profile` | off | Print per-stage `ms/tok` latency breakdown + CUDA-event GPU X-Ray |
| `--verify-moe` | off | Verify AVX2 CPU MoE matches CUDA GPU MoE |
