# Register-Resident Nibble Lookup-Table Tuning (NLT) — v2.0

**Author:** Andrés Sebastián Pirolo (Independent Researcher, Merlo, Buenos Aires Province, Argentina)  
**ORCID:** https://orcid.org/0009-0004-3899-1222  
**Contact:** lctrnc1@gmail.com  
**Concept DOI:** https://doi.org/10.5281/zenodo.25123171  
**Version:** v2.0 (December 12, 2026 — Cross-Lab Mobile Silicon & On-Device Backpropagation Release)

## Overview
Nibble Lookup-Table Tuning (NLT) freezes all 4-bit weight nibble indices and optimizes exclusively the 16-entry per-matrix dequantization tables resident in SIMD vector registers (`vpshufb` on x86-64 AVX2; `vqtbl1q_s8` + `vdotq_s32` on ARMv8.2-A NEON). Complete INT8 adapters occupy **0.94 KB to 4.10 KB** (<6.5% of a 64 KB L1D cache) and execute with **0.00% inner-loop latency overhead**.

## What's New in v2.0
- **Five-Lab Live Smartphone Verification (Samsung Galaxy Z Fold 5, Snapdragon 8 Gen 2, ARMv8.2-A NEON+DOTPROD):**
  - **OpenAI `GPT-2 124M`**: `960 B` (0.94 KB, 1.46% L1D), `35.66 tok/s` end-to-end (1T), `4.22 µs` live hot-swap (`code/chat_gpt2_nlt_neon.cpp`).
  - **HuggingFace `SmolLM2-135M`**: `4.10 KB` (6.41% L1D), `355.55 tok/s` GEMV (1T), `+0.00%` overhead (`code/nlt_arm_neon_bench.cpp`).
  - **Andrej Karpathy `nanochat-d20` (561M)**: `2,400 B` (2.34 KB, 3.66% L1D), `29.11 tok/s` end-to-end (4T, Group-64), **2.50 ns L1D vs 67.04 ns DRAM (26.8x)** (`code/chat_nanochat_d20_nlt_neon.cpp`).
  - **Alibaba `Qwen2.5-0.5B-Instruct` (494M)**: `3,360 B` (3.28 KB, 5.13% L1D), `30.90 tok/s` end-to-end (4T) (`code/chat_qwen25_05b_nlt_neon.cpp`).
  - **Meta `Llama-3.2-1B-Instruct` (1.24B)**: `2,240 B` (2.19 KB, 3.42% L1D), `22.63 tok/s` end-to-end (4T, Group-64), **1.43 ns L1D vs 41.59 ns DRAM (29.1x)** (`code/chat_llama32_1b_nlt_neon.cpp`).
  - **Alibaba `Qwen2.5-1.5B-Instruct` (1.54B)**: `3,920 B` (3.83 KB, 5.98% L1D), `15.81 tok/s` end-to-end (4T), **3.17 ns L1D vs 81.34 ns DRAM (25.6x)** (`code/chat_qwen25_15b_nlt_neon.cpp`).
- **Group-64 Block-Scaled NLT:** Cuts 4-bit weight L2 reconstruction error from 18.73% (per-row) to 11.53% on Llama-3.2-1B while preserving the exact `20M`-byte L1D-resident adapter footprint.
- **Zero-Dependency C++17 On-Device Backpropagation (`code/train_nlt_qwen05_neon.cpp`):** Exact Theorem 1 index-scatter backpropagation running natively on Android (61.7 s on Fold 5, reducing held-out PPL from 101.34 to 62.35, saving a 3,360-byte `.nlt` adapter).

## Compilation on ARMv8.2-A (Android Termux / Cxxdroid)
```bash
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_llama32_1b_nlt_neon.cpp -o chat_llama32
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_nanochat_d20_nlt_neon.cpp -o chat_nanochat
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/train_nlt_qwen05_neon.cpp -o train_nlt_qwen05
```

## Licensing
- **Manuscript (`Pirolo2026_Nibble_LUT_Tuning_v2.0.pdf`):** CC BY-NC-ND 4.0
- **Source Code, Benchmarks & Data:** PolyForm Noncommercial License 1.0.0 (`LICENSE_POLYFORM_NONCOMMERCIAL_1.0.0.txt`). Commercial use requires prior written authorization and a commercial license from Andrés Sebastián Pirolo (`lctrnc1@gmail.com`).
