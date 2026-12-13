# Register-Resident Nibble Lookup-Table Tuning (NLT) — v3.0

**Author:** Andrés Sebastián Pirolo (Independent Researcher, Merlo, Buenos Aires Province, Argentina)  
**ORCID:** https://orcid.org/0009-0004-3899-1222  
**Contact:** lctrnc1@gmail.com  
**Concept DOI:** https://doi.org/10.5281/zenodo.25123171  
**Version:** v3.0 (December 13, 2026 — Seven-Lab Mobile Silicon, Big-First SpinPool, Per-Block Activation Scaling & L1D/L2 MESI-K64 Cache-Hierarchy Duality Release)

## Overview
Nibble Lookup-Table Tuning (NLT) freezes all 4-bit weight nibble indices and optimizes exclusively the 16-entry per-matrix dequantization tables resident in SIMD vector registers (`vpshufb` on x86-64 AVX2; `vqtbl1q_s8` + `vdotq_s32` on ARMv8.2-A NEON). Complete INT8 adapters occupy **0.94 KB to 4.10 KB** (<6.5% of a 64 KB L1D cache) and execute with **0.00% inner-loop latency overhead**.

## What's New in v3.0
- **Seven-Lab Live Smartphone Verification (8 Models across Samsung Galaxy Z Fold 5 & Galaxy Z Fold 8, ARMv8.2-A NEON+DOTPROD):**
  - **OpenAI `GPT-2 124M` (Fold 5):** `960 B` (0.94 KB, 1.46% L1D), `35.66 tok/s` end-to-end (1T), `4.22–6.30 µs` live hot-swap (`code/chat_gpt2_nlt_neon.cpp`).
  - **HuggingFace `SmolLM2-135M` (Fold 5):** `4,200 B` (4.10 KB, 6.41% L1D), `355.55 tok/s` GEMV (1T), `+0.00%` overhead (`code/nlt_arm_neon_bench.cpp`).
  - **Andrej Karpathy `nanochat-d20` 561M (Fold 5):** `2,400 B` (2.34 KB, 3.66% L1D), `29.11 tok/s` end-to-end (4T, Group-64), **2.50 ns L1D vs 67.04 ns DRAM (26.8x)** (`code/chat_nanochat_d20_nlt_neon.cpp`).
  - **Alibaba `Qwen2.5-0.5B-Instruct` 494M (Fold 5):** `3,360 B` (3.28 KB, 5.13% L1D), `30.90 tok/s` end-to-end (4T) (`code/chat_qwen25_05b_nlt_neon.cpp`) + zero-dependency C++17 on-device Theorem 1 backprop in `61.7 s` (`101.34 -> 62.35` held-out PPL, `code/train_nlt_qwen05_neon.cpp`).
  - **Meta `Llama-3.2-1B-Instruct` 1.24B (Fold 5):** `2,240 B` (2.19 KB, 3.42% L1D), `22.63 tok/s` end-to-end (4T, Group-64), **1.43 ns L1D vs 41.59 ns DRAM (29.1x)** (`code/chat_llama32_1b_nlt_neon.cpp`).
  - **Alibaba `Qwen2.5-1.5B-Instruct` 1.54B (Fold 5):** `3,920 B` (3.83 KB, 5.98% L1D), `15.81 tok/s` end-to-end (4T), **3.17 ns L1D vs 81.34 ns DRAM (25.6x)** (`code/chat_qwen25_15b_nlt_neon.cpp`).
  - **Google DeepMind `Gemma-3-1B-IT` 1.00B (Fold 8):** `3,640 B` (3.55 KB, 5.55% L1D), `7.8 s` quant, `0.7 s` `.nltcache` boot, **`55.49–57.58 tok/s`** (6T Big-First `SpinPool` + `MESI-K64`, **2.68x–2.86x** over 4T unpinned `20.10–21.46 tok/s`), **0.96 ns L1D vs 34.57 ns DRAM (36.0x)** (`code/chat_gemma3_1b_nlt_mesi.cpp`, plus ablation baselines `code/chat_gemma3_1b_nlt_neon.cpp` and `code/chat_gemma3_1b_nlt_spinpool.cpp`).
  - **DeepSeek `DeepSeek-R1-Distill-Qwen-1.5B` 1.78B (Fold 8):** `3,920 B` (3.83 KB, 5.98% L1D), `30.6 s` quant, `1.2 s` `.nltcache` boot, **`43.78 tok/s`** (6T Big-First `SpinPool` + `MESI-K64`), **0.98 ns L1D vs 35.53 ns DRAM (36.4x)**, live `<think>` reasoning controls (`/think`, `/temp`, `/reseed`, `/cache`, `/load`), solving both Kahneman CRT puzzles (`$0.05` bat-and-ball and day `47` lily-pad) cleanly on-device (`code/chat_deepseek_r1_15b_nlt_mesi.cpp`).
- **Big-First Persistent `SpinPool` Runtime:** Pins worker threads in reverse core order (`7,6,5,4,3,2`) to big.LITTLE Prime/Performance cores with `std::atomic` spin barriers and shared activation quantization, delivering a **2.68x–2.86x** real-world decode speedup on Galaxy Z Fold 8.
- **Per-Block Group-64 Activation Scaling (`x_blk_sc[b]`):** Quantizes activations per 64-element block aligned with Group-64 weights at zero extra `.nltcache` storage cost, eliminating MLP `down_proj` SiLU outlier distortion on reasoning models (`DeepSeek-R1-Distill-Qwen-1.5B`).
- **L1D/L2 Cache-Hierarchy Duality (`MESI-K64` + `SHAKE-256`):** Pairs private L1D-resident NLT decode with a 4-slot shared-L2 MESI cache-coherence physical entropy seeder (`K=64` handoffs/sample, NIST SP 800-90B `RCT`/`APT` health checks + FIPS-202 `SHAKE-256`), harvesting `4,098` samples in `3.01–3.34 ms` (`63.1%–75.4%` physical handoffs) at boot or on demand via `/reseed`.

## Compilation on ARMv8.2-A (Android Termux / Cxxdroid)
```bash
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_gemma3_1b_nlt_mesi.cpp -o chat_gemma3_mesi
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_deepseek_r1_15b_nlt_mesi.cpp -o chat_deepseek_r1_mesi
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_llama32_1b_nlt_neon.cpp -o chat_llama32
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/chat_nanochat_d20_nlt_neon.cpp -o chat_nanochat
clang++ -O3 -march=armv8.2-a+dotprod -std=c++17 -pthread code/train_nlt_qwen05_neon.cpp -o train_nlt_qwen05
```

## Licensing
- **Manuscript (`Pirolo2026_Nibble_LUT_Tuning_v3.0.pdf`):** CC BY-NC-ND 4.0
- **Source Code, Benchmarks & Data:** PolyForm Noncommercial License 1.0.0 (`LICENSE_POLYFORM_NONCOMMERCIAL_1.0.0.txt`). Commercial use requires prior written authorization and a commercial license from Andrés Sebastián Pirolo (`lctrnc1@gmail.com`).
