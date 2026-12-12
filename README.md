# Register-Resident Nibble Lookup-Table Tuning (NLT) — v1.0

**Author:** Andrés Sebastián Pirolo (ORCID: 0009-0004-3899-1222)  
**Date:** December 12, 2026  
**Concept DOI:** [10.5281/zenodo.25123171](https://doi.org/10.5281/zenodo.25123171)  

## Overview
This release archives the audited v1.0 manuscript, LaTeX source, vector PDF figures, C++17 AVX2 `vpshufb` full-network autoregressive decode benchmarks, pure-NumPy analytical differentiation scripts, and verified 3-domain / 3-seed audit logs for **Nibble Lookup-Table Tuning (NLT)** across GPT-2 124M (48 linear matrices) and SmolLM2-135M Llama (30 layers, 210 linear matrices).

## Repository Layout
- `Pirolo2026_Nibble_LUT_Tuning_v1.0.pdf` — Compiled v1.0 manuscript (CC BY-NC-ND 4.0)
- `latex/` — Full LaTeX source and vector PDF figures (`fig1`–`fig3`)
- `code/nlt_avx2_interleaved_bench.cpp` — Interleaved median-of-35 C++17 AVX2 decode benchmark for GPT-2 124M & SmolLM2-135M Llama
- `code/nlt_arm_neon_bench.cpp` — Interleaved ARMv8.2-A NEON (`vqtbl1q_s8` + `vdotq_s32`) decode benchmark for Snapdragon 8 Gen 2
- `code/gpt2_avx2_nibble_bench.cpp` — AVX2 `lm_head` benchmark (4-bit `vpshufb` + 2-basin vocabulary pruning)
- `code/audit_gpt2_multiseed.py` — 3-domain, 3-seed GPT-2 124M adaptation audit
- `code/audit_llama_multiseed.py` — 3-domain, 3-seed SmolLM2-135M Llama adaptation audit
- `code/make_nlt_master_and_figures.py` — Consolidates verified logs into master JSON/CSV and regenerates all vector PDF figures
- `data/nlt_verified_master.json` & `data/nlt_verified_summary.csv` — Complete verified numerical outputs

## Quick Reproduction
```bash
# 1. Compile and run full-network C++17 AVX2 decode benchmark (GPT-2 48L + Llama 30L)
g++ -O3 -mavx2 -mfma -std=c++17 code/nlt_avx2_interleaved_bench.cpp -o nlt_avx2_bench
./nlt_avx2_bench nlt_avx2_bench.json

# 2. Run pure-NumPy 3-domain, 3-seed audits (requires pretrained safetensors, WikiText-2, RFC 8446)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 code/audit_gpt2_multiseed.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 code/audit_llama_multiseed.py
```

## Licensing
- **Manuscript (`*.pdf`, `latex/*`):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0).
- **Code & Data (`code/*`, `data/*`):** PolyForm Noncommercial License 1.0.0 (`LICENSE_POLYFORM_NONCOMMERCIAL_1.0.0.txt`). Free solely for academic research, public institutions, and non-profit entities. Any commercial use strictly requires a paid commercial license and written authorization from Andrés Sebastián Pirolo (`lctrnc1@gmail.com`).
