# CARE-RAG: Calibrated Discourse-Aware Submodular Context Compression and Entropy-Budgeted Retrieval-Augmented Generation for Edge Small Language Models

Official reproducible code, deterministic multi-benchmark dataset manifests, pre-extracted feature shards, raw per-sample prediction logs, statistical significance scripts, and bilingual MDPI *Applied Sciences* LaTeX manuscript sources for **CARE-RAG**.

- **Author**: Yuntian Lan (蓝昀天)
- **Affiliation**: Xi'an Jiaotong-Liverpool University, Suzhou 215123, China (`Yuntian.Lan26@student.xjtlu.edu.cn`)
- **Target Journal**: MDPI *Applied Sciences* (ISSN 2076-3417)
- **Hardware Benchmark Platform**: Apple MacBook Pro (Apple M6 SoC, 32 GB Unified Memory, PyTorch MPS FP16 + Apple MLX 4-bit)

---

## 1. Overview of CARE-RAG

Deploying quantized Small Language Models (SLMs, 1.5B–7B parameters) locally on unified-memory edge workstations enables private, zero-API-cost Retrieval-Augmented Generation (RAG), yet concatenating raw Top-$K$ passages introduces 75%–88% distractor padding and cross-document semantic clones that degrade compact attention heads and inflate quadratic prefill latency.

**CARE-RAG** is a completely training-free, plug-and-play post-retrieval context refinement framework comprising four lightweight synergistic modules:
1. **CEBP (`care_rag/discourse_graph.py`)**: *Coreference-Safe Discourse Anchoring & Two-Step Bipartite Entity-Bridge Propagation* — repairs leading anaphoric pronouns using passage-lead subject glosses during neural scoring and propagates multi-hop salience over an online discourse–entity bipartite graph in `<2 ms`.
2. **QCTS (`care_rag/calibrated_scorer.py`)**: *Empirical Rank-Quantile Calibrated Tri-Signal Evidence Scoring* — aligns Cross-Encoder entailment (`BAAI/bge-reranker-base`), Dense Bi-Encoder cosine similarity (`BAAI/bge-small-en-v1.5`), and rare-entity BM25 salience via scale-invariant rank-quantile and IQR-logistic calibration.
3. **SFLS (`care_rag/submodular_selector.py`)**: *Cost-Normalized Submodular Facility-Location Set Selection* — maximizes a knapsack-constrained monotone facility-location coverage objective regularized by a unit-scaled soft-hinge squared clone penalty.
4. **EBUS (`care_rag/entropy_scheduler.py`)**: *Normalized Shannon-Entropy Dynamic Budgeting & Coherent U-Scheduling* — adapts token budgets $B(q) \in [210, 530]$ according to candidate relevance entropy and multi-hop structural dispersion, scheduling document clusters at primacy and recency boundaries while preserving intra-document sentence chronology.

### Key Empirical Highlights (`N = 1,600` Held-Out Test Queries on 32 GB Apple M6)
- **State-of-the-Art Accuracy & Compression (`Qwen2.5-3B-Instruct-4bit`)**: Achieves **44.00% Macro EM**, **52.74% Macro F1**, and **47.81% Macro SubEM** at **360.4 average context tokens** (**75.4% token reduction** vs. Full Top-$K$ RAG's `1,467.3` tokens), outperforming Full Top-$K$ by `+4.41 F1` ($p = 0.0001$), `LLMLingua-2` by `+8.05 F1` ($p < 0.0001$), and Classic MMR by `+7.63 F1` ($p < 0.0001$) at a **1.46× end-to-end speedup** (`694.7 ms -> 477.2 ms` under unified 3-trial median NNLS `batch_size = 1` hardware calibration).
- **Zero-Shot Cross-SLM Generalization**: Consistent gains across `Qwen2.5-1.5B` (`51.65%` F1, surpassing uncompressed 3B at `52%` of its latency: `363.8 ms` vs. `699.3 ms`), `Llama-3.2-3B` (`58.84%` F1, `+5.99` F1, `1.51×` speedup), and `Qwen2.5-7B` (**60.64% Macro F1**, **2.13× speedup**, `1.36–4.45 GB` peak unified memory).
- **High-Noise Multi-Hop Resilience**: Under 20-passage `MuSiQue` distractor scaling (`2,550.8` tokens), CARE-RAG retains `27.66%` F1 vs. `21.76%` for Full Pool (`+5.90` F1, `+8.00` EM) with **85.4% token compression** (`372.5` tokens) and **2.17× inference speedup** (`1,211.1 ms -> 557.6 ms`).

---

## 2. Repository Structure

```text
Second_RAG_Project/
├── 00_目录结构与文件用途完整说明.md          # Detailed Chinese directory & file guide
├── 00_目录结构与文件用途完整说明.pdf         # Compiled PDF edition of the directory guide
├── README.md                                 # English repository documentation & reproduction guide
├── requirements.txt                          # Pinned Python 3.12 package versions
├── reproduce_pipeline.sh                     # End-to-end one-command reproduction script
├── 01_50_Papers_Analysis/                    # Paper-by-paper deep analysis of 50 RAG/compression papers
│   ├── 50_Papers_Complete_Analysis_CN.md     # Complete 50-paper analytical monograph (>87,000 Chinese chars)
│   ├── 50_Papers_Complete_Analysis_CN.pdf    # Typeset PDF monograph with bookmarks
│   ├── 50_Papers_Suitability_and_DOI_Audit.csv # Suitability & strict 2025-2026 DOI compliance audit matrix
│   ├── volumes/                              # Modular 10-paper analytical volumes (Part 01-10 .. 41-50)
│   └── scripts/                              # PDF extraction, CrossRef verification & compilation scripts
├── 02_Recombined_Datasets/                   # Deterministic 4-benchmark suite (seed=20261202, zero overlap)
│   ├── dataset_split_manifest.json           # SHA-256 checksums & zero Dev/Test overlap verification
│   ├── dev_400_calibration.jsonl             # 4 x 100 calibration split (HotpotQA, 2Wiki, MuSiQue, TriviaQA)
│   ├── test_1600_benchmark.jsonl             # 4 x 400 held-out test split
│   └── noise_stress_subset.jsonl             # 200 full-20-passage 2-4 hop MuSiQue distractor stress split
├── 03_CARE_RAG_Source_Code/                  # Modular Python source code & unit/integrity test suite
│   ├── care_rag/                             # Core CARE-RAG package, B1-B8 baselines, MLX engine & metrics
│   ├── experiments/                          # Step 1-7 reproducible experiment, plotting & LaTeX table scripts
│   └── tests/                                # Pytest mathematical unit tests & raw-log table integrity checks
├── 04_Experimental_Outputs/                  # Pre-extracted feature shards, raw JSONL logs & summary tables
│   ├── feature_shards/                       # Compact compressed NPZ + JSONL shards (<20 MB per shard)
│   ├── raw_predictions/                      # Per-query raw SLM predictions, EM/F1, token & latency logs
│   ├── summary_tables/                       # Aggregated JSON benchmark, ablation, cross-SLM & profiling tables
│   └── logs/                                 # MPS kernel telemetry & Dev-400 calibration grid logs
└── 05_Manuscript_MDPI_Applied_Sciences/      # Bilingual MDPI Applied Sciences LaTeX sources & vector figures
    ├── Definitions/                          # Official MDPI LaTeX class (v6.5e) & ACS BibTeX style
    ├── figures/                              # Pure TikZ diagrams & Python matplotlib vector PDF plots
    ├── references_2025_2026.bib              # 51 live-verified references (82.4% in 2025-2026 + 9 foundational citations, 100% resolving DOIs)
    ├── audit_bibliography_dois.py            # Live CrossRef/DataCite DOI & recency verifier
    ├── manuscript_en_submit.tex              # English submission manuscript (line-numbered `submit` mode)
    ├── manuscript_en_accept.tex              # English clean reading layout (`accept` mode)
    ├── manuscript_cn_submit.tex              # Chinese submission counterpart (`XeLaTeX + ctex`)
    └── manuscript_cn_accept.tex              # Chinese clean reading counterpart (`XeLaTeX + ctex`)
```

---

## 3. Quick Start & Full Reproducibility

### One-Command Reproduction (from Checkpoints, Live MLX Re-Decoding, or Full MPS Recompute)
```bash
git clone https://github.com/AlexSky009/Second_RAG_project.git
cd Second_RAG_project

# Fast verification mode: verify dataset SHA-256 checksums, aggregate pre-computed checkpoints,
# regenerate vector figures & LaTeX tables, and run the full pytest audit suite:
bash reproduce_pipeline.sh

# Live SLM re-evaluation mode: bypass .jsonl checkpoints and re-decode all SLM generations on Apple MLX:
bash reproduce_pipeline.sh --rerun-slm

# Full end-to-end recompute mode: recompute all MPS encoder shards from raw text + re-run MLX SLMs:
bash reproduce_pipeline.sh --full-recompute
```

### Independent Verification & Citation Audit
```bash
export PYTHONPATH="$(pwd)/03_CARE_RAG_Source_Code"

# 1. Verify zero Dev/Test leakage, core mathematical properties, and exact JSONL-to-Table agreement:
.venv/bin/pytest -v 03_CARE_RAG_Source_Code/tests/

# 2. Live-audit all 51 BibTeX references against CrossRef & DataCite APIs (100% valid DOIs, >=80% 2025-2026):
.venv/bin/python 05_Manuscript_MDPI_Applied_Sciences/audit_bibliography_dois.py
```

---

## 4. License & Data Availability

All evaluated benchmarks (*HotpotQA*, *2WikiMultiHopQA*, *MuSiQue*, and *TriviaQA*) and open-weight models (`BAAI/bge-reranker-base`, `BAAI/bge-small-en-v1.5`, `Qwen2.5-Instruct`, `Llama-3.2-Instruct`) remain subject to their respective open-source licenses. Source code and experimental scripts in this repository are released for academic reproducibility and peer review.
