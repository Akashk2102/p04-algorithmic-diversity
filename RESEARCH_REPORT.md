# P04 — Algorithmic Diversity Retrieval for Code Generation
## Research Project Report & Evidence Dossier

**Dataset:** NVIDIA OpenCodeReasoning (`nvidia/OpenCodeReasoning`, split_0, 2,000 cleaned records)  
**Embedding & Vector Index:** Sentence Transformers (`all-MiniLM-L6-v2`) + FAISS (`IndexFlatIP`)  
**Prompt-Token Budget:** Equal 1,500-token cap across all four retrieval strategies (`k <= 5`, `lambda = 0.65`)  
**Code Generator:** Local Ollama (`qwen2.5-coder:1.5b`)  

---

## 1. Executive Summary

In few-shot code generation, standard semantic nearest-neighbour retrieval often returns demonstrations that cluster around the same algorithmic pattern, wasting finite prompt budget. This project implements and evaluates **Algorithm-Aware Diversity Retrieval**, balancing semantic relevance and target algorithm tag alignment against pairwise algorithmic redundancy under an equal prompt-token budget.

All required deliverables are implemented and verified:
1. **Dataset Cleaning, EDA & Leakage Controls**: Exact deduplication and `problem_id`-grouped splits (`train=1,397`, `dev=203`, `test=400`) with **0** overlap across splits ([`results/experiment/eda_and_leakage.json`](file:///c:/projects/LLM/Project_04/results/experiment/eda_and_leakage.json)).
2. **Label Validation**: Audited automated regex/AST algorithm tags across 19 categories against 12 gold cases — achieving **Micro Precision = 0.9048**, **Recall = 0.8636**, **F1 = 0.8837** ([`results/experiment/tag_validation_report.json`](file:///c:/projects/LLM/Project_04/results/experiment/tag_validation_report.json)).
3. **FAISS Dense Embeddings + 4 Retrieval Methods**: `random`, `semantic` (FAISS), `mmr`, and `algorithm_aware` all constrained to `max_prompt_tokens = 1500`.
4. **Multi-Seed Evaluation (`seeds: [42, 43, 44]`) & IR Metrics**: Measured `Recall@K`, `MRR`, `Query Algorithm Coverage`, pairwise redundancy, prompt tokens, and retrieval latency.
5. **Ablation Sweep**: Evaluates `diversity_only` (no query tag weight) and `lambda in {0.00, 0.35, 0.65, 0.95}`.
6. **Hardened Execution Sandbox & Code Generation**: Evaluates `qwen2.5-coder:1.5b` inside `python -I` isolated subprocesses with blocked sockets, restricted temp-dir file writes, stripped env secrets, and 3s timeouts.
7. **Visualizations**: Matplotlib/Seaborn figures generated automatically via [`pipelines/generate_charts.py`](file:///c:/projects/LLM/Project_04/pipelines/generate_charts.py).

---

## 2. Multi-Seed Retrieval Results (`all-MiniLM-L6-v2` + FAISS, `max_prompt_tokens=1500`)

Averaged across **3 random seeds (`42, 43, 44`) x 400 test queries = 1,200 queries per method** ([`results/experiment/baseline_table.csv`](file:///c:/projects/LLM/Project_04/results/experiment/baseline_table.csv), [`results/experiment/multi_seed_summary.csv`](file:///c:/projects/LLM/Project_04/results/experiment/multi_seed_summary.csv)):

| Method | Recall@K (mean ± std) | MRR (mean ± std) | Query Alg. Coverage | Mean Pairwise Similarity | Prompt Tokens | Retrieval (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algorithm-Aware (Proposed)** | **0.3910 ± 0.0101** | **0.3837 ± 0.0063** | **0.4775 ± 0.0188** | **0.0154 ± 0.0005** | **1,180.96** | 36.61 ms |
| **Semantic (FAISS)** | 0.3279 ± 0.0087 | 0.3117 ± 0.0074 | 0.3992 ± 0.0069 | 0.4588 ± 0.0131 | 1,423.82 | 4.24 ms |
| **MMR** | 0.3233 ± 0.0138 | 0.3078 ± 0.0107 | 0.3933 ± 0.0170 | 0.0415 ± 0.0047 | 1,252.18 | 27.42 ms |
| **Random** | 0.2380 ± 0.0087 | 0.2187 ± 0.0082 | 0.2708 ± 0.0127 | 0.4191 ± 0.0099 | 1,462.27 | **1.08 ms** |

### Key Findings:
- **Redundancy Reduction**: Algorithm-Aware cuts pairwise algorithmic similarity by **96.6%** relative to FAISS Semantic retrieval (`0.4588 -> 0.0154`) and by **62.9%** relative to MMR (`0.0415 -> 0.0154`).
- **Highest Relevance Alignment**: Under the equal 1,500-token cap, Algorithm-Aware achieves the highest `Recall@K` (**0.3910**, +19.2% relative over Semantic) and highest `MRR` (**0.3837**, +23.1% relative over Semantic).
- **Token Budget Efficiency**: Algorithm-Aware stays well below the 1,500-token cap (`1,180.96` tokens vs. `1,423.82` for Semantic).

---

## 3. Ablation Study (`seed=42`, FAISS, Budget=1500)

Measured in [`results/experiment/ablation_table.csv`](file:///c:/projects/LLM/Project_04/results/experiment/ablation_table.csv):

| Variant | Alg. Coverage | Query Alg. Coverage | Recall@K | MRR | Pairwise Similarity | Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `diversity_only` (no query tags) | 6.320 | 0.3700 | 0.3038 | 0.2984 | 0.0252 | 1,190.37 |
| `lambda_0.00_no_diversity` | 6.640 | 0.4950 | 0.4050 | 0.3925 | 0.4862 | 1,372.72 |
| `lambda_0.35` | **6.863** | **0.4975** | **0.4075** | **0.3945** | 0.0485 | 1,240.19 |
| `lambda_0.65` (`full_algorithm_aware`) | 5.855 | 0.4925 | 0.4025 | 0.3908 | 0.0156 | 1,155.60 |
| `lambda_0.95` | 5.138 | 0.4750 | 0.3913 | 0.3873 | **0.0053** | **1,111.73** |

---

## 4. End-to-End Code Generation & Execution (`qwen2.5-coder:1.5b`, FAISS, Budget=1500)

Evaluated over 10 held-out test problems with extracted test suites ([`results/codegen/execution_accuracy_table.csv`](file:///c:/projects/LLM/Project_04/results/codegen/execution_accuracy_table.csv), [`results/codegen/error_taxonomy.csv`](file:///c:/projects/LLM/Project_04/results/codegen/error_taxonomy.csv)):

| Method | Execution Accuracy | Avg Prompt Tokens | Retrieval (ms) | Generation (ms) | Passed | Runtime Error | Wrong Answer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algorithm-Aware** | **0.20** | **1,221.6** | 128.25 | 8,291.1 | 2 | 5 | 3 |
| **MMR** | **0.20** | 1,289.4 | 124.47 | **8,109.7** | 2 | 4 | 4 |
| **Semantic (FAISS)** | **0.20** | 1,339.1 | 107.71 | 9,276.6 | 2 | 4 | 4 |
| **Random** | **0.20** | 1,351.0 | **0.91** | 22,077.2 | 2 | 5 | 3 |

---

## 5. Visualizations & Tests

- **Charts Generated in [`figures/`](file:///c:/projects/LLM/Project_04/figures/)**: `fig_baseline_comparison.png`, `fig_ablation_study.png`, `fig_efficiency_tokens.png`, `fig_error_taxonomy.png`.
- **Automated Tests (`pytest -q`)**: **13/13 tests passing** (covering algorithmic tags, deduplication, equal token budgets, Recall@K/MRR, FAISS index search, prompt building, code extraction, and sandbox security blocks).

---

## 6. Limitations

1. **Regex/AST Heuristic Tagging**: Auditing against 12 gold cases revealed occasional edge cases (e.g. case-sensitive `Counter` vs lowercase patterns, and substring collisions such as `"subset"` matching `backtracking`). Deep neural algorithm classifiers remain future work.
2. **OS Sandbox Scope on Windows**: The Python executor uses `-I` isolated mode, stripped environment variables, temp-directory isolation, socket monkeypatching, and restricted file writes; strict kernel-level `rlimit` CPU/memory caps apply on POSIX (Linux/Colab), whereas production multi-tenant deployment should run inside Docker/gVisor containers.
3. **Small Codegen Evaluation Slice**: Downstream LLM code execution ran on `max_queries=10` using a compact local `1.5B` model; larger API or 32B+ models and full judge test suites are needed for high-confidence pass-rate separation.
