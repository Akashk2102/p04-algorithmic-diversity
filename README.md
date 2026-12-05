# P04 — Algorithmic Diversity Retrieval for Code Generation

This project implements and evaluates **Algorithmic Diversity Retrieval for Code Generation** on the **NVIDIA OpenCodeReasoning** dataset.

## Architecture & Features

- **Data Cleaning & Leakage Control ([`src/data.py`](src/data.py), [`pipelines/prepare_dataset.py`](pipelines/prepare_dataset.py))**:
  - Removes invalid records and exact duplicates via `clean_and_deduplicate`.
  - Enforces `GroupShuffleSplit` grouped by `problem_id` (70% train / 10% dev / 20% test) with strict **0 overlap** across splits.
- **Dense Embeddings + Vectorized BM25 + 19 Algorithm Tags ([`src/features.py`](src/features.py))**:
  - Encodes code + problem statements with **Sentence Transformers (`all-MiniLM-L6-v2`)** indexed via **FAISS (`IndexFlatIP`)** (with per-seed isolated cache `results/experiment/faiss_cache/seed_<seed>`), plus a TF-IDF fallback for offline unit tests.
  - Builds a zero-dependency vectorized `scipy.sparse` Okapi BM25 index strictly on the `train` split using a code-aware tokenizer (`tokenize_code`) that strips Python/English boilerplate (`def`, `return`, `for`, `in`, `if`, `else`, `None`, `True`, `False`, `len`, `range`, `print`, etc.).
  - Tags 19 core algorithmic categories (`graph`, `queue_bfs`, `dfs`, `trees`, `backtracking`, `dynamic_programming`, `binary_search`, `sorting`, `greedy`, `two_pointer`, `sliding_window`, `prefix_sum`, `heap`, `hash_map`, `string`, `math`, `bit_manipulation`, `union_find`, plus structural markers).
- **Label Validation ([`pipelines/validate_labels.py`](pipelines/validate_labels.py))**:
  - Audits automated tags against 12 gold-labeled cases (Micro Precision: **0.9048**, Recall: **0.8636**, F1: **0.8837**).
- **Six Retrieval Strategies Under an Equal 1,500-Token Budget ([`src/retrieval.py`](src/retrieval.py))**:
  1. `random`
  2. `semantic` (FAISS nearest-neighbour)
  3. `mmr` (Maximal Marginal Relevance)
  4. `algorithm_aware` (greedy marginal gain balancing target relevance, query algorithm overlap, and pairwise algorithmic redundancy)
  5. `hybrid` (train-only BM25 + dense FAISS fused via RRF: `alpha=0.5`, `rrf_k=60`)
  6. `hybrid_rerank` (Stage-1 top-100 BM25+FAISS hybrid candidates $\to$ Stage-2 offline tag + diversity greedy re-ranker under the 1,500-token cap)
- **Dual Evaluation Views, Graded nDCG@K & Visualizations ([`src/evaluation.py`](src/evaluation.py), [`pipelines/generate_charts.py`](pipelines/generate_charts.py))**:
  - Computes **Query Algorithm Coverage**, **Recall@K**, **MRR**, graded **nDCG@K** (grades `0–3` over core tags with budget-filtered `IDCG@K`), **Mean Pairwise Algorithm Similarity**, **Prompt Tokens**, **Stage-1/Re-rank Latency**, and **Multi-Seed Mean/Std** (`seeds: [42, 43, 44]`).
  - Reports both **input-only** metrics (`q["input"]` tags) and **post-retrieval gold-solution** metrics (`gold_*`, using `q["solution"]` tags strictly inside evaluation and never exposed to retrievers) since `227/400` (seed 42), `238/399` (seed 43), and `239/401` (seed 44) test queries have empty `q_core` from `q["input"]` alone.
  - Supports seed-42 `dev`-split tuning (`python -m pipelines.run_experiment --config configs/experiment.yaml --dev-only`), saved to `results/experiment/dev_tuning_table.csv`.
- **Sandboxed Execution Evaluator ([`src/executor.py`](src/executor.py))**:
  - Executes untrusted generated Python in isolated `python -I` subprocesses inside ephemeral temp directories with stripped environment secrets, blocked socket/network calls, restricted filesystem writes, POSIX CPU/memory `rlimit` (on Linux/Unix), and hard 3.0s timeouts.

## 3-Seed Retrieval Benchmark (`all-MiniLM-L6-v2` + BM25, Budget = 1,500 Tokens)

Frozen hybrid config from seed-42 `dev` tuning (`hybrid_fusion: rrf`, `hybrid_alpha: 0.5`, `rrf_k: 60`, `rerank_top_m: 100`), evaluated across **3 seeds (`42, 43, 44`)** in [`results/experiment/baseline_table.csv`](results/experiment/baseline_table.csv) and [`results/experiment/multi_seed_summary.csv`](results/experiment/multi_seed_summary.csv):

| Method | `k` | Recall@K (input) | MRR (input) | nDCG@K (input) | `gold_recall@K` | `gold_mrr` | `gold_ndcg@K` | Pair Sim | Tokens | Stage-1 + Rerank (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_rerank` | 3.99 | 0.3499 ± 0.0082 | 0.3319 ± 0.0061 | 0.1414 ± 0.0039 | **0.7506 ± 0.0091** | 0.8889 ± 0.0095 | 0.2800 ± 0.0120 | 0.2555 ± 0.0040 | 1,393.4 | 3.66 + 2.77 = **6.42** |
| `algorithm_aware` | 4.91 | **0.3910 ± 0.0101** | **0.3837 ± 0.0063** | 0.1276 ± 0.0028 | 0.7242 ± 0.0040 | **0.8901 ± 0.0065** | 0.1932 ± 0.0053 | **0.0154 ± 0.0005** | **1,181.0** | 13.76 + 0.00 = 13.76 |
| `hybrid` | 4.34 | 0.3294 ± 0.0086 | 0.3116 ± 0.0021 | 0.1506 ± 0.0086 | 0.7240 ± 0.0075 | 0.8823 ± 0.0060 | 0.3494 ± 0.0222 | 0.4648 ± 0.0166 | 1,455.2 | 3.95 + 0.00 = 3.95 |
| `semantic` | 4.48 | 0.3279 ± 0.0087 | 0.3117 ± 0.0074 | **0.1543 ± 0.0012** | 0.7391 ± 0.0068 | 0.8796 ± 0.0097 | **0.3602 ± 0.0133** | 0.4588 ± 0.0131 | 1,423.8 | 1.55 + 0.00 = 1.55 |
| `mmr` | 4.86 | 0.3233 ± 0.0138 | 0.3078 ± 0.0107 | 0.0915 ± 0.0011 | 0.7173 ± 0.0136 | 0.8746 ± 0.0112 | 0.1954 ± 0.0096 | 0.0415 ± 0.0047 | 1,252.2 | 8.52 + 0.00 = 8.52 |
| `random` | 4.50 | 0.2380 ± 0.0087 | 0.2187 ± 0.0082 | 0.0929 ± 0.0020 | 0.6598 ± 0.0104 | 0.8474 ± 0.0098 | 0.3051 ± 0.0055 | 0.4192 ± 0.0099 | 1,462.3 | 0.58 + 0.00 = **0.58** |

### Key Tradeoffs & Failure Modes
- **Why `gold_ndcg@K` favors duplicate top-rank hits**: `semantic` (`0.3602`) and `hybrid` (`0.3494`) fill ranks 2–5 with near-duplicate algorithm families (`pair_sim ≈ 0.46`), repeatedly earning graded gains on the same gold tag across all slots. `hybrid_rerank` trades duplicate top-rank density (`0.2800` `gold_ndcg@K`) for the highest `gold_recall@K` (`0.7506`), highest `gold_query_algorithm_coverage` (`1.5267`), and 44.3% lower pairwise redundancy (`0.2555`) at `6.42 ms/query`.
- **Why `hybrid_rerank` averages `k = 3.99` demos at `1,393.4` tokens**: On seed 42, Stage-2 re-ranking operates over the denser top-100 hybrid pool (`469.3` tokens/doc, `2.16` core tags/doc vs. `451.3` and `2.12` across all `train` docs) and selects longer, multi-tag demos (`346.0` tokens/demo and `1.80` core tags/demo vs. `235.0` tokens/demo and `0.72` core tags/demo for full-pool `algorithm_aware`), hitting the 1,500-token cap before 5 demos on `238/400` queries (vs. `134/400` for `semantic` and `21/400` for `algorithm_aware`).
- **BM25 + narrative-story drift when `q_core` is empty**: When `q["input"]` contains no explicit algorithm keywords (`q_core = ∅`), both BM25 and dense embeddings can latch onto shared problem-story nouns (e.g., `"Berland"`, `"cave"`, `"names"`), and Stage-2 diversity promotion can displace a single lucky semantic hit in favor of tag-rich but off-family narrative matches.

## Run

```bash
pip install -r requirements.txt
pytest -q
python -m pipelines.validate_labels
python -m pipelines.run_experiment --config configs/experiment.yaml
python -m pipelines.generate_charts
```

Or run everything at once via the master runner:

```bash
python run_all.py
```

### End-to-End Code Generation & Execution

1. Extract execution cases:
   ```bash
   python -m pipelines.create_execution_cases
   ```
2. Run code generation evaluation:
   - **Local Ollama (`qwen2.5-coder:1.5b`)**:
     ```bash
     ollama run qwen2.5-coder:1.5b
     python -m pipelines.run_codegen_eval --config configs/codegen.yaml
     ```
   - **Gemini API**:
     ```bash
     python -m pipelines.run_codegen_eval --config configs/codegen_gemini.yaml
     ```

Outputs are saved to `results/experiment/`, `results/codegen/`, and `figures/`.
