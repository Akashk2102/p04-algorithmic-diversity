# P04 — Algorithmic Diversity Retrieval for Code Generation

This project implements and evaluates **Algorithmic Diversity Retrieval for Code Generation** on the **NVIDIA OpenCodeReasoning** dataset.

## Architecture & Features

- **Data Cleaning & Leakage Control ([`src/data.py`](src/data.py), [`pipelines/prepare_dataset.py`](pipelines/prepare_dataset.py))**:
  - Removes invalid records and exact duplicates via `clean_and_deduplicate`.
  - Enforces `GroupShuffleSplit` grouped by `problem_id` (70% train / 10% dev / 20% test) with strict **0 overlap** across splits.
- **Dense Embeddings + FAISS + 19 Algorithm Tags ([`src/features.py`](src/features.py))**:
  - Encodes code + problem statements with **Sentence Transformers (`all-MiniLM-L6-v2`)** indexed via **FAISS (`IndexFlatIP`)**, with a TF-IDF fast fallback for offline unit tests.
  - Tags 19 core algorithmic categories (`graph`, `queue_bfs`, `dfs`, `trees`, `backtracking`, `dynamic_programming`, `binary_search`, `sorting`, `greedy`, `two_pointer`, `sliding_window`, `prefix_sum`, `heap`, `hash_map`, `string`, `math`, `bit_manipulation`, `union_find`, plus structural markers).
- **Label Validation ([`pipelines/validate_labels.py`](pipelines/validate_labels.py))**:
  - Audits automated tags against 12 gold-labeled cases (Micro Precision: **0.9048**, Recall: **0.8636**, F1: **0.8837**).
- **Four Retrieval Strategies Under an Equal Prompt-Token Budget ([`src/retrieval.py`](src/retrieval.py))**:
  1. `random`
  2. `semantic` (FAISS nearest-neighbour)
  3. `mmr` (Maximal Marginal Relevance)
  4. `algorithm_aware` (greedy marginal gain balancing target relevance, query algorithm overlap, and pairwise algorithmic redundancy)
- **Evaluation, Metrics & Visualizations ([`src/evaluation.py`](src/evaluation.py), [`pipelines/generate_charts.py`](pipelines/generate_charts.py))**:
  - Computes **Query Algorithm Coverage**, **Recall@K**, **MRR**, **Mean Pairwise Algorithm Similarity**, **Prompt Tokens**, **Retrieval Latency**, and **Multi-Seed Mean/Std** (`seeds: [42, 43, 44]`).
  - Generates Matplotlib/Seaborn charts in `figures/`.
- **Sandboxed Execution Evaluator ([`src/executor.py`](src/executor.py))**:
  - Executes untrusted generated Python in isolated `python -I` subprocesses inside ephemeral temp directories with stripped environment secrets, blocked socket/network calls, restricted filesystem writes, POSIX CPU/memory `rlimit` (on Linux/Unix), and hard 3.0s timeouts.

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
