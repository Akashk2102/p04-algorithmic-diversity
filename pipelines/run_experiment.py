from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import yaml
import pandas as pd
from src.data import clean_and_deduplicate, group_split, load_jsonl, normalize_record
from src.evaluation import mrr_score, recall_at_k
from src.features import FeatureStore, jaccard
from src.retrieval import estimate_demo_tokens

METHODS = ("random", "semantic", "mmr", "algorithm_aware")


def _filter_by_budget(pool: list[int], doc_tokens: list[int], used: int, selected: list[int], max_tokens: int | None):
    if max_tokens is None:
        return pool
    fitting = [i for i in pool if used + doc_tokens[i] <= max_tokens]
    if fitting or selected:
        return fitting
    return [min(pool, key=lambda i: doc_tokens[i])] if pool else []


def retrieve_all(train, query, features, doc_tokens, k, lam, seed, max_prompt_tokens=None):
    pool = list(range(len(train)))
    rng = random.Random(seed)

    selections = {}
    timings = {}

    # 1. Random Retrieval (under equal prompt-token budget)
    start = time.perf_counter()
    shuffled = pool.copy()
    rng.shuffle(shuffled)
    if max_prompt_tokens is None:
        selections["random"] = shuffled[: min(k, len(shuffled))]
    else:
        sel, used = [], 0
        for i in shuffled:
            if len(sel) >= k:
                break
            if used + doc_tokens[i] <= max_prompt_tokens or not sel:
                sel.append(i)
                used += doc_tokens[i]
        selections["random"] = sel
    timings["random"] = (time.perf_counter() - start) * 1000

    # 2. Semantic Retrieval (FAISS dense index or TF-IDF cosine similarity)
    start = time.perf_counter()
    rel = features.semantic_scores(query["input"])
    ranked = sorted(pool, key=lambda i: rel[i], reverse=True)
    if max_prompt_tokens is None:
        selections["semantic"] = ranked[:k]
    else:
        sel, used = [], 0
        for i in ranked:
            if len(sel) >= k:
                break
            if used + doc_tokens[i] <= max_prompt_tokens or not sel:
                sel.append(i)
                used += doc_tokens[i]
        selections["semantic"] = sel
    timings["semantic"] = (time.perf_counter() - start) * 1000

    qtags = features.query_tags(query["input"])

    def greedy(use_tags: bool, use_sum_redundancy: bool, lambda_weight: float):
        remaining = pool.copy()
        selected = []
        used = 0
        while remaining and len(selected) < k:
            candidates = _filter_by_budget(remaining, doc_tokens, used, selected, max_prompt_tokens)
            if not candidates:
                break

            def score(i):
                relevance = float(rel[i])
                if use_tags:
                    relevance = 0.75 * relevance + 0.25 * jaccard(features.tags[i], qtags)
                if use_sum_redundancy:
                    redundancy = sum(features.algorithm_similarity(i, j) for j in selected)
                else:
                    redundancy = max((features.algorithm_similarity(i, j) for j in selected), default=0.0)
                return relevance - lambda_weight * redundancy

            best = max(candidates, key=score)
            selected.append(best)
            used += doc_tokens[best]
            remaining.remove(best)
        return selected

    # 3. MMR (Maximal Marginal Relevance: max pairwise redundancy)
    start = time.perf_counter()
    selections["mmr"] = greedy(use_tags=False, use_sum_redundancy=False, lambda_weight=lam)
    timings["mmr"] = (time.perf_counter() - start) * 1000

    # 4. Algorithm-aware (Proposed: semantic + query tag relevance + sum pairwise redundancy)
    start = time.perf_counter()
    selections["algorithm_aware"] = greedy(use_tags=True, use_sum_redundancy=True, lambda_weight=lam)
    timings["algorithm_aware"] = (time.perf_counter() - start) * 1000

    return selections, timings


def metrics(train, query, features, selected):
    tags = [features.tags[i] for i in selected]
    qtags = features.query_tags(query["input"])
    union = set().union(*tags) if tags else set()
    sims = [jaccard(tags[a], tags[b]) for a in range(len(tags)) for b in range(a + 1, len(tags))]
    return {
        "algorithm_coverage": len(union),
        "query_algorithm_coverage": len(union & qtags),
        "recall_at_k": recall_at_k(qtags, tags),
        "mrr": mrr_score(qtags, tags),
        "mean_pair_algorithm_similarity": sum(sims) / len(sims) if sims else 0.0,
        "prompt_tokens": sum(len((train[i]["input"] + "\n" + train[i]["solution"]).split()) for i in selected),
    }


def _run_ablation(train, test, features, doc_tokens, k, max_prompt_tokens, lam_default):
    rows_out = []
    variants = [
        ("full_algorithm_aware", True, True, lam_default),
        ("diversity_only", False, True, lam_default),
        ("lambda_0.00_no_diversity", True, True, 0.0),
        ("lambda_0.35", True, True, 0.35),
        ("lambda_0.65", True, True, 0.65),
        ("lambda_0.95", True, True, 0.95),
    ]
    pool_all = list(range(len(train)))
    for q in test:
        rel = features.semantic_scores(q["input"])
        qtags = features.query_tags(q["input"])
        for vname, use_tags, use_sum, lam in variants:
            remaining = pool_all.copy()
            selected = []
            used = 0
            while remaining and len(selected) < k:
                candidates = _filter_by_budget(remaining, doc_tokens, used, selected, max_prompt_tokens)
                if not candidates:
                    break

                def score(i):
                    r = float(rel[i])
                    if use_tags:
                        r = 0.75 * r + 0.25 * jaccard(features.tags[i], qtags)
                    pen = sum(features.algorithm_similarity(i, j) for j in selected) if use_sum else 0.0
                    return r - lam * pen

                best = max(candidates, key=score)
                selected.append(best)
                used += doc_tokens[best]
                remaining.remove(best)
            res = metrics(train, q, features, selected)
            rows_out.append({"query_id": q["id"], "variant": vname, **res})
    return pd.DataFrame(rows_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    raw = [normalize_record(r, i) for i, r in enumerate(load_jsonl(cfg["data"]["path"], cfg["data"].get("limit")))]
    rows, clean_stats = clean_and_deduplicate(raw)

    if len(rows) < 8:
        raise SystemExit("Need at least 8 valid records.")

    ret_cfg = cfg["retrieval"]
    eval_cfg = cfg["evaluation"]
    backend = ret_cfg.get("backend", "tfidf")
    emb_model = ret_cfg.get("embedding_model", "all-MiniLM-L6-v2")
    max_prompt_tokens = ret_cfg.get("max_prompt_tokens")
    seeds = ret_cfg.get("seeds") or [ret_cfg.get("seed", 42)]
    k = int(ret_cfg["k"])
    lam = float(ret_cfg["lambda_diversity"])

    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)

    all_records = []
    seed_summaries = []
    primary_split_data = None

    for s_idx, seed in enumerate(seeds):
        train, dev, test = group_split(rows, eval_cfg["test_size"], eval_cfg["dev_size"], seed)
        cache_dir = out / "faiss_cache" if backend == "faiss" and s_idx == 0 else None
        features = FeatureStore(train, backend=backend, embedding_model=emb_model, cache_dir=cache_dir)
        features.warm_queries([q["input"] for q in test])
        doc_tokens = [estimate_demo_tokens(r) for r in train]

        if s_idx == 0:
            primary_split_data = (train, dev, test, features, doc_tokens)

        seed_records = []
        for qi, q in enumerate(test):
            selections, timings = retrieve_all(
                train, q, features, doc_tokens, k, lam, seed + qi, max_prompt_tokens=max_prompt_tokens
            )
            for method, selected in selections.items():
                rec = {
                    "seed": seed,
                    "query_id": q["id"],
                    "problem_id": q["problem_id"],
                    "method": method,
                    "k": len(selected),
                    "retrieval_ms": timings[method],
                    **metrics(train, q, features, selected),
                }
                seed_records.append(rec)
                all_records.append(rec)

        df_seed = pd.DataFrame(seed_records)
        seed_sum = df_seed.groupby("method", as_index=False).mean(numeric_only=True)
        seed_sum["seed"] = seed
        seed_summaries.append(seed_sum)

    df = pd.DataFrame(all_records)
    df.to_csv(out / "baseline_results.csv", index=False)

    # Multi-seed mean & std across runs (or single run if 1 seed configured)
    seed_df = pd.concat(seed_summaries, ignore_index=True)
    seed_df.to_csv(out / "multi_seed_runs.csv", index=False)

    summary = df.groupby("method", as_index=False).mean(numeric_only=True).drop(columns=["seed"], errors="ignore")
    summary.to_csv(out / "baseline_table.csv", index=False)

    if len(seeds) > 1:
        multi_stats = seed_df.groupby("method", as_index=False).agg(
            recall_at_k_mean=("recall_at_k", "mean"),
            recall_at_k_std=("recall_at_k", "std"),
            mrr_mean=("mrr", "mean"),
            mrr_std=("mrr", "std"),
            query_algorithm_coverage_mean=("query_algorithm_coverage", "mean"),
            query_algorithm_coverage_std=("query_algorithm_coverage", "std"),
            pair_sim_mean=("mean_pair_algorithm_similarity", "mean"),
            pair_sim_std=("mean_pair_algorithm_similarity", "std"),
            prompt_tokens_mean=("prompt_tokens", "mean"),
            retrieval_ms_mean=("retrieval_ms", "mean"),
        )
        multi_stats.to_csv(out / "multi_seed_summary.csv", index=False)

    # Ablation on primary split (diversity_only + lambda sweep)
    train, dev, test, features, doc_tokens = primary_split_data
    ab_df = _run_ablation(train, test, features, doc_tokens, k, max_prompt_tokens, lam)
    ab_df.to_csv(out / "ablation_raw.csv", index=False)
    ab_summary = ab_df.groupby("variant", as_index=False).mean(numeric_only=True)
    ab_summary.to_csv(out / "ablation_table.csv", index=False)

    # EDA & Leakage Report
    eda = pd.DataFrame(rows)
    eda_report = {
        "cleaning": clean_stats,
        "backend": backend,
        "embedding_model": emb_model if backend == "faiss" else "tfidf",
        "max_prompt_tokens": max_prompt_tokens,
        "seeds": seeds,
        "records": len(rows),
        "unique_problem_ids": int(eda.problem_id.nunique()),
        "duplicate_problem_ids": int(eda.problem_id.duplicated().sum()),
        "sources": eda.source.value_counts(dropna=False).to_dict(),
        "difficulties": eda.difficulty.value_counts(dropna=False).to_dict(),
        "avg_input_tokens": float(eda.input.str.split().str.len().mean()),
        "avg_solution_tokens": float(eda.solution.str.split().str.len().mean()),
        "split_sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
        "split_problem_id_overlap": {
            a_b: len(set(r["problem_id"] for r in a) & set(r["problem_id"] for r in b))
            for a_b, a, b in [("train_test", train, test), ("train_dev", train, dev), ("dev_test", dev, test)]
        },
    }
    (out / "eda_and_leakage.json").write_text(json.dumps(eda_report, indent=2), encoding="utf-8")

    print("=== Baseline Table ===")
    print(summary.to_string(index=False))
    print("\n=== Ablation Summary ===")
    print(ab_summary.to_string(index=False))
    print(f"\nResults saved to: {out}")


if __name__ == "__main__":
    main()
