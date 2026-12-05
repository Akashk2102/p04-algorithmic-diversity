from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import yaml
import pandas as pd
from src.data import clean_and_deduplicate, group_split, load_jsonl, normalize_record
from src.evaluation import budget_eligible_pool_tags, set_metrics
from src.features import FeatureStore, jaccard
from src.retrieval import Retriever, estimate_demo_tokens

METHODS = ("random", "semantic", "mmr", "algorithm_aware", "hybrid", "hybrid_rerank")


def _query_without_solution(row: dict) -> dict:
    """Strip solution before passing a query to any retriever or re-ranker."""
    return {"id": row["id"], "problem_id": row["problem_id"], "input": row["input"]}


def _evaluate_split(
    train: list[dict],
    queries: list[dict],
    retriever: Retriever,
    seed: int,
    include_hybrid: bool = True,
) -> list[dict]:
    eligible_tags = budget_eligible_pool_tags(
        retriever.features,
        doc_tokens=retriever.doc_tokens,
        max_prompt_tokens=retriever.max_prompt_tokens,
    )
    records = []
    for qi, q in enumerate(queries):
        q_safe = _query_without_solution(q)
        selections, timings = retriever.retrieve_all_timed(
            q_safe, seed_offset=qi, include_hybrid=include_hybrid
        )
        for method, selected in selections.items():
            m = set_metrics(
                train,
                retriever.features,
                0,
                selected,
                query_row=q,
                doc_tokens=retriever.doc_tokens,
                max_prompt_tokens=retriever.max_prompt_tokens,
                k=retriever.k,
                eligible_tags=eligible_tags,
            )
            records.append({
                "seed": seed,
                "query_id": q["id"],
                "problem_id": q["problem_id"],
                "method": method,
                "k": len(selected),
                "stage1_ms": timings[method]["stage1_ms"],
                "rerank_ms": timings[method]["rerank_ms"],
                "retrieval_ms": timings[method]["retrieval_ms"],
                **m,
            })
    return records


def run_dev_sweep(
    train: list[dict],
    dev: list[dict],
    features: FeatureStore,
    doc_tokens: list[int],
    k: int,
    lam: float,
    seed: int,
    max_prompt_tokens: int | None,
) -> pd.DataFrame:
    """Sweep hybrid fusion mode, alpha/rrf_k, and rerank_top_m strictly on the dev split."""
    features.warm_queries([q["input"] for q in dev])
    eligible_tags = budget_eligible_pool_tags(
        features, doc_tokens=doc_tokens, max_prompt_tokens=max_prompt_tokens
    )

    grid: list[tuple[str, float, int, int]] = []
    for fusion in ("rrf", "minmax"):
        rrf_ks = (20, 60) if fusion == "rrf" else (60,)
        for rrf_k in rrf_ks:
            for alpha in (0.3, 0.5, 0.7):
                for top_m in (25, 50, 100):
                    grid.append((fusion, alpha, rrf_k, top_m))

    rows_out = []
    for fusion, alpha, rrf_k, top_m in grid:
        retriever = Retriever(
            train,
            k=k,
            lambda_diversity=lam,
            seed=seed,
            max_prompt_tokens=max_prompt_tokens,
            features=features,
            hybrid_fusion=fusion,
            hybrid_alpha=alpha,
            rrf_k=rrf_k,
            rerank_top_m=top_m,
        )
        for q in dev:
            q_safe = _query_without_solution(q)
            t0 = time.perf_counter()
            hyb_scores = features.hybrid_scores(
                q_safe["input"], alpha=alpha, fusion=fusion, rrf_k=rrf_k
            )
            hyb_ranked = sorted(range(len(train)), key=lambda i: hyb_scores[i], reverse=True)
            hyb_sel = retriever._pack_ranked(hyb_ranked)
            hyb_ms = (time.perf_counter() - t0) * 1000

            rr_sel, rr_timings = retriever.hybrid_rerank(q_safe, return_timings=True)

            for method, sel, timings in (
                ("hybrid", hyb_sel, {"stage1_ms": hyb_ms, "rerank_ms": 0.0, "retrieval_ms": hyb_ms}),
                ("hybrid_rerank", rr_sel, rr_timings),
            ):
                m = set_metrics(
                    train,
                    features,
                    0,
                    sel,
                    query_row=q,
                    doc_tokens=doc_tokens,
                    max_prompt_tokens=max_prompt_tokens,
                    k=k,
                    eligible_tags=eligible_tags,
                )
                rows_out.append({
                    "fusion": fusion,
                    "alpha": alpha,
                    "rrf_k": rrf_k if fusion == "rrf" else None,
                    "rerank_top_m": top_m,
                    "method": method,
                    "stage1_ms": timings["stage1_ms"],
                    "rerank_ms": timings["rerank_ms"],
                    "retrieval_ms": timings["retrieval_ms"],
                    **m,
                })

    df = pd.DataFrame(rows_out)
    summary = (
        df.groupby(["fusion", "alpha", "rrf_k", "rerank_top_m", "method"], dropna=False, as_index=False)
        .mean(numeric_only=True)
        .sort_values(
            by=["method", "gold_ndcg_at_k", "gold_recall_at_k", "mean_pair_algorithm_similarity"],
            ascending=[True, False, False, True],
        )
    )
    return summary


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
    eligible_tags = budget_eligible_pool_tags(
        features, doc_tokens=doc_tokens, max_prompt_tokens=max_prompt_tokens
    )
    retriever = Retriever(
        train,
        k=k,
        lambda_diversity=lam_default,
        max_prompt_tokens=max_prompt_tokens,
        features=features,
    )
    pool_all = list(range(len(train)))
    for q in test:
        q_safe = _query_without_solution(q)
        rel = features.semantic_scores(q_safe["input"])
        for vname, use_tags, use_sum, lam in variants:
            selected = retriever._greedy_select(
                pool_all,
                rel,
                q_safe["input"],
                use_query_tags=use_tags,
                use_sum_redundancy=use_sum,
                lambda_weight=lam,
            )
            res = set_metrics(
                train,
                features,
                0,
                selected,
                query_row=q,
                doc_tokens=doc_tokens,
                max_prompt_tokens=max_prompt_tokens,
                k=k,
                eligible_tags=eligible_tags,
            )
            rows_out.append({"query_id": q["id"], "variant": vname, **res})
    return pd.DataFrame(rows_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--dev-only",
        action="store_true",
        help="Run only the seed-42 dev-split tuning sweep without evaluating the test split.",
    )
    ap.add_argument(
        "--dev-sweep",
        action="store_true",
        help="Run seed-42 dev-split sweep before running the 3-seed test evaluation.",
    )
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
    hybrid_fusion = ret_cfg.get("hybrid_fusion", "rrf")
    hybrid_alpha = float(ret_cfg.get("hybrid_alpha", 0.5))
    rrf_k = int(ret_cfg.get("rrf_k", 60))
    rerank_top_m = int(ret_cfg.get("rerank_top_m", 50))

    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)

    if args.dev_only or args.dev_sweep:
        dev_seed = int(seeds[0])
        train_dev_s, dev_s, _ = group_split(rows, eval_cfg["test_size"], eval_cfg["dev_size"], dev_seed)
        dev_cache = (out / "faiss_cache" / f"seed_{dev_seed}") if backend == "faiss" else None
        dev_features = FeatureStore(train_dev_s, backend=backend, embedding_model=emb_model, cache_dir=dev_cache)
        dev_tokens = [estimate_demo_tokens(r) for r in train_dev_s]
        dev_summary = run_dev_sweep(
            train_dev_s, dev_s, dev_features, dev_tokens, k, lam, dev_seed, max_prompt_tokens
        )
        dev_summary.to_csv(out / "dev_tuning_table.csv", index=False)
        print(f"=== Dev Split Tuning Sweep (seed={dev_seed}, dev_queries={len(dev_s)}, train_pool={len(train_dev_s)}) ===")
        print(dev_summary.to_string(index=False))
        print(f"\nDev tuning results saved to: {out / 'dev_tuning_table.csv'}")
        if args.dev_only:
            return

    all_records = []
    seed_summaries = []
    primary_split_data = None

    for s_idx, seed in enumerate(seeds):
        train, dev, test = group_split(rows, eval_cfg["test_size"], eval_cfg["dev_size"], seed)
        # Strict per-seed train-only cache directory so seeds never share an index.
        cache_dir = (out / "faiss_cache" / f"seed_{seed}") if backend == "faiss" else None
        features = FeatureStore(train, backend=backend, embedding_model=emb_model, cache_dir=cache_dir)
        features.warm_queries([q["input"] for q in test])
        doc_tokens = [estimate_demo_tokens(r) for r in train]
        retriever = Retriever(
            train,
            k=k,
            lambda_diversity=lam,
            seed=seed,
            max_prompt_tokens=max_prompt_tokens,
            features=features,
            hybrid_fusion=hybrid_fusion,
            hybrid_alpha=hybrid_alpha,
            rrf_k=rrf_k,
            rerank_top_m=rerank_top_m,
        )

        if s_idx == 0:
            primary_split_data = (train, dev, test, features, doc_tokens)

        seed_records = _evaluate_split(train, test, retriever, seed=seed, include_hybrid=True)
        all_records.extend(seed_records)

        df_seed = pd.DataFrame(seed_records)
        seed_sum = df_seed.groupby("method", as_index=False).mean(numeric_only=True)
        seed_sum["seed"] = seed
        seed_summaries.append(seed_sum)

    df = pd.DataFrame(all_records)
    df.to_csv(out / "baseline_results.csv", index=False)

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
            ndcg_at_k_mean=("ndcg_at_k", "mean"),
            ndcg_at_k_std=("ndcg_at_k", "std"),
            gold_recall_at_k_mean=("gold_recall_at_k", "mean"),
            gold_recall_at_k_std=("gold_recall_at_k", "std"),
            gold_mrr_mean=("gold_mrr", "mean"),
            gold_mrr_std=("gold_mrr", "std"),
            gold_ndcg_at_k_mean=("gold_ndcg_at_k", "mean"),
            gold_ndcg_at_k_std=("gold_ndcg_at_k", "std"),
            query_algorithm_coverage_mean=("query_algorithm_coverage", "mean"),
            query_algorithm_coverage_std=("query_algorithm_coverage", "std"),
            pair_sim_mean=("mean_pair_algorithm_similarity", "mean"),
            pair_sim_std=("mean_pair_algorithm_similarity", "std"),
            prompt_tokens_mean=("prompt_tokens", "mean"),
            stage1_ms_mean=("stage1_ms", "mean"),
            rerank_ms_mean=("rerank_ms", "mean"),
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
        "hybrid_fusion": hybrid_fusion,
        "hybrid_alpha": hybrid_alpha,
        "rrf_k": rrf_k,
        "rerank_top_m": rerank_top_m,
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
