from __future__ import annotations
import argparse
import json
import random
import time
from pathlib import Path
import yaml
import pandas as pd
from src.data import clean_and_deduplicate, group_split, load_jsonl, normalize_record
from src.features import FeatureStore, jaccard
from src.generation import build_prompt, generate
from src.executor import evaluate_code
from src.retrieval import estimate_demo_tokens


def load_cases(path: str) -> dict[str, list[dict]]:
    out = {}
    for row in load_jsonl(path):
        out[str(row["problem_id"])] = row.get("cases", [])
    return out


def _filter_by_budget(pool: list[int], doc_tokens: list[int], used: int, selected: list[int], max_tokens: int | None):
    if max_tokens is None:
        return pool
    fitting = [i for i in pool if used + doc_tokens[i] <= max_tokens]
    if fitting or selected:
        return fitting
    return [min(pool, key=lambda i: doc_tokens[i])] if pool else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    raw = [normalize_record(r, i) for i, r in enumerate(load_jsonl(cfg["data"]["path"], cfg["data"].get("limit")))]
    rows, _ = clean_and_deduplicate(raw)

    ret_cfg = cfg["retrieval"]
    train, _, test = group_split(rows, cfg["evaluation"]["test_size"], cfg["evaluation"]["dev_size"], ret_cfg["seed"])
    backend = ret_cfg.get("backend", "tfidf")
    emb_model = ret_cfg.get("embedding_model", "all-MiniLM-L6-v2")
    max_prompt_tokens = ret_cfg.get("max_prompt_tokens")
    features = FeatureStore(train, backend=backend, embedding_model=emb_model)
    doc_tokens = [estimate_demo_tokens(r) for r in train]
    cases = load_cases(cfg["evaluation"]["cases_path"])

    eligible_test = [q for q in test if q["problem_id"] in cases]
    limit = cfg["evaluation"].get("max_queries")
    eval_queries = eligible_test[:limit] if limit else eligible_test

    if not eval_queries:
        print(f"No test problems found that have matching execution cases in {cfg['evaluation']['cases_path']}.")
        return

    print(f"Loaded {len(rows)} cleaned records ({len(train)} train, {len(test)} test) [backend={backend}, max_prompt_tokens={max_prompt_tokens}].")
    print(f"Evaluating {len(eval_queries)} queries with {len(cases)} available execution test suites.\n")

    results = []
    pool = list(range(len(train)))
    k = int(ret_cfg["k"])
    lam = float(ret_cfg["lambda_diversity"])

    for qi, q in enumerate(eval_queries):
        t0 = time.perf_counter()
        rel = features.semantic_scores(q["input"])
        qtags = features.query_tags(q["input"])
        score_ms = (time.perf_counter() - t0) * 1000

        def choose(method: str):
            r_start = time.perf_counter()
            if method == "random":
                shuffled = pool.copy()
                random.Random(ret_cfg["seed"] + qi).shuffle(shuffled)
                sel, used = [], 0
                for i in shuffled:
                    if len(sel) >= k:
                        break
                    if max_prompt_tokens is None or used + doc_tokens[i] <= max_prompt_tokens or not sel:
                        sel.append(i)
                        used += doc_tokens[i]
                return sel, (time.perf_counter() - r_start) * 1000

            if method == "semantic":
                ranked = sorted(pool, key=lambda i: rel[i], reverse=True)
                sel, used = [], 0
                for i in ranked:
                    if len(sel) >= k:
                        break
                    if max_prompt_tokens is None or used + doc_tokens[i] <= max_prompt_tokens or not sel:
                        sel.append(i)
                        used += doc_tokens[i]
                return sel, score_ms + (time.perf_counter() - r_start) * 1000

            selected, remaining, used = [], pool.copy(), 0
            while remaining and len(selected) < k:
                candidates = _filter_by_budget(remaining, doc_tokens, used, selected, max_prompt_tokens)
                if not candidates:
                    break

                def score(i):
                    relevance = float(rel[i])
                    if method == "algorithm_aware":
                        relevance = 0.75 * relevance + 0.25 * jaccard(features.tags[i], qtags)
                        redundancy = sum(features.algorithm_similarity(i, j) for j in selected)
                    else:  # mmr
                        redundancy = max((features.algorithm_similarity(i, j) for j in selected), default=0.0)
                    return relevance - lam * redundancy

                best = max(candidates, key=score)
                selected.append(best)
                used += doc_tokens[best]
                remaining.remove(best)
            return selected, score_ms + (time.perf_counter() - r_start) * 1000

        print(f"[{qi+1}/{len(eval_queries)}] Problem ID: {q['problem_id'][:12]}...")

        for method in ("random", "semantic", "mmr", "algorithm_aware"):
            selected, retrieval_ms = choose(method)
            demos = [train[i] for i in selected]
            prompt = build_prompt(q, demos, max_prompt_tokens=max_prompt_tokens)
            prompt_tokens = len(prompt.split())
            start = time.perf_counter()
            try:
                code = generate(prompt, cfg["generation"])
                generation_status = "ok"
            except Exception as exc:
                code = ""
                generation_status = f"generation_error:{type(exc).__name__}"
                print(f"  [{method}] Generation error: {type(exc).__name__}: {exc}")

            generation_ms = (time.perf_counter() - start) * 1000

            if code:
                execution = evaluate_code(code, cases[q["problem_id"]], float(cfg["evaluation"].get("timeout_seconds", 3)))
                print(f"  [{method}] {execution['status']} ({execution.get('passed',0)}/{execution.get('total',0)} passed) in {generation_ms:.0f}ms [tok={prompt_tokens}]")
            else:
                execution = {"status": "generation_error", "passed": 0, "total": len(cases[q["problem_id"]]), "pass_rate": 0.0}

            results.append({
                "query_id": q["id"],
                "problem_id": q["problem_id"],
                "method": method,
                "k_selected": len(selected),
                "prompt_tokens": prompt_tokens,
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "generation_status": generation_status,
                "execution_status": execution["status"],
                "passed": execution.get("passed", 0),
                "total": execution.get("total", 0),
                "execution_accuracy": execution.get("pass_rate", 0.0),
                "generated_code": code,
            })

    out = Path(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "codegen_results.jsonl").write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")

    df = pd.DataFrame(results)
    if not df.empty:
        df.drop(columns=["generated_code"]).to_csv(out / "codegen_results.csv", index=False)
        summary = df.groupby("method", as_index=False).agg(
            execution_accuracy=("execution_accuracy", "mean"),
            prompt_tokens=("prompt_tokens", "mean"),
            retrieval_ms=("retrieval_ms", "mean"),
            generation_ms=("generation_ms", "mean"),
        )
        summary.to_csv(out / "execution_accuracy_table.csv", index=False)
        taxonomy = pd.crosstab(df["method"], df["execution_status"])
        taxonomy.to_csv(out / "error_taxonomy.csv")
        print("\nSummary Results:")
        print(summary.to_string(index=False))
    else:
        print("No results generated.")


if __name__ == "__main__":
    main()
