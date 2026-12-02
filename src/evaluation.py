from __future__ import annotations
import time
import numpy as np
import pandas as pd
from .features import ALGORITHM_TAGS, jaccard

CORE_TAG_SET = set(ALGORITHM_TAGS.keys())


def token_count(text: str) -> int:
    return len(text.split())


def is_algorithmically_relevant(qtags: set[str], cand_tags: set[str]) -> bool:
    """A candidate is algorithmically relevant if it shares at least one core algorithm tag with the query."""
    q_core = qtags & CORE_TAG_SET
    c_core = cand_tags & CORE_TAG_SET
    if not q_core:
        return len(qtags & cand_tags) > 0
    return len(q_core & c_core) > 0


def recall_at_k(qtags: set[str], selected_tags: list[set[str]]) -> float:
    """Binary hit@K / algorithmic recall ratio across core query tags covered in top-k."""
    q_core = qtags & CORE_TAG_SET
    if not q_core:
        return 1.0 if any(qtags & t for t in selected_tags) else 0.0
    union_core = set().union(*(t & CORE_TAG_SET for t in selected_tags)) if selected_tags else set()
    return len(q_core & union_core) / len(q_core)


def mrr_score(qtags: set[str], selected_tags: list[set[str]]) -> float:
    """Mean Reciprocal Rank of the first demonstration matching a target core algorithm tag."""
    for rank, ctags in enumerate(selected_tags, start=1):
        if is_algorithmically_relevant(qtags, ctags):
            return 1.0 / rank
    return 0.0


def set_metrics(rows, features, query_idx, selected, query_row: dict | None = None):
    q_input = query_row["input"] if query_row is not None else rows[query_idx]["input"]
    qtags = features.query_tags(q_input)
    tags = [features.tags[i] for i in selected]
    union = set().union(*tags) if tags else set()
    pair_sims = []
    for a in range(len(selected)):
        for b in range(a + 1, len(selected)):
            pair_sims.append(jaccard(tags[a], tags[b]))
    return {
        "algorithm_coverage": len(union),
        "query_algorithm_coverage": len(union & qtags),
        "recall_at_k": recall_at_k(qtags, tags),
        "mrr": mrr_score(qtags, tags),
        "mean_pair_algorithm_similarity": float(np.mean(pair_sims)) if pair_sims else 0.0,
        "prompt_tokens": sum(token_count(rows[i]["input"] + "\n" + rows[i]["solution"]) for i in selected),
    }


def evaluate_retrieval(rows, retriever, query_indices):
    records = []
    for qi in query_indices:
        all_methods = retriever.retrieve_all(qi)
        for method, selected in all_methods.items():
            start = time.perf_counter()
            metrics = set_metrics(rows, retriever.features, qi, selected)
            elapsed_ms = (time.perf_counter() - start) * 1000
            records.append({
                "query_id": rows[qi]["id"],
                "problem_id": rows[qi]["problem_id"],
                "method": method,
                "k": len(selected),
                "retrieval_metric_ms": elapsed_ms,
                **metrics,
            })
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("method", as_index=False).agg(
        algorithm_coverage=("algorithm_coverage", "mean"),
        query_algorithm_coverage=("query_algorithm_coverage", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        mrr=("mrr", "mean"),
        mean_pair_algorithm_similarity=("mean_pair_algorithm_similarity", "mean"),
        prompt_tokens=("prompt_tokens", "mean"),
        retrieval_metric_ms=("retrieval_metric_ms", "mean"),
    )
