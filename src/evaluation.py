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


def relevance_grade(qtags: set[str], cand_tags: set[str]) -> int:
    """Graded relevance in {0, 1, 2, 3} over core algorithm family labels."""
    q_core = qtags & CORE_TAG_SET
    if not q_core:
        return 0
    c_core = cand_tags & CORE_TAG_SET
    overlap = len(q_core & c_core)
    if overlap == 0:
        return 0
    if q_core == c_core:
        return 3
    if q_core < c_core:
        return 2
    return 1


def ndcg_at_k(
    qtags: set[str],
    selected_tags: list[set[str]],
    eligible_pool_tags: list[set[str]],
    k: int,
) -> float:
    """Compute nDCG@K using graded relevance against a budget-eligible pool ceiling."""
    if k <= 0 or not selected_tags:
        return 0.0
    gains = [relevance_grade(qtags, t) for t in selected_tags[:k]]
    dcg = sum(((2 ** g) - 1) / float(np.log2(rank + 1)) for rank, g in enumerate(gains, start=1) if g > 0)
    if dcg <= 0.0:
        return 0.0
    ideal_grades = sorted((relevance_grade(qtags, t) for t in eligible_pool_tags), reverse=True)[:k]
    idcg = sum(((2 ** g) - 1) / float(np.log2(rank + 1)) for rank, g in enumerate(ideal_grades, start=1) if g > 0)
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def budget_eligible_pool_tags(
    features,
    doc_tokens: list[int] | None = None,
    max_prompt_tokens: int | None = None,
    eligible_indices: list[int] | None = None,
) -> list[set[str]]:
    """Return tags of candidate docs reachable under max_prompt_tokens for strict IDCG@K."""
    indices = eligible_indices if eligible_indices is not None else list(range(len(features.tags)))
    if max_prompt_tokens is None or doc_tokens is None:
        return [features.tags[i] for i in indices]
    fitting = [i for i in indices if doc_tokens[i] <= max_prompt_tokens]
    if not fitting and indices:
        fitting = [min(indices, key=lambda i: doc_tokens[i])]
    return [features.tags[i] for i in fitting]


def set_metrics(
    rows,
    features,
    query_idx,
    selected,
    query_row: dict | None = None,
    doc_tokens: list[int] | None = None,
    max_prompt_tokens: int | None = None,
    k: int | None = None,
    eligible_tags: list[set[str]] | None = None,
):
    q_row = query_row if query_row is not None else rows[query_idx]
    q_input = q_row["input"]
    qtags = features.query_tags(q_input)
    tags = [features.tags[i] for i in selected]
    union = set().union(*tags) if tags else set()
    pair_sims = []
    for a in range(len(selected)):
        for b in range(a + 1, len(selected)):
            pair_sims.append(jaccard(tags[a], tags[b]))

    eval_k = k if k is not None else max(len(selected), 1)
    if doc_tokens is None:
        doc_tokens = [token_count(r["input"] + "\n" + r["solution"]) for r in rows]
    pool_tags = eligible_tags if eligible_tags is not None else budget_eligible_pool_tags(
        features, doc_tokens=doc_tokens, max_prompt_tokens=max_prompt_tokens
    )

    out = {
        "algorithm_coverage": len(union),
        "query_algorithm_coverage": len(union & qtags),
        "recall_at_k": recall_at_k(qtags, tags),
        "mrr": mrr_score(qtags, tags),
        "ndcg_at_k": ndcg_at_k(qtags, tags, pool_tags, eval_k),
        "mean_pair_algorithm_similarity": float(np.mean(pair_sims)) if pair_sims else 0.0,
        "prompt_tokens": sum(token_count(rows[i]["input"] + "\n" + rows[i]["solution"]) for i in selected),
    }

    # Post-retrieval evaluation using gold solution tags (never exposed to retrievers).
    if "solution" in q_row and q_row["solution"]:
        from .features import algorithm_tags

        gold_tags = algorithm_tags(q_input, q_row["solution"]) & CORE_TAG_SET
        union_core = union & CORE_TAG_SET
        out.update({
            "gold_query_algorithm_coverage": len(union_core & gold_tags),
            "gold_recall_at_k": recall_at_k(gold_tags, tags),
            "gold_mrr": mrr_score(gold_tags, tags),
            "gold_ndcg_at_k": ndcg_at_k(gold_tags, tags, pool_tags, eval_k),
        })
    return out


def evaluate_retrieval(rows, retriever, query_indices):
    records = []
    for qi in query_indices:
        all_methods = retriever.retrieve_all(qi)
        for method, selected in all_methods.items():
            start = time.perf_counter()
            metrics = set_metrics(
                rows,
                retriever.features,
                qi,
                selected,
                doc_tokens=retriever.doc_tokens,
                max_prompt_tokens=retriever.max_prompt_tokens,
                k=retriever.k,
            )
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
    return df.groupby("method", as_index=False).mean(numeric_only=True)
