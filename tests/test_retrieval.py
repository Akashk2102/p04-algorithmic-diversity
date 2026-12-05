import faiss
import numpy as np
from src.data import load_jsonl, normalize_record
from src.evaluation import (
    budget_eligible_pool_tags,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
    relevance_grade,
    set_metrics,
)
from src.features import FeatureStore, tokenize_code
from src.retrieval import Retriever, estimate_demo_tokens


def test_retrieval_methods():
    rows = [normalize_record(x, i) for i, x in enumerate(load_jsonl("data/sample/demo.jsonl"))]
    r = Retriever(rows, k=3)
    out = r.retrieve_all(0)
    assert set(out) == {"random", "semantic", "mmr", "algorithm_aware"}
    for v in out.values():
        assert len(v) == 3
    out_full = r.retrieve_all(0, include_hybrid=True)
    assert set(out_full) == {"random", "semantic", "mmr", "algorithm_aware", "hybrid", "hybrid_rerank"}
    for v in out_full.values():
        assert len(v) == 3


def test_token_budget_enforced():
    rows = [normalize_record(x, i) for i, x in enumerate(load_jsonl("data/sample/demo.jsonl"))]
    budget = 60
    r = Retriever(rows, k=5, max_prompt_tokens=budget)
    out = r.retrieve_all(0, include_hybrid=True)
    for method, idxs in out.items():
        total_tok = sum(estimate_demo_tokens(rows[i]) for i in idxs)
        if len(idxs) > 1:
            assert total_tok <= budget, f"{method} exceeded budget: {total_tok} > {budget}"


def test_recall_and_mrr_metrics():
    qtags = {"dynamic_programming", "graph"}
    selected = [{"sorting"}, {"graph"}, {"dynamic_programming"}]
    assert recall_at_k(qtags, selected) == 1.0
    assert mrr_score(qtags, selected) == 0.5


def test_graded_ndcg_and_budget_filtered_idcg():
    qtags = {"graph", "queue_bfs"}
    assert relevance_grade(qtags, {"sorting"}) == 0
    assert relevance_grade(qtags, {"graph"}) == 1
    assert relevance_grade(qtags, {"graph", "queue_bfs", "dfs"}) == 2
    assert relevance_grade(qtags, {"graph", "queue_bfs"}) == 3
    assert relevance_grade(set(), {"graph"}) == 0

    pool_tags = [{"graph", "queue_bfs"}, {"graph", "queue_bfs", "dfs"}, {"sorting"}]
    assert ndcg_at_k(qtags, [{"graph", "queue_bfs"}, {"sorting"}], pool_tags, k=2) < 1.0
    assert abs(ndcg_at_k(qtags, [{"graph", "queue_bfs"}, {"graph", "queue_bfs", "dfs"}], pool_tags, k=2) - 1.0) < 1e-9
    assert ndcg_at_k(set(), [{"graph"}], pool_tags, k=2) == 0.0

    # Unreachable over-budget doc with exact match must not inflate IDCG@K ceiling.
    rows = [
        {"id": "1", "problem_id": "p1", "input": "bfs graph", "solution": "from collections import deque\n" + "x = 1\n" * 200},
        {"id": "2", "problem_id": "p2", "input": "graph edge", "solution": "adj = {}\n"},
    ]
    fs = FeatureStore(rows, backend="tfidf")
    doc_tokens = [estimate_demo_tokens(r) for r in rows]
    eligible = budget_eligible_pool_tags(fs, doc_tokens=doc_tokens, max_prompt_tokens=30)
    assert len(eligible) == 1
    assert ndcg_at_k({"graph", "queue_bfs"}, [fs.tags[1]], eligible, k=2) == 1.0


def test_bm25_train_only_and_retrieve_without_solution():
    train = [
        {"id": "t1", "problem_id": "p1", "input": "shortest path unweighted graph", "solution": "from collections import deque\ndef bfs(adj): return deque()"},
        {"id": "t2", "problem_id": "p2", "input": "knapsack dynamic programming", "solution": "def solve(w): dp = [0]*10\nreturn dp"},
        {"id": "t3", "problem_id": "p3", "input": "binary search sorted array", "solution": "import bisect\ndef f(a, x): return bisect.bisect_left(a, x)"},
    ]
    # Boilerplate Python keywords should be stripped by code-aware tokenizer.
    assert tokenize_code("def solve(x): return len(range(10)) if True else None") == ["solve", "10"]

    fs = FeatureStore(train, backend="tfidf")
    # Unseen test query has a novel token only in test; BM25 vocab must remain train-only.
    assert "unseentesttokenxyz" not in fs.bm25_vectorizer.vocabulary_
    bm25 = fs.bm25_scores("shortest path unweighted graph deque unseentesttokenxyz")
    assert int(np.argmax(bm25)) == 0
    for fusion in ("rrf", "minmax"):
        hyb = fs.hybrid_scores("shortest path unweighted graph", fusion=fusion, alpha=0.5, rrf_k=60)
        assert int(np.argmax(hyb)) == 0

    r = Retriever(train, k=2, max_prompt_tokens=200, features=fs, rerank_top_m=3)
    # Query dict deliberately omits "solution" to guarantee zero test-solution leakage in retrieval.
    query_no_sol = {"id": "q_ext", "problem_id": "p_ext", "input": "find shortest path using breadth-first graph"}
    for m in ("random", "semantic", "mmr", "algorithm_aware", "hybrid", "hybrid_rerank"):
        sel = r.retrieve(m, query_no_sol)
        assert 1 <= len(sel) <= 2

    selections, timings = r.retrieve_all_timed(query_no_sol, include_hybrid=True)
    assert set(selections) == {"random", "semantic", "mmr", "algorithm_aware", "hybrid", "hybrid_rerank"}
    assert timings["hybrid_rerank"]["stage1_ms"] >= 0.0
    assert timings["hybrid_rerank"]["rerank_ms"] >= 0.0
    assert abs(timings["hybrid_rerank"]["retrieval_ms"] - (timings["hybrid_rerank"]["stage1_ms"] + timings["hybrid_rerank"]["rerank_ms"])) < 1e-6

    # Gold-solution metrics are computed strictly post-retrieval when query_row includes solution.
    eval_row = {
        **query_no_sol,
        "input": "find minimum steps between nodes",  # no core tag in input text
        "solution": "from collections import deque\ndef bfs(adj): q = deque()\nreturn q",
    }
    m = set_metrics(train, fs, 0, selections["hybrid_rerank"], query_row=eval_row, max_prompt_tokens=200, k=2)
    assert m["recall_at_k"] == 0.0
    assert m["ndcg_at_k"] == 0.0
    assert m["gold_recall_at_k"] > 0.0
    assert m["gold_ndcg_at_k"] > 0.0


def test_faiss_index_flat_ip():
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype="float32")
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(2)
    index.add(vecs)
    _, idxs = index.search(vecs[:1], 2)
    assert int(idxs[0][0]) == 0
