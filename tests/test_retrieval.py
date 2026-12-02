import faiss
import numpy as np
from src.data import load_jsonl, normalize_record
from src.evaluation import mrr_score, recall_at_k
from src.retrieval import Retriever, estimate_demo_tokens


def test_retrieval_methods():
    rows = [normalize_record(x, i) for i, x in enumerate(load_jsonl("data/sample/demo.jsonl"))]
    r = Retriever(rows, k=3)
    out = r.retrieve_all(0)
    assert set(out) == {"random", "semantic", "mmr", "algorithm_aware"}
    for v in out.values():
        assert len(v) == 3


def test_token_budget_enforced():
    rows = [normalize_record(x, i) for i, x in enumerate(load_jsonl("data/sample/demo.jsonl"))]
    budget = 60
    r = Retriever(rows, k=5, max_prompt_tokens=budget)
    out = r.retrieve_all(0)
    for method, idxs in out.items():
        total_tok = sum(estimate_demo_tokens(rows[i]) for i in idxs)
        if len(idxs) > 1:
            assert total_tok <= budget, f"{method} exceeded budget: {total_tok} > {budget}"


def test_recall_and_mrr_metrics():
    qtags = {"dynamic_programming", "graph"}
    selected = [{"sorting"}, {"graph"}, {"dynamic_programming"}]
    assert recall_at_k(qtags, selected) == 1.0
    assert mrr_score(qtags, selected) == 0.5


def test_faiss_index_flat_ip():
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype="float32")
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(2)
    index.add(vecs)
    _, idxs = index.search(vecs[:1], 2)
    assert int(idxs[0][0]) == 0
