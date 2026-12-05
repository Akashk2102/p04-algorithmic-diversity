from __future__ import annotations
import random
import time
import numpy as np
from .features import FeatureStore, _minmax_norm, jaccard


def estimate_demo_tokens(row: dict) -> int:
    return len((row.get("input", "") + "\n" + row.get("solution", "")).split())


class Retriever:
    def __init__(
        self,
        rows: list[dict],
        k: int = 5,
        lambda_diversity: float = 0.65,
        seed: int = 42,
        backend: str = "tfidf",
        embedding_model: str = "all-MiniLM-L6-v2",
        max_prompt_tokens: int | None = None,
        features: FeatureStore | None = None,
        hybrid_fusion: str = "rrf",
        hybrid_alpha: float = 0.5,
        rrf_k: int = 60,
        rerank_top_m: int = 50,
    ):
        self.rows = rows
        self.k = k
        self.lam = lambda_diversity
        self.seed = seed
        self.rng = random.Random(seed)
        self.max_prompt_tokens = max_prompt_tokens
        self.hybrid_fusion = hybrid_fusion
        self.hybrid_alpha = float(hybrid_alpha)
        self.rrf_k = int(rrf_k)
        self.rerank_top_m = int(rerank_top_m)
        self.features = features if features is not None else FeatureStore(
            rows, backend=backend, embedding_model=embedding_model
        )
        self.doc_tokens = [estimate_demo_tokens(r) for r in rows]

    def _resolve_query(self, query: int | dict | str) -> tuple[str, str | None]:
        if isinstance(query, int):
            row = self.rows[query]
            return row["input"], row.get("problem_id")
        if isinstance(query, dict):
            return str(query["input"]), query.get("problem_id")
        return str(query), None

    def _eligible(self, query: int | dict | str) -> list[int]:
        # Retrieval candidates should not contain the target problem itself.
        _, target_pid = self._resolve_query(query)
        if target_pid is None:
            return list(range(len(self.rows)))
        return [i for i, r in enumerate(self.rows) if r["problem_id"] != target_pid]

    def _filter_by_budget(self, pool: list[int], used_tokens: int, selected: list[int]) -> list[int]:
        if self.max_prompt_tokens is None:
            return pool
        fitting = [i for i in pool if used_tokens + self.doc_tokens[i] <= self.max_prompt_tokens]
        if fitting or selected:
            return fitting
        # Ensure at least 1 shortest candidate if every single item alone exceeds budget.
        return [min(pool, key=lambda i: self.doc_tokens[i])] if pool else []

    def _pack_ranked(self, ranked: list[int]) -> list[int]:
        if self.max_prompt_tokens is None:
            return ranked[: min(self.k, len(ranked))]
        selected: list[int] = []
        used = 0
        for i in ranked:
            if len(selected) >= self.k:
                break
            cost = self.doc_tokens[i]
            if used + cost <= self.max_prompt_tokens or not selected:
                selected.append(i)
                used += cost
        return selected

    def _greedy_select(
        self,
        pool: list[int],
        rel: np.ndarray,
        query_text: str,
        use_query_tags: bool,
        use_sum_redundancy: bool,
        lambda_weight: float | None = None,
    ) -> list[int]:
        lam = self.lam if lambda_weight is None else lambda_weight
        qtags = self.features.query_tags(query_text) if use_query_tags else set()
        remaining = pool.copy()
        selected: list[int] = []
        used = 0
        while remaining and len(selected) < self.k:
            candidates = self._filter_by_budget(remaining, used, selected)
            if not candidates:
                break

            def score(i: int) -> float:
                relevance = float(rel[i])
                if use_query_tags:
                    relevance = 0.75 * relevance + 0.25 * jaccard(self.features.tags[i], qtags)
                if not selected:
                    redundancy = 0.0
                elif use_sum_redundancy:
                    redundancy = sum(self.features.algorithm_similarity(i, j) for j in selected)
                else:
                    redundancy = max(self.features.algorithm_similarity(i, j) for j in selected)
                return relevance - lam * redundancy

            best = max(candidates, key=score)
            selected.append(best)
            used += self.doc_tokens[best]
            remaining.remove(best)
        return selected

    def random(self, query: int | dict | str, seed_offset: int = 0) -> list[int]:
        pool = self._eligible(query)
        rng = random.Random(self.seed + seed_offset) if seed_offset else self.rng
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        return self._pack_ranked(shuffled)

    def semantic(self, query: int | dict | str) -> list[int]:
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)
        scores = self.features.semantic_scores(query_text)
        ranked = sorted(pool, key=lambda i: scores[i], reverse=True)
        return self._pack_ranked(ranked)

    def hybrid(self, query: int | dict | str) -> list[int]:
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)
        scores = self.features.hybrid_scores(
            query_text,
            alpha=self.hybrid_alpha,
            fusion=self.hybrid_fusion,
            rrf_k=self.rrf_k,
        )
        ranked = sorted(pool, key=lambda i: scores[i], reverse=True)
        return self._pack_ranked(ranked)

    def mmr(self, query: int | dict | str) -> list[int]:
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)
        rel = self.features.semantic_scores(query_text)
        return self._greedy_select(pool, rel, query_text, use_query_tags=False, use_sum_redundancy=False)

    def algorithm_aware(self, query: int | dict | str, use_query_tags: bool = True) -> list[int]:
        """Greedy approximation of the objective:

        S* = argmax [sum relevance(x, d) - lambda * sum_{d,e in S} sim_alg(d, e)]
        subject to |S| <= k and sum token_count(d) <= max_prompt_tokens (if set).
        """
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)
        rel = self.features.semantic_scores(query_text)
        return self._greedy_select(pool, rel, query_text, use_query_tags=use_query_tags, use_sum_redundancy=True)

    def hybrid_rerank(
        self,
        query: int | dict | str,
        return_timings: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, float]]:
        """Stage-1 BM25+FAISS hybrid candidate retrieval -> Stage-2 tag + diversity re-ranking."""
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)

        t0 = time.perf_counter()
        raw_hybrid = self.features.hybrid_scores(
            query_text,
            alpha=self.hybrid_alpha,
            fusion=self.hybrid_fusion,
            rrf_k=self.rrf_k,
        )
        ranked = sorted(pool, key=lambda i: raw_hybrid[i], reverse=True)
        top_m = ranked[: min(self.rerank_top_m, len(ranked))]
        stage1_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        if top_m:
            sub_scores = _minmax_norm(np.array([raw_hybrid[i] for i in top_m], dtype=np.float32))
            norm_rel = np.zeros(len(self.rows), dtype=np.float32)
            for idx_i, score_val in zip(top_m, sub_scores):
                norm_rel[idx_i] = score_val
            selected = self._greedy_select(top_m, norm_rel, query_text, use_query_tags=True, use_sum_redundancy=True)
        else:
            selected = []
        rerank_ms = (time.perf_counter() - t1) * 1000

        if return_timings:
            return selected, {
                "stage1_ms": stage1_ms,
                "rerank_ms": rerank_ms,
                "retrieval_ms": stage1_ms + rerank_ms,
            }
        return selected

    def retrieve(self, method: str, query: int | dict | str, seed_offset: int = 0) -> list[int]:
        if method == "random":
            return self.random(query, seed_offset=seed_offset)
        if method == "semantic":
            return self.semantic(query)
        if method == "mmr":
            return self.mmr(query)
        if method == "algorithm_aware":
            return self.algorithm_aware(query)
        if method == "hybrid":
            return self.hybrid(query)
        if method == "hybrid_rerank":
            return self.hybrid_rerank(query)
        raise ValueError(f"Unsupported retrieval method: {method}")

    def retrieve_all(
        self,
        query: int | dict | str,
        seed_offset: int = 0,
        include_hybrid: bool = False,
    ) -> dict[str, list[int]]:
        out = {
            "random": self.random(query, seed_offset=seed_offset),
            "semantic": self.semantic(query),
            "mmr": self.mmr(query),
            "algorithm_aware": self.algorithm_aware(query),
        }
        if include_hybrid:
            out["hybrid"] = self.hybrid(query)
            out["hybrid_rerank"] = self.hybrid_rerank(query)
        return out

    def retrieve_all_timed(
        self,
        query: int | dict | str,
        seed_offset: int = 0,
        include_hybrid: bool = True,
    ) -> tuple[dict[str, list[int]], dict[str, dict[str, float]]]:
        """Run all retrieval strategies while recording Stage-1 and Stage-2 latency."""
        query_text, _ = self._resolve_query(query)
        pool = self._eligible(query)
        selections: dict[str, list[int]] = {}
        timings: dict[str, dict[str, float]] = {}

        # 1. Random
        t0 = time.perf_counter()
        selections["random"] = self.random(query, seed_offset=seed_offset)
        ms = (time.perf_counter() - t0) * 1000
        timings["random"] = {"stage1_ms": ms, "rerank_ms": 0.0, "retrieval_ms": ms}

        # 2. Semantic (FAISS / TF-IDF)
        t0 = time.perf_counter()
        sem_scores = self.features.semantic_scores(query_text)
        sem_ranked = sorted(pool, key=lambda i: sem_scores[i], reverse=True)
        selections["semantic"] = self._pack_ranked(sem_ranked)
        ms = (time.perf_counter() - t0) * 1000
        timings["semantic"] = {"stage1_ms": ms, "rerank_ms": 0.0, "retrieval_ms": ms}

        # 3. MMR
        t0 = time.perf_counter()
        selections["mmr"] = self._greedy_select(pool, sem_scores, query_text, use_query_tags=False, use_sum_redundancy=False)
        ms = (time.perf_counter() - t0) * 1000
        timings["mmr"] = {"stage1_ms": ms, "rerank_ms": 0.0, "retrieval_ms": ms}

        # 4. Algorithm-aware
        t0 = time.perf_counter()
        selections["algorithm_aware"] = self._greedy_select(pool, sem_scores, query_text, use_query_tags=True, use_sum_redundancy=True)
        ms = (time.perf_counter() - t0) * 1000
        timings["algorithm_aware"] = {"stage1_ms": ms, "rerank_ms": 0.0, "retrieval_ms": ms}

        if include_hybrid:
            # 5. Hybrid (BM25 + Dense FAISS)
            t0 = time.perf_counter()
            hyb_scores = self.features.hybrid_scores(
                query_text,
                alpha=self.hybrid_alpha,
                fusion=self.hybrid_fusion,
                rrf_k=self.rrf_k,
            )
            hyb_ranked = sorted(pool, key=lambda i: hyb_scores[i], reverse=True)
            selections["hybrid"] = self._pack_ranked(hyb_ranked)
            ms = (time.perf_counter() - t0) * 1000
            timings["hybrid"] = {"stage1_ms": ms, "rerank_ms": 0.0, "retrieval_ms": ms}

            # 6. Hybrid + Stage-2 Tag/Diversity Re-ranker
            sel_rr, rr_timings = self.hybrid_rerank(query, return_timings=True)
            selections["hybrid_rerank"] = sel_rr
            timings["hybrid_rerank"] = rr_timings

        return selections, timings
