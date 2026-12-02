from __future__ import annotations
import random
import numpy as np
from .features import FeatureStore, jaccard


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
    ):
        self.rows = rows
        self.k = k
        self.lam = lambda_diversity
        self.seed = seed
        self.rng = random.Random(seed)
        self.max_prompt_tokens = max_prompt_tokens
        self.features = features if features is not None else FeatureStore(
            rows, backend=backend, embedding_model=embedding_model
        )
        self.doc_tokens = [estimate_demo_tokens(r) for r in rows]

    def _eligible(self, query_idx: int) -> list[int]:
        # Retrieval candidates should not contain the target problem itself.
        target_pid = self.rows[query_idx]["problem_id"]
        return [i for i, r in enumerate(self.rows) if r["problem_id"] != target_pid]

    def _filter_by_budget(self, pool: list[int], used_tokens: int, selected: list[int]) -> list[int]:
        if self.max_prompt_tokens is None:
            return pool
        fitting = [i for i in pool if used_tokens + self.doc_tokens[i] <= self.max_prompt_tokens]
        if fitting or selected:
            return fitting
        # Ensure at least 1 shortest candidate if every single item alone exceeds budget.
        return [min(pool, key=lambda i: self.doc_tokens[i])] if pool else []

    def random(self, query_idx: int, seed_offset: int = 0) -> list[int]:
        pool = self._eligible(query_idx)
        rng = random.Random(self.seed + seed_offset) if seed_offset else self.rng
        shuffled = pool.copy()
        rng.shuffle(shuffled)
        if self.max_prompt_tokens is None:
            return shuffled[: min(self.k, len(shuffled))]
        selected: list[int] = []
        used = 0
        for i in shuffled:
            if len(selected) >= self.k:
                break
            cost = self.doc_tokens[i]
            if used + cost <= self.max_prompt_tokens or not selected:
                selected.append(i)
                used += cost
        return selected

    def semantic(self, query_idx: int) -> list[int]:
        pool = self._eligible(query_idx)
        scores = self.features.semantic_scores(self.rows[query_idx]["input"])
        ranked = sorted(pool, key=lambda i: scores[i], reverse=True)
        if self.max_prompt_tokens is None:
            return ranked[: self.k]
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

    def mmr(self, query_idx: int) -> list[int]:
        pool = self._eligible(query_idx)
        rel = self.features.semantic_scores(self.rows[query_idx]["input"])
        selected: list[int] = []
        used = 0
        while pool and len(selected) < self.k:
            candidates = self._filter_by_budget(pool, used, selected)
            if not candidates:
                break
            if not selected:
                best = max(candidates, key=lambda i: rel[i])
            else:
                best = max(
                    candidates,
                    key=lambda i: rel[i] - self.lam * max(
                        self.features.algorithm_similarity(i, j) for j in selected
                    ),
                )
            selected.append(best)
            used += self.doc_tokens[best]
            pool.remove(best)
        return selected

    def algorithm_aware(self, query_idx: int, use_query_tags: bool = True) -> list[int]:
        """Greedy approximation of the objective:

        S* = argmax [sum relevance(x, d) - lambda * sum_{d,e in S} sim_alg(d, e)]
        subject to |S| <= k and sum token_count(d) <= max_prompt_tokens (if set).
        """
        pool = self._eligible(query_idx)
        query = self.rows[query_idx]["input"]
        rel = self.features.semantic_scores(query)
        qtags = self.features.query_tags(query)
        selected: list[int] = []
        used = 0
        while pool and len(selected) < self.k:
            candidates = self._filter_by_budget(pool, used, selected)
            if not candidates:
                break

            def score(i: int) -> float:
                relevance = float(rel[i])
                if use_query_tags:
                    tag_rel = jaccard(self.features.tags[i], qtags)
                    relevance = 0.75 * relevance + 0.25 * tag_rel
                redundancy = sum(self.features.algorithm_similarity(i, j) for j in selected)
                return relevance - self.lam * redundancy

            best = max(candidates, key=score)
            selected.append(best)
            used += self.doc_tokens[best]
            pool.remove(best)
        return selected

    def retrieve_all(self, query_idx: int, seed_offset: int = 0) -> dict[str, list[int]]:
        return {
            "random": self.random(query_idx, seed_offset=seed_offset),
            "semantic": self.semantic(query_idx),
            "mmr": self.mmr(query_idx),
            "algorithm_aware": self.algorithm_aware(query_idx),
        }
