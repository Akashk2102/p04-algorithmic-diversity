from __future__ import annotations
import re
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    faiss = None

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    SentenceTransformer = None


ALGORITHM_TAGS = {
    "hash_map": [r"\b(dict|defaultdict|Counter|hash|hashing)\b", r"\.get\("],
    "two_pointer": [r"two.?pointer", r"\bleft\s*=\s*0\b", r"\bright\s*=\s*(len|n)\b"],
    "sliding_window": [r"sliding.?window", r"\bwindow\b"],
    "binary_search": [r"binary.?search", r"\bbisect", r"\bmid\s*="],
    "sorting": [r"\.sort\(", r"\bsorted\(", r"quicksort|mergesort"],
    "heap": [r"\bheapq\b", r"\bheappush\b", r"\bheappop\b", r"priority.?queue"],
    "stack": [r"\bstack\b", r"\.pop\(\)"],
    "queue_bfs": [r"\bdeque\b", r"\bbfs\b", r"\bqueue\b", r"breadth.?first"],
    "dfs": [r"\bdfs\b", r"depth.?first", r"\bvisited\b"],
    "trees": [r"\btree\b", r"\bbinary.?tree\b", r"\bbst\b", r"\blca\b", r"\btrie\b", r"subtree", r"root\.left|root\.right"],
    "backtracking": [r"backtrack", r"\bpermut", r"\bcombinat", r"subsets?\b", r"n.?queens"],
    "dynamic_programming": [r"dynamic.?program", r"\bdp\[", r"\bmemo\b", r"\blru_cache\b"],
    "greedy": [r"\bgreedy\b", r"sort.*then", r"choose.*maximum", r"choose.*minimum"],
    "graph": [r"\bgraph\b", r"\badj\b", r"\bedges\b", r"\bvertices\b", r"dijkstra|topological"],
    "union_find": [r"union.?find", r"\bdisjoint\b", r"\bparent\[", r"\bfind_set\b"],
    "prefix_sum": [r"prefix.?sum", r"\bcumulative\b", r"\baccumulate\b"],
    "math": [r"\bgcd\b", r"\blcm\b", r"\bsqrt\b", r"\bmodulo\b", r"\bprime\b", r"number.?theory", r"\bfactorial\b"],
    "bit_manipulation": [r"bit.?mask", r"\bbitmask\b", r"\bxor\b", r"<<|>>|\bbit_length\b"],
    "string": [r"\bstring\b", r"palindrome", r"\bkmp\b", r"\banagram\b", r"\.split\(", r"\.find\(", r"\.replace\("],
}


def algorithm_tags(problem: str, code: str) -> set[str]:
    text = (problem + "\n" + code).lower()
    tags = set()
    for tag, patterns in ALGORITHM_TAGS.items():
        if any(re.search(p, text) for p in patterns):
            tags.add(tag)
    # Lightweight structural tags to avoid empty representations.
    if "for " in code or re.search(r"\bwhile\b", code):
        tags.add("iteration")
    if re.search(r"\bdef\b|\bfunction\b", code):
        tags.add("function")
    if re.search(r"\bif\b", code):
        tags.add("branching")
    if re.search(r"\breturn\b", code):
        tags.add("return")
    return tags


def tag_vector(tags: set[str], vocabulary: list[str]) -> np.ndarray:
    return np.array([1.0 if t in tags else 0.0 for t in vocabulary], dtype=float)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


CODE_STOPWORDS = frozenset({
    "def", "return", "for", "in", "if", "else", "elif", "while", "none", "true", "false",
    "len", "range", "print", "import", "from", "as", "pass", "break", "continue",
    "and", "or", "not", "is", "with", "try", "except", "class", "lambda", "self",
    "int", "str", "list", "input", "split", "map", "sys", "stdin", "stdout",
    "the", "an", "of", "to", "are", "that", "this", "it", "be", "on", "at", "by",
})


def tokenize_code(text: str) -> list[str]:
    """Split camelCase/snake_case identifiers and drop Python/English boilerplate."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    tokens = re.findall(r"[a-z0-9]+", spaced.lower())
    return [t for t in tokens if len(t) >= 2 and t not in CODE_STOPWORDS]


def _minmax_norm(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    lo = float(scores.min())
    hi = float(scores.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - lo) / (hi - lo)).astype(np.float32)


class FeatureStore:
    """Stores semantic vector representations (FAISS dense or TF-IDF sparse), BM25, and algorithmic tags."""

    def __init__(
        self,
        rows: list[dict],
        backend: str = "tfidf",
        embedding_model: str = "all-MiniLM-L6-v2",
        cache_dir: str | Path | None = None,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        self.rows = rows
        self.backend = backend.lower()
        self.embedding_model_name = embedding_model
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.corpus = [r["input"] + "\n" + r["solution"] for r in rows]

        self.tags = [algorithm_tags(r["input"], r["solution"]) for r in rows]
        vocab = sorted(set().union(*self.tags)) if self.tags else []
        self.tag_vocab = vocab
        self.T = normalize(np.vstack([tag_vector(t, vocab) for t in self.tags])) if vocab else np.zeros((len(rows), 0))

        self.vectorizer = None
        self.X = None
        self.embedder = None
        self.embeddings = None
        self.faiss_index = None
        self.bm25_vectorizer = None
        self.bm25_matrix = None
        self._query_cache: dict[str, np.ndarray] = {}

        self._init_bm25()

        if self.backend == "faiss":
            if faiss is None or SentenceTransformer is None:
                raise ImportError(
                    "FAISS backend requires 'faiss-cpu' and 'sentence-transformers'. "
                    "Install them or set retrieval.backend='tfidf'."
                )
            self._init_faiss(cache_dir=cache_dir)
        else:
            self._init_tfidf()

    def _init_bm25(self):
        n_docs = len(self.corpus)
        if n_docs == 0:
            self.bm25_matrix = csr_matrix((0, 0), dtype=np.float32)
            return
        self.bm25_vectorizer = CountVectorizer(
            tokenizer=tokenize_code,
            token_pattern=None,
            lowercase=False,
        )
        try:
            tf_matrix = self.bm25_vectorizer.fit_transform(self.corpus).astype(np.float32)
        except ValueError:
            self.bm25_vectorizer = None
            self.bm25_matrix = csr_matrix((n_docs, 0), dtype=np.float32)
            return

        dl = np.asarray(tf_matrix.sum(axis=1), dtype=np.float32).ravel()
        avgdl = float(dl.mean()) if n_docs > 0 and dl.mean() > 0 else 1.0
        df = np.asarray((tf_matrix > 0).sum(axis=0), dtype=np.float32).ravel()
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        row_ids = np.repeat(np.arange(n_docs), np.diff(tf_matrix.indptr))
        col_ids = tf_matrix.indices
        tf_vals = tf_matrix.data
        norm_vals = self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl[row_ids] / avgdl))
        bm25_data = idf[col_ids] * (tf_vals * (self.bm25_k1 + 1.0)) / (tf_vals + norm_vals)
        self.bm25_matrix = csr_matrix(
            (bm25_data.astype(np.float32), col_ids, tf_matrix.indptr),
            shape=tf_matrix.shape,
            dtype=np.float32,
        )

    def _init_tfidf(self):
        self.backend = "tfidf"
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2))
        self.X = normalize(self.vectorizer.fit_transform(self.corpus))

    def _init_faiss(self, cache_dir: str | Path | None = None):
        try:
            self.embedder = SentenceTransformer(self.embedding_model_name, local_files_only=True)
        except Exception:
            self.embedder = SentenceTransformer(self.embedding_model_name)
        emb = self.embedder.encode(
            self.corpus,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        self.embeddings = np.ascontiguousarray(emb, dtype="float32")
        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(self.embeddings)
        if cache_dir is not None:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.faiss_index, str(cache_path / "corpus.faiss"))

    def warm_queries(self, problems: list[str]):
        """Batch-encode unique query texts for fast repeated evaluation across methods/ablations."""
        if self.backend != "faiss":
            return
        missing = [p for p in dict.fromkeys(problems) if p not in self._query_cache]
        if not missing:
            return
        embs = self.embedder.encode(
            missing,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        for p, vec in zip(missing, embs):
            self._query_cache[p] = np.ascontiguousarray(vec.reshape(1, -1), dtype="float32")

    def query_vector(self, problem: str):
        if self.backend == "faiss":
            if problem not in self._query_cache:
                q = self.embedder.encode(
                    [problem],
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype("float32")
                self._query_cache[problem] = np.ascontiguousarray(q, dtype="float32")
            return self._query_cache[problem]
        return normalize(self.vectorizer.transform([problem]))

    def semantic_scores(self, problem: str) -> np.ndarray:
        q = self.query_vector(problem)
        if self.backend == "faiss":
            k_all = len(self.rows)
            dists, idxs = self.faiss_index.search(q, k_all)
            scores = np.zeros(k_all, dtype=np.float32)
            for rank_pos, doc_idx in enumerate(idxs[0]):
                if doc_idx >= 0:
                    scores[doc_idx] = dists[0][rank_pos]
            return scores
        return cosine_similarity(q, self.X)[0]

    def bm25_scores(self, problem: str) -> np.ndarray:
        if self.bm25_vectorizer is None or self.bm25_matrix is None or self.bm25_matrix.shape[1] == 0:
            return np.zeros(len(self.rows), dtype=np.float32)
        q_vec = self.bm25_vectorizer.transform([problem]).astype(np.float32)
        if q_vec.nnz == 0:
            return np.zeros(len(self.rows), dtype=np.float32)
        return self.bm25_matrix.dot(q_vec.T).toarray().ravel().astype(np.float32)

    def hybrid_scores(
        self,
        problem: str,
        alpha: float = 0.5,
        fusion: str = "rrf",
        rrf_k: int = 60,
    ) -> np.ndarray:
        sem = self.semantic_scores(problem)
        bm25 = self.bm25_scores(problem)
        mode = fusion.lower()
        if mode == "rrf":
            rank_sem = rankdata(-sem, method="min")
            rank_bm25 = rankdata(-bm25, method="min")
            return ((1.0 - alpha) / (rrf_k + rank_bm25) + alpha / (rrf_k + rank_sem)).astype(np.float32)
        if mode == "minmax":
            return ((1.0 - alpha) * _minmax_norm(bm25) + alpha * _minmax_norm(sem)).astype(np.float32)
        raise ValueError(f"Unsupported hybrid fusion mode: {fusion}")

    def semantic_topk(self, problem: str, k: int) -> list[int]:
        if self.backend == "faiss":
            q = self.query_vector(problem)
            _, idxs = self.faiss_index.search(q, min(k, len(self.rows)))
            return [int(i) for i in idxs[0] if i >= 0]
        scores = self.semantic_scores(problem)
        return sorted(range(len(self.rows)), key=lambda i: scores[i], reverse=True)[:k]

    def query_tags(self, problem: str) -> set[str]:
        return algorithm_tags(problem, "")

    def algorithm_similarity(self, i: int, j: int) -> float:
        return jaccard(self.tags[i], self.tags[j])
