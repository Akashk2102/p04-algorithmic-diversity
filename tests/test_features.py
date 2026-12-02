from src.data import clean_and_deduplicate
from src.features import algorithm_tags, jaccard


def test_tags():
    tags = algorithm_tags("find shortest path", "from collections import deque\nq=deque()\nwhile q:\n pass")
    assert "queue_bfs" in tags


def test_extended_tags():
    assert "trees" in algorithm_tags("Find LCA in binary tree", "root.left")
    assert "backtracking" in algorithm_tags("Generate all subsets using backtracking", "")
    assert "bit_manipulation" in algorithm_tags("Compute bitmask xor", "mask ^= (1 << i)")


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_clean_and_deduplicate():
    rows = [
        {"id": "1", "problem_id": "p1", "input": "sum array", "solution": "print(sum(a))"},
        {"id": "2", "problem_id": "p1", "input": "sum array", "solution": "print(sum(a))"},
        {"id": "3", "problem_id": "p2", "input": "", "solution": "print(1)"},
        {"id": "4", "problem_id": "p3", "input": "sort array", "solution": "print(sorted(a))"},
    ]
    cleaned, stats = clean_and_deduplicate(rows)
    assert len(cleaned) == 2
    assert stats["removed_invalid"] == 1
    assert stats["removed_exact_duplicates"] == 1
