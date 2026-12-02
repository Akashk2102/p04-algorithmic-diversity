"""
Validates automated regex/AST algorithm tagging against a curated gold-labeled benchmark set.
Never trust automated tagging blindly: reports per-tag and micro Precision, Recall, and F1.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from src.features import ALGORITHM_TAGS, algorithm_tags

# Hand-annotated gold-standard competitive programming snippets & descriptions covering core algorithm categories.
GOLD_VALIDATION_CASES = [
    {
        "id": "gold_bfs_shortest_path",
        "input": "Find the shortest path in an unweighted graph using breadth-first search.",
        "solution": "from collections import deque\ndef bfs(adj, start):\n    q = deque([start])\n    visited = {start}\n    while q:\n        u = q.popleft()\n        for v in adj[u]:\n            if v not in visited:\n                visited.add(v); q.append(v)\n    return visited",
        "gold_tags": {"queue_bfs", "graph", "dfs"},
    },
    {
        "id": "gold_dp_knapsack",
        "input": "Solve the 0-1 knapsack dynamic programming optimization problem.",
        "solution": "def solve(w, val, cap):\n    dp = [0] * (cap + 1)\n    for i in range(len(w)):\n        for c in range(cap, w[i] - 1, -1):\n            dp[c] = max(dp[c], dp[c - w[i]] + val[i])\n    return dp[cap]",
        "gold_tags": {"dynamic_programming"},
    },
    {
        "id": "gold_binary_search",
        "input": "Find the minimum valid threshold using binary search over sorted answers.",
        "solution": "def search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1",
        "gold_tags": {"binary_search", "sorting"},
    },
    {
        "id": "gold_two_pointer_window",
        "input": "Use two pointers and a sliding window to find the longest subarray with sum <= k.",
        "solution": "def max_len(nums, k):\n    left = 0\n    cur = 0\n    best = 0\n    for right in range(len(nums)):\n        cur += nums[right]\n        while cur > k:\n            cur -= nums[left]\n            left += 1\n        best = max(best, right - left + 1)\n    return best",
        "gold_tags": {"two_pointer", "sliding_window"},
    },
    {
        "id": "gold_heap_dijkstra",
        "input": "Compute shortest paths on weighted graph using Dijkstra and priority queue.",
        "solution": "import heapq\ndef dijkstra(adj, src):\n    pq = [(0, src)]\n    dist = {src: 0}\n    while pq:\n        d, u = heapq.heappop(pq)\n        for v, w in adj[u]:\n            heapq.heappush(pq, (d + w, v))\n    return dist",
        "gold_tags": {"heap", "graph", "hash_map"},
    },
    {
        "id": "gold_union_find",
        "input": "Count connected components with disjoint set union-find.",
        "solution": "def make_dsu(n):\n    parent = list(range(n))\n    def find_set(x):\n        while parent[x] != x:\n            x = parent[x]\n        return x\n    return parent, find_set",
        "gold_tags": {"union_find"},
    },
    {
        "id": "gold_trees_lca",
        "input": "Find lowest common ancestor (LCA) in a binary tree.",
        "solution": "def lca(root, p, q):\n    if not root or root == p or root == q:\n        return root\n    l = lca(root.left, p, q)\n    r = lca(root.right, p, q)\n    return root if l and r else (l or r)",
        "gold_tags": {"trees"},
    },
    {
        "id": "gold_backtracking",
        "input": "Generate all permutations and subsets using backtracking.",
        "solution": "def backtrack(nums, path, res):\n    res.append(path[:])\n    for i in range(len(nums)):\n        backtrack(nums[i+1:], path + [nums[i]], res)",
        "gold_tags": {"backtracking"},
    },
    {
        "id": "gold_bit_manipulation",
        "input": "Solve subset DP using bitmask and XOR operations.",
        "solution": "def solve_xor(arr):\n    mask = 0\n    for x in arr:\n        mask ^= (1 << (x % 20))\n    return mask.bit_length()",
        "gold_tags": {"bit_manipulation"},
    },
    {
        "id": "gold_prefix_math",
        "input": "Precompute prefix sum array and compute gcd modulo 10^9+7.",
        "solution": "import math\nfrom itertools import accumulate\ndef solve(arr, a, b):\n    pref = list(accumulate(arr))\n    return pref[-1], math.gcd(a, b)",
        "gold_tags": {"prefix_sum", "math"},
    },
    {
        "id": "gold_stack_string",
        "input": "Check balanced palindrome string using a stack.",
        "solution": "def valid(s):\n    stack = []\n    for ch in s.split():\n        stack.append(ch)\n    if stack:\n        stack.pop()\n    return stack",
        "gold_tags": {"stack", "string"},
    },
    {
        "id": "gold_hash_greedy_sort",
        "input": "Count frequencies with Counter, sort tasks, and choose greedy minimum intervals.",
        "solution": "from collections import Counter\ndef min_tasks(nums):\n    cnt = Counter(nums)\n    nums.sort()\n    return sum(cnt.values())",
        "gold_tags": {"hash_map", "sorting", "greedy"},
    },
]


def main():
    core_keys = set(ALGORITHM_TAGS.keys())
    tp = fp = fn = 0
    per_tag = {t: {"tp": 0, "fp": 0, "fn": 0} for t in sorted(core_keys)}
    case_logs = []

    for case in GOLD_VALIDATION_CASES:
        pred = algorithm_tags(case["input"], case["solution"]) & core_keys
        gold = case["gold_tags"] & core_keys
        c_tp = pred & gold
        c_fp = pred - gold
        c_fn = gold - pred
        tp += len(c_tp)
        fp += len(c_fp)
        fn += len(c_fn)

        for t in c_tp:
            per_tag[t]["tp"] += 1
        for t in c_fp:
            per_tag[t]["fp"] += 1
        for t in c_fn:
            per_tag[t]["fn"] += 1

        case_logs.append({
            "id": case["id"],
            "gold_tags": sorted(gold),
            "predicted_tags": sorted(pred),
            "false_positives": sorted(c_fp),
            "false_negatives": sorted(c_fn),
            "exact_match": pred == gold,
        })

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    tag_rows = []
    for tag, counts in per_tag.items():
        p = counts["tp"] / max(1, counts["tp"] + counts["fp"])
        r = counts["tp"] / max(1, counts["tp"] + counts["fn"])
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        tag_rows.append({"tag": tag, **counts, "precision": p, "recall": r, "f1": f})

    out = Path("results/experiment")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tag_rows).to_csv(out / "tag_validation_per_tag.csv", index=False)

    summary = {
        "num_gold_cases": len(GOLD_VALIDATION_CASES),
        "exact_match_cases": sum(1 for c in case_logs if c["exact_match"]),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "cases": case_logs,
    }
    (out / "tag_validation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Algorithm Tag Validation ({len(GOLD_VALIDATION_CASES)} gold cases):")
    print(f"  Micro Precision: {precision:.4f} | Micro Recall: {recall:.4f} | Micro F1: {f1:.4f}")
    print(f"  Exact Match Rate: {summary['exact_match_cases']}/{len(GOLD_VALIDATION_CASES)}")
    print(f"  Saved report to: {out / 'tag_validation_report.json'}")


if __name__ == "__main__":
    main()
