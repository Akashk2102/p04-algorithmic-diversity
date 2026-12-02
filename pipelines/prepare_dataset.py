from __future__ import annotations
import argparse
from datasets import load_dataset
from src.data import clean_and_deduplicate, normalize_record, save_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="nvidia/OpenCodeReasoning")
    ap.add_argument("--split", default="split_0")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--output", default="data/opencode_sample.jsonl")
    args = ap.parse_args()
    ds = load_dataset(args.dataset, "split_0", split=args.split)
    raw = [normalize_record(dict(r), i) for i, r in enumerate(ds.select(range(min(args.limit, len(ds)))))]
    rows, stats = clean_and_deduplicate(raw)
    save_jsonl(rows, args.output)
    print(f"Cleaning stats: {stats}")
    print(f"Saved {len(rows)} cleaned records to {args.output}")


if __name__ == "__main__":
    main()
