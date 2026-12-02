"""
Generates publication-ready Matplotlib & Seaborn visualizations from measured experiment CSVs.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
FIG_DIR = Path("figures")


def plot_baseline_comparison(baseline_csv: Path):
    if not baseline_csv.exists():
        return
    df = pd.read_csv(baseline_csv)
    order = ["random", "semantic", "mmr", "algorithm_aware"]
    df = df.set_index("method").reindex([m for m in order if m in df["method"].values]).reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    palette = ["#94a3b8", "#3b82f6", "#f59e0b", "#10b981"]

    sns.barplot(data=df, x="method", y="query_algorithm_coverage", palette=palette, ax=axes[0], hue="method", legend=False)
    axes[0].set_title("Query Algorithm Coverage (Higher is Better)")
    axes[0].set_ylabel("Matched Target Tags")
    axes[0].tick_params(axis="x", rotation=18)

    sns.barplot(data=df, x="method", y="mean_pair_algorithm_similarity", palette=palette, ax=axes[1], hue="method", legend=False)
    axes[1].set_title("Pairwise Redundancy (Lower is Better)")
    axes[1].set_ylabel("Mean Jaccard Similarity")
    axes[1].tick_params(axis="x", rotation=18)

    sns.barplot(data=df, x="method", y="recall_at_k", palette=palette, ax=axes[2], hue="method", legend=False)
    axes[2].set_title("Algorithmic Recall@K (Higher is Better)")
    axes[2].set_ylabel("Recall@K")
    axes[2].set_ylim(0, 1.0)
    axes[2].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_baseline_comparison.png", dpi=200)
    plt.close()


def plot_ablation_lambda(ablation_csv: Path):
    if not ablation_csv.exists():
        return
    df = pd.read_csv(ablation_csv)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=df, x="variant", y="query_algorithm_coverage", color="#3b82f6", alpha=0.85, ax=ax1)
    ax1.set_ylabel("Query Algorithm Coverage", color="#1d4ed8")
    ax1.tick_params(axis="x", rotation=22)

    ax2 = ax1.twinx()
    sns.lineplot(data=df, x="variant", y="mean_pair_algorithm_similarity", color="#ef4444", marker="o", linewidth=2.2, ax=ax2)
    ax2.set_ylabel("Mean Pairwise Redundancy", color="#b91c1c")
    ax1.set_title("Ablation Study: Diversity Weight & Query Tag Relevance")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_ablation_study.png", dpi=200)
    plt.close()


def plot_efficiency_and_tokens(baseline_csv: Path):
    if not baseline_csv.exists():
        return
    df = pd.read_csv(baseline_csv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    palette = ["#10b981", "#f59e0b", "#94a3b8", "#3b82f6"]

    sns.barplot(data=df, x="method", y="prompt_tokens", palette=palette, ax=ax1, hue="method", legend=False)
    ax1.set_title("Average Prompt Tokens (Equal Budget Cap)")
    ax1.set_ylabel("Tokens per Prompt")
    ax1.tick_params(axis="x", rotation=18)

    sns.barplot(data=df, x="method", y="retrieval_ms", palette=palette, ax=ax2, hue="method", legend=False)
    ax2.set_title("Retrieval Latency (ms / query)")
    ax2.set_ylabel("Milliseconds")
    ax2.tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_efficiency_tokens.png", dpi=200)
    plt.close()


def plot_error_taxonomy(taxonomy_csv: Path):
    if not taxonomy_csv.exists():
        return
    df = pd.read_csv(taxonomy_csv, index_col=0)
    ax = df.plot(kind="bar", stacked=True, figsize=(8.5, 4.8), colormap="Set2")
    ax.set_title("Code Generation Failure Taxonomy Across Retrieval Methods")
    ax.set_xlabel("Retrieval Method")
    ax.set_ylabel("Number of Queries")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_error_taxonomy.png", dpi=200)
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_baseline_comparison(Path("results/experiment/baseline_table.csv"))
    plot_ablation_lambda(Path("results/experiment/ablation_table.csv"))
    plot_efficiency_and_tokens(Path("results/experiment/baseline_table.csv"))
    plot_error_taxonomy(Path("results/codegen/error_taxonomy.csv"))
    print(f"Generated charts in {FIG_DIR}/:")
    for p in sorted(FIG_DIR.glob("fig_*.png")):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
