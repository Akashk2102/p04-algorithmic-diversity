"""
Master 1-Click Runner for Project 04: Algorithmic Diversity Retrieval for Code Generation.
This script automatically:
1. Verifies the Python environment and required dependencies (FAISS, Sentence Transformers, etc.).
2. Runs the automated pytest suite.
3. Validates automated algorithm tags against gold-labeled benchmark cases.
4. Executes the main multi-seed FAISS retrieval & ablation experiment under an equal token budget.
5. Generates Matplotlib & Seaborn visualizations in figures/.
6. Verifies all result artifacts and reports.
"""

import sys
import os
import subprocess
import time

def print_header(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def main():
    start_time = time.time()
    print_header("PROJECT 04: AUTOMATED SYSTEM VERIFICATION & RUNNER")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version   : {sys.version.split()[0]}")
    print(f"Working Directory: {os.getcwd()}")

    # 1. Dependency Check
    print_header("Step 1: Checking Required Dependencies")
    required_packages = [
        "numpy", "pandas", "yaml", "sklearn", "torch",
        "transformers", "sentence_transformers", "faiss",
        "matplotlib", "seaborn", "pytest",
    ]
    missing = []
    for pkg in required_packages:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:<22} ({ver})")
        except ImportError:
            missing.append(pkg)
            print(f"  [MISSING] {pkg}")

    if missing:
        print(f"\n[ERROR] Missing required dependencies: {missing}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)

    # 2. Run Pytest Suite
    print_header("Step 2: Running Automated Unit Test Suite (pytest)")
    test_res = subprocess.run([sys.executable, "-m", "pytest", "-q"])
    if test_res.returncode != 0:
        print("[ERROR] Unit tests failed!")
        sys.exit(test_res.returncode)

    # 3. Validate Algorithm Labels
    print_header("Step 3: Validating Automated Algorithm Tags")
    val_res = subprocess.run([sys.executable, "-m", "pipelines.validate_labels"])
    if val_res.returncode != 0:
        print("[ERROR] Label validation failed!")
        sys.exit(val_res.returncode)

    # 4. Run Main Retrieval Experiment (FAISS + Equal Token Budget + Multi-Seed)
    print_header("Step 4: Running Main Retrieval Experiment (FAISS, Budget=1500, 3 Seeds)")
    exp_res = subprocess.run([sys.executable, "-m", "pipelines.run_experiment", "--config", "configs/experiment.yaml"])
    if exp_res.returncode != 0:
        print("\n[ERROR] Retrieval experiment encountered an error.")
        sys.exit(exp_res.returncode)

    # 5. Generate Charts
    print_header("Step 5: Generating Matplotlib / Seaborn Visualizations")
    chart_res = subprocess.run([sys.executable, "-m", "pipelines.generate_charts"])
    if chart_res.returncode != 0:
        print("\n[WARNING] Chart generation encountered an error.")

    # 6. Display Results Summary
    print_header("Step 6: Verified Output Artifacts")
    artifacts = [
        "results/experiment/baseline_table.csv",
        "results/experiment/multi_seed_summary.csv",
        "results/experiment/ablation_table.csv",
        "results/experiment/tag_validation_report.json",
        "results/experiment/eda_and_leakage.json",
        "results/codegen/execution_accuracy_table.csv",
        "results/codegen/error_taxonomy.csv",
        "figures/fig_baseline_comparison.png",
        "figures/fig_ablation_study.png",
        "figures/fig_efficiency_tokens.png",
        "FINAL_PROJECT_REPORT.docx",
        "FINAL_PROJECT_REPORT.tex",
    ]
    for art in artifacts:
        if os.path.exists(art):
            size_kb = os.path.getsize(art) / 1024
            print(f"  [EXISTS] {art:<48} ({size_kb:.1f} KB)")
        else:
            print(f"  [NOT FOUND] {art}")

    elapsed = time.time() - start_time
    print_header(f"ALL STEPS COMPLETED IN {elapsed:.2f} SECONDS")


if __name__ == "__main__":
    main()
