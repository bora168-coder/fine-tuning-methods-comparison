""" "
Summarize.py
Read results/results.csv and print a comparison table:
mean ± standard deviation over seeds, for each method.
"""

import sys

import pandas as pd
from scipy import stats

CSV = sys.agrv[1] if len(sys.argv) > 1 else "results/results.csv"
METRICS = [
    "test_accuracy",
    "test_f1_macro",
    "train_time_min",
    "peak_vram_gb",
    "latency_ms",
    "trainable_pct",
]

df = pd.read_csv(CSV)

# Table: mean ± std for each method
summary = df.groupby("method")[METRICS].agg(["mean", "std"])
table = pd.DataFrame(index=summary.index)
for m in METRICS:
    table[m] = (
        (summary[m]["mean"].round(4).astype(str))
        + "±"
        + summary[m]["std"].round(4).astype((str))
    )

table["n_seeds"] = df.groupby("method")["seed"].nunique()

print("\n=== COMPARSION (mean ± std over seeds) ===")
print(table.to_string())
table.to_csv("results/summary_table.csv")
print("\nSaved: results/summary_table.csv")

# Paired t-test on F1 (only seeds that both method have)
pivot = df.pivot_table(index="seed", columns="method", values="test_f1_macro").dropna()
if {"full", "lora"} <= set(pivot.columns) and len(pivot) >= 2:
    t, p = stats.ttest_rel(pivot["full"], pivot["lora"])
    print(f"\nPaired t-test on F1 ({len(pivot)} seeds): t = {t:.3f}, p = {p: .4f}")
    print("p < 0.05 means the F1 difference is statistically significant.")
else:
    print("\nNeed at least 2 shared seeds for both methods to run the t-test.")
