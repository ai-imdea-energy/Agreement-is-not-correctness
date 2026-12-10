#!/usr/bin/env python3
"""Statistics quoted in the text of the paper, recomputed from the result tables.

  python paper_stats.py --tables results/deep/tables --extensions results/extensions

Writes paper_stats.csv next to the tables and prints each number with the
sentence of the paper that uses it.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--tables", default="results/deep/tables")
ap.add_argument("--extensions", default="results/extensions",
                help="folder with A1_window_aggregation.csv and D1_indicators.csv")
args = ap.parse_args()

s = pd.read_csv(os.path.join(args.tables, "all_scores.csv"))
s = s[s["variant"] == "with lags"]                      # 'nolags' runs are a separate check
s["setting"] = s["dataset"].str.split(":").str[0] + ":" + s["condition"]
BENCH, INJ = "bench:default", "injected:injected"
MAIN = ["TFT, SHAP", "Transformer, SHAP", "RETAIN, SHAP", "LSTM, SHAP",
        "RETAIN, exact intrinsic", "Ridge, exact", "XGBoost, TreeSHAP"]
rows = []


def add(where, what, value):
    rows.append({"where in paper": where, "quantity": what, "value": value})
    print(f"{where:<14} {what:<70} {value}")


# Magnitude correctness is computed per seed, then averaged (Sec. 4.3)
for setting, label in [(BENCH, "benchmark"), (INJ, "injected")]:
    m = s[(s["setting"] == setting) & s["explainer"].isin(MAIN)].groupby("explainer")["magnitude_correctness"].mean()
    for e in MAIN:
        add("Tables 4, 5", f"mean over seeds, {label}: {e}", round(float(m[e]), 3))

# Paired Wilcoxon tests, TFT against the other SHAP explanations (Sec. 5.3, 5.4, abstract)
for setting, label, others in [(BENCH, "benchmark", ["Transformer, SHAP", "LSTM, SHAP", "RETAIN, SHAP"]),
                               (INJ, "injected", ["Transformer, SHAP", "LSTM, SHAP", "RETAIN, SHAP", "XGBoost, TreeSHAP"])]:
    piv = s[s["setting"] == setting].pivot_table(index="seed", columns="explainer", values="magnitude_correctness")
    ps = []
    for o in others:
        x = piv[["TFT, SHAP", o]].dropna()
        p = float(stats.wilcoxon(x.iloc[:, 0], x.iloc[:, 1]).pvalue)
        better = int((x.iloc[:, 0] > x.iloc[:, 1]).sum())
        ps.append(p)
        add("Sec. 5.3/5.4", f"{label}: TFT vs {o}, seeds TFT better / Wilcoxon p", f"{better}/{len(x)}, p = {p:.4f}")
    if label == "benchmark":
        order = np.argsort(ps)
        holm = np.maximum.accumulate([min(1, (len(ps) - i) * ps[j]) for i, j in enumerate(order)])
        add("Sec. 5.3", "benchmark: largest Holm-adjusted p of the three tests", round(float(holm.max()), 4))

# Spearman between the benchmark and injected rankings (Sec. 5.4)
bm = s[s["setting"] == BENCH].groupby("explainer")["magnitude_correctness"].mean()[MAIN]
im = s[s["setting"] == INJ].groupby("explainer")["magnitude_correctness"].mean()[MAIN]
rho, p = stats.spearmanr(bm, im)
add("Sec. 5.4", "Spearman, benchmark vs injected ranking (unrounded means)", f"{rho:.3f}, p = {p:.3f}")
rho_r, _ = stats.spearmanr(bm.round(2), im.round(2))
add("Sec. 5.4", "same with values rounded to 2 decimals (ties appear)", round(float(rho_r), 3))

# Interventional TreeSHAP and max-sensitivity from the extension run (Sec. 5.2, 5.3)
a1 = os.path.join(args.extensions, "A1_window_aggregation.csv")
d1 = os.path.join(args.extensions, "D1_indicators.csv")
if os.path.exists(a1):
    A = pd.read_csv(a1, header=[0, 1], index_col=0)
    mc = A[("magnitude_correctness", "mean")]
    for e in ["XGBoost, TreeSHAP interventional", "XGBoost, TreeSHAP path-dependent (paper)", "TFT, SHAP sum over lags (paper)"]:
        add("Sec. 5.3", f"extension run, magnitude correctness: {e}", round(float(mc[e]), 3))
if os.path.exists(d1):
    D = pd.read_csv(d1, index_col=0)
    for e, v in D["max_sensitivity"].dropna().items():
        add("Sec. 5.2", f"extension run, max-sensitivity: {e}", round(float(v), 3))

out = os.path.join(args.tables, "paper_stats.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("written", out)
