# Reproducing the paper

**Agreement Is Not Correctness: Testing Explanations of Day-Ahead Electricity Demand Forecasts Against a Known Truth**
Ahmad J. A. Hijazi, Esteban García-Cuesta, Beatriz García. International Conference on Future Energy Solutions (FES 2027).

## Steps

1. Run the pipeline (deep plan, 10 seeds). It writes `results/deep/tables/`.
2. Run the extension run. It writes `results/extensions/`.
3. Run the Portugal replication. It writes `results/portugal/`.
4. `python paper_stats.py --tables results/deep/tables --extensions results/extensions` recomputes every test and correlation quoted in the text and writes `paper_stats.csv`.
5. `python make_paper_figures.py --tables results/deep/tables --out figures` draws Figs. 1 to 3.

## Where each table and figure comes from

| In the paper | File |
|---|---|
| Table 1 (design decisions) | Text. DINN and GRU numbers come from the fixed-lag run log |
| Table 2 (indicators) | Definitions only |
| Table 3 (altered copies) | `results/deep/tables/C1_metrics_vs_truth_controls.csv` |
| Table 4 (benchmark) | `results/deep/tables/B1_correctness_bench_default.csv` and `C2_faithful_vs_correct.csv` |
| Table 5 (injected effects) | `results/deep/tables/D1_injected_truth.csv` |
| Table 6 (Portugal) | `results/portugal/S1_synthetic_correctness.csv`, `S3_hidden_driver.csv`, `C1_injected_truth.csv`, `D2_sunday_natural.csv`, `A1_accuracy.csv` |
| Fig. 1 | `make_paper_figures.py` from `C1_metrics_vs_truth_controls.csv` |
| Fig. 2 | `make_paper_figures.py` from `B1_correctness_bench_default.csv` and `all_scores.csv` |
| Fig. 3 | `make_paper_figures.py` from `all_scores.csv` (benchmark versions with hidden driver 0, 600, 1,200, 2,400) |
| Accuracy and Diebold-Mariano (Sec. Accuracy) | `A1_accuracy_real.csv`, `A2_diebold_mariano.csv` |
| Metric vs truth Spearman (RQ1) | `C3_metric_ranking_agreement.csv` |
| Wilcoxon tests, Spearman 0.86, per-seed means | `paper_stats.py` → `paper_stats.csv` |
| Interventional TreeSHAP, max-sensitivity | `results/extensions/A1_window_aggregation.csv`, `D1_indicators.csv` |
| RETAIN agreement (RQ3) | `F1_retain_agreement.csv`, `F2_retain_correctness.csv` |

## Data and licences

The code licence (see `LICENSE`) covers the code only. The data keep their own licences:

| Data | Source | Licence |
|---|---|---|
| Spanish demand, generation, weather 2015 to 2018 | Kaggle, "Hourly energy demand generation and weather" (N. Jhana, 2019) | TO CONFIRM on the Kaggle page |
| Portuguese demand | Open Power System Data, time series package 2020-10-06, doi:10.25832/time_series/2020-10-06 | TO CONFIRM |
| Portuguese weather | Open-Meteo historical archive, doi:10.5281/zenodo.7970649 | TO CONFIRM |

The data are not redistributed in this repository. Download them from the sources above.
