# Reproducing the paper

**Agreement Is Not Correctness: Testing Explanations of Day-Ahead Electricity Demand Forecasts Against a Known Truth**
Ahmad J. A. Hijazi, Esteban García-Cuesta, Beatriz García. International Conference on Future Energy Solutions (FES 2027).

## Steps

1. `python agreement_is_not_correctness.py --plan deep` runs every part. Part 1 writes `results/deep_pipeline/deep/tables/`, Part 5 writes `results/portugal_replication/`, Part 6 writes `results/extensions/`.
2. `python paper_stats.py` recomputes every test and correlation quoted in the text and writes `paper_stats.csv` next to the Part 1 tables.
3. `python make_paper_figures.py` draws Figs. 1 to 3 into `results/paper_figures/`.

## Where each table and figure comes from

`T/` = `results/deep_pipeline/deep/tables/`, `X/` = `results/extensions/extensions_results_pack_full/`, `P/` = `results/portugal_replication/portugal_results_pack_full/`.

| In the paper | File |
|---|---|
| Table 1 (design decisions) | Text. DINN and GRU numbers come from the fixed-lag run of Part 3 |
| Table 2 (indicators) | Definitions only |
| Table 3 (altered copies) | `T/C1_metrics_vs_truth_controls.csv` |
| Table 4 (benchmark) | `T/B1_correctness_bench_default.csv`, `T/C2_faithful_vs_correct.csv` |
| Table 5 (injected effects) | `T/D1_injected_truth.csv` |
| Table 6 (Portugal) | `P/S1_synthetic_correctness.csv`, `P/S3_hidden_driver.csv`, `P/C1_injected_truth.csv`, `P/D2_sunday_natural.csv`, `P/A1_accuracy.csv` |
| Fig. 1 | `make_paper_figures.py`, from `T/C1_metrics_vs_truth_controls.csv` |
| Fig. 2 | `make_paper_figures.py`, from `T/B1_correctness_bench_default.csv` and `T/all_scores.csv` |
| Fig. 3 | `make_paper_figures.py`, from `T/all_scores.csv` |
| Accuracy and Diebold-Mariano tests | `T/A1_accuracy_real.csv`, `T/A2_diebold_mariano.csv` |
| Indicators against the truth (RQ1) | `T/C3_metric_ranking_agreement.csv` |
| Wilcoxon tests, Spearman between settings, per-seed means | `paper_stats.py` → `T/paper_stats.csv` |
| Interventional TreeSHAP, max-sensitivity | `X/A1_window_aggregation.csv`, `X/D1_indicators.csv` |
| RETAIN agreement and correctness (RQ3) | `T/F1_retain_agreement.csv`, `T/F2_retain_correctness.csv` |

## Data and licences

The MIT licence in `LICENSE` covers the code only. The files in `data/` keep the licences of their sources:

| Data | Source | Licence |
|---|---|---|
| `data/energy_dataset.csv`, `data/weather_features.csv` | Kaggle, "Hourly energy demand generation and weather" (N. Jhana, 2019) | TO CONFIRM |
| `data/portugal/energy_dataset.csv` (load) | Open Power System Data, time series 2020-10-06, doi:10.25832/time_series/2020-10-06 | TO CONFIRM |
| `data/portugal/weather_features.csv` | Open-Meteo historical weather archive, doi:10.5281/zenodo.7970649 | TO CONFIRM |

If a source does not allow redistribution, remove its files from `data/` and keep only the download instructions in `data/README.md`.
