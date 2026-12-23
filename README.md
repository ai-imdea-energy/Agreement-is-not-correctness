# Agreement Is Not Correctness

Code for the paper **"Agreement Is Not Correctness: Testing Explanations of Day-Ahead Electricity Demand Forecasts Against a Known Truth"** (Ahmad J. A. Hijazi, Esteban García-Cuesta, Beatriz García-Jiménez; under review).

The paper treats an explanation of a forecast as a claim that can be wrong. Hourly electricity demand is forecast one day ahead with Ridge, XGBoost, LSTM, Transformer, Temporal Fusion Transformer (TFT) and RETAIN models. Their explanations (SHAP variants, Integrated Gradients, built-in importances) are scored against a synthetic copy of the system in which the true effect of every driver is recorded at every hour, and against effects of known size injected into real data.

## Contents

```
agreement_is_not_correctness.py       every experiment, in one script for the terminal
Agreement_Is_Not_Correctness.ipynb    the same code as a notebook
paper_stats.py                        Wilcoxon tests, Holm correction and Spearman correlation between settings
make_paper_figures.py                 Figs. 2 and 3 of the paper
src/                                  model, training and attribution modules used by Part 3
data/                                 place the downloaded data here (see Data)
requirements.txt
```

## The notebook

| Part | Content | Used in the paper for |
|---|---|---|
| 1 | Main pipeline: hyperparameter search, real data, injected effects, synthetic benchmark (seven versions), benchmark fitted to the real data, statistics, figures | Accuracy, Tables 3 to 6, Figs. 2 and 3, RQ1 to RQ3 |
| 2 | Real-data checks: size check, natural experiments, signatures, benchmark sensitivity | Sunday drop check, TFT selection weights (Table 6) |
| 3 | Intrinsic and post-hoc explanations of the same RETAIN model, fixed-lag protocol | DINN and GRU rows of Table 1 |
| 4 | Renewable sources under a hidden demand driver | Not used in this paper |
| 5 | Replication on Portugal | Table 7 |
| 6 | Combining SHAP over the window, LIME, quality indicators, correlated inputs | Window rule (Table 1) |
| 7 | Causal reference | Companion paper |
| 8 | Demand history as a shortcut | Companion paper |

One settings cell at the top sets the plan for every part:

| Plan | Seeds | Neural training | Explained hours | Hyperparameter search |
|---|---|---|---|---|
| `smoke` | 1 (2 in Part 7) | 2 or 3 epochs | under 200 | 1 or 2 trials |
| `deep` | 10 | up to 150 epochs, patience 15 | 1,000 | 60 trials, up to 40 epochs each |

## Setup

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Download the Spanish data into `data/` before running (see [Data](#data)).

## Running from a terminal (virtual machine, server)

```bash
python agreement_is_not_correctness.py --plan smoke        # every part with tiny settings: checks the whole script
nohup python agreement_is_not_correctness.py --plan deep > run.log 2>&1 &     # the runs of the paper, keeps going after logout
tail -f run.log
python paper_stats.py                                       # numbers quoted in the text
python make_paper_figures.py                                # Figs. 2 and 3
```

Useful options: `--parts 1,5` runs only some parts, `--stages bench,stats` and `--models TFT,XGBoost` restrict Part 1, and `--seeds`, `--max-epochs`, `--patience`, `--n-explain`, `--tune-trials`, `--tune-epochs` change the deep plan. `--help` lists everything. Each part runs in its own process and writes its own log to `results/logs/`. If one part fails, the others still run and the summary at the end names the failed ones. Running the same command again skips everything that is already finished.

## Running as a notebook

```bash
python -m jupyterlab
```

1. Set `PLAN = "smoke"` in the settings cell and run all cells. This checks every part with tiny settings.
2. Set `PLAN = "deep"` and run all cells.

The deep plan is a long run. It trains several hundred neural models, and Part 1 alone trains about 550. A GPU is used automatically when available and is strongly recommended. Every finished run is saved under `results/`, so after an interruption, run all again and the notebook continues where it stopped. Each part can also be run on its own after the settings cell.

## Reproducibility

* All runs use fixed seeds. Results on other hardware or library versions can differ in the last digits, mostly for the neural models.
* Nothing selects seeds, runs or settings by test-set results. Hyperparameters are chosen on the validation period only.
* The real-data pipelines start with an automatic leakage audit: one demand value is raised by 100,000 MW, all features are rebuilt, and the run stops if any feature issued before that value changes.

## Data

The data are not included. Download them before running.

**Spain** (Parts 1 to 4, 6 to 8)
"Hourly energy demand generation and weather", N. Jhana, Kaggle, 2019:
https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather
Place `energy_dataset.csv` and `weather_features.csv` in `data/`.
Demand and generation originate from the ENTSO-E Transparency Platform, prices from Red Eléctrica de España, weather from OpenWeather. Use is subject to the terms shown on the Kaggle page.

**Portugal** (Part 5)
Downloaded automatically by Part 5 into `data/portugal/` (about 135 MB).
Load: Open Power System Data, time series 2020-10-06, doi:10.25832/time_series/2020-10-06.
Weather: Open-Meteo historical weather archive (CC BY 4.0), doi:10.5281/zenodo.7970649.

**Synthetic benchmark**
Generated by the code from fixed seeds; no files needed.

## Where each table and figure comes from

`T/` = `results/deep_pipeline/deep/tables/`, `V/` = `results/final_validation/final_results_pack_full/`, `P/` = `results/portugal_replication/portugal_results_pack_full/`.

| In the paper | File |
|---|---|
| Table 1 (design decisions) | Text. DINN and GRU numbers: fixed-lag run of Part 3 |
| Table 2 (indicators) | Definitions only |
| Table 3 (altered copies) | `T/C1_metrics_vs_truth_controls.csv` |
| Table 4 (benchmark) | `T/B1_correctness_bench_default.csv`, `T/C2_faithful_vs_correct.csv` |
| Table 5 (injected effects) | `T/D1_injected_truth.csv` |
| Table 6 (intrinsic vs SHAP, RQ3) | `T/F1_retain_agreement.csv`, `T/F2_retain_correctness.csv`, `V/E3_agreement.csv` (TFT selection weights, Part 2) |
| Table 7 (Portugal) | `P/S1_synthetic_correctness.csv`, `P/S3_hidden_driver.csv`, `P/C1_injected_truth.csv`, `P/D2_sunday_natural.csv`, `P/A1_accuracy.csv` |
| Fig. 1 | Illustration drawn in the paper (constructed values) |
| Fig. 2 | `make_paper_figures.py`, from `T/B1_correctness_bench_default.csv` and `T/all_scores.csv` |
| Fig. 3 | `make_paper_figures.py`, from `T/all_scores.csv` |
| Accuracy and Diebold-Mariano tests | `T/A1_accuracy_real.csv`, `T/A2_diebold_mariano.csv` |
| Indicators against the truth (RQ1) | `T/C3_metric_ranking_agreement.csv` |
| Wilcoxon, Holm, Spearman between settings | `paper_stats.py` → `T/paper_stats.csv` |

## Citation

```
A. J. A. Hijazi, E. García-Cuesta, B. García-Jiménez, "Agreement Is Not Correctness: Testing Explanations of
Day-Ahead Electricity Demand Forecasts Against a Known Truth", under review.
```
See also [`CITATION.cff`](CITATION.cff).
