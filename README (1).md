# Agreement Is Not Correctness

Code for the paper **"Agreement Is Not Correctness: Testing Explanations of Day-Ahead Electricity Demand Forecasts Against a Known Truth"** (Ahmad J. A. Hijazi, Esteban García-Cuesta, Beatriz García; FES 2027).

The paper treats an explanation of a forecast as a claim that can be wrong. Hourly electricity demand is forecast one day ahead with Ridge, XGBoost, LSTM, Transformer, Temporal Fusion Transformer (TFT) and RETAIN models. Their explanations (SHAP variants, Integrated Gradients, built-in importances) are scored against a synthetic copy of the system in which the true effect of every driver is recorded at every hour, and against effects of known size injected into real data.

To rebuild every table, figure and number of the paper, see [`REPRODUCE.md`](REPRODUCE.md).

## Contents

```
agreement_is_not_correctness.py       every experiment, in one script for the terminal
Agreement_Is_Not_Correctness.ipynb    the same code as a notebook
paper_stats.py                        tests and correlations quoted in the text
make_paper_figures.py                 Figs. 1 to 3 of the paper
src/                                  model, training and attribution modules used by Part 3
data/                                 Spain and Portugal data (sources and licences in data/README.md and REPRODUCE.md)
requirements.txt
```

## The notebook

| Part | Content | Used in the paper for |
|---|---|---|
| 1 | Main pipeline: hyperparameter search, real data, injected effects, synthetic benchmark (seven versions), benchmark fitted to the real data, statistics, figures | Accuracy, Tables 3 to 5, Figs. 1 to 3, RQ1 to RQ3 |
| 2 | Real-data checks: size check, natural experiments, signatures, benchmark sensitivity | Sunday drop check, ranking transfer to injected data |
| 3 | Intrinsic and post-hoc explanations of the same RETAIN model, fixed-lag protocol | DINN and GRU rows of Table 1 |
| 4 | Renewable sources under a hidden demand driver | Not used in this paper |
| 5 | Replication on Portugal | Table 6 |
| 6 | Combining SHAP over the window, LIME, quality indicators, correlated inputs | Window rule (Table 1), interventional TreeSHAP, max-sensitivity |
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

The data is included in `data/`. Its sources are listed in [`data/README.md`](data/README.md).

## Running from a terminal (virtual machine, server)

```bash
python agreement_is_not_correctness.py --plan smoke        # every part with tiny settings: checks the whole script
nohup python agreement_is_not_correctness.py --plan deep > run.log 2>&1 &     # the runs of the paper, keeps going after logout
tail -f run.log
python paper_stats.py                                       # numbers quoted in the text
python make_paper_figures.py                                # Figs. 1 to 3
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

## Licence

The code is under the MIT licence (`LICENSE`). The data keep the licences of their sources, listed in [`REPRODUCE.md`](REPRODUCE.md).

## Citation

```
A. J. A. Hijazi, E. García-Cuesta, B. García, "Agreement Is Not Correctness: Testing Explanations of
Day-Ahead Electricity Demand Forecasts Against a Known Truth", International Conference on Future
Energy Solutions (FES 2027), 2027.
```
See also [`CITATION.cff`](CITATION.cff).
