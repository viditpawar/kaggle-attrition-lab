<div align="center">

# Predicting Employee Attrition

**55th of 3,524 teams (top 2%) in [Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12)**

![Kaggle rank](https://img.shields.io/badge/Kaggle-55th%20of%203%2C524-20BEFF?logo=kaggle&logoColor=white)
![Private AUC](https://img.shields.io/badge/private%20ROC%20AUC-0.83903-2ea44f)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?labelColor=FFCC00)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-261230?logo=ruff&logoColor=white)

</div>

The task: given an employee's job, pay, workload and survey answers, predict the probability that they leave.
There are 699,689 training rows and 299,867 test rows, all synthetic, scored by ROC AUC. The competition ran through December 2026.

This repo holds the full pipeline, every recorded experiment (including the ones that failed), and the reasoning behind each decision.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/scores-dark.svg">
  <img alt="Line chart of cross-validation, public and private ROC AUC for 11 submissions. All three rise over the month, except at B0018, where cross-validation rises and both leaderboard scores fall." src="docs/assets/scores-light.svg">
</picture>

| Submission | What changed | CV | Public | Private |
|---|---|---|---|---|
| E0005 | LightGBM with per-value target encoding | 0.83622 | 0.83783 | 0.83758 |
| B0001 | Blend of my own models | 0.83680 | 0.83824 | 0.83794 |
| B0003 | 71-model stack with public predictions | 0.83770 | 0.83888 | 0.83875 |
| B0015 | 267-model stack, stronger regularization | 0.83790 | 0.83893 | 0.83886 |
| B0018 | Added a prediction set I later stopped trusting | 0.83802 | 0.83889 | 0.83883 |
| B0023 | Removed that set, added two new neural nets | 0.83793 | 0.83899 | 0.83892 |
| **B0025** | **Averaged with a set of fold-nested stacks** | **0.83802** | **0.83915** | **0.83903** |

First place scored 0.83952. All submissions are in [`experiments/final_scores.csv`](experiments/final_scores.csv).

## How it works

```mermaid
flowchart LR
    A[Competition data] --> B[Locked 5-fold split]
    O[Original dataset] --> C
    B --> C[Features<br/>target encoding, GLM scores]
    C --> D[Own models<br/>GBDTs, neural nets, GenTF]
    P[Public prediction sets] --> Q[Checks<br/>checksums, folds, leaks]
    D --> S[Regularized<br/>logistic stack]
    Q --> S
    S --> F[B0023]
    F --> G[50/50 average]
    N[Fold-nested stacks] --> G
    G --> H[B0025]
```

1. **One fixed validation split.** Every model is scored on the same stratified 5 folds. Anything that uses the target is fitted inside the training folds only.
2. **Own models.** LightGBM, XGBoost and CatBoost on per-value target encodings, plus a logistic model, a RealMLP net and small transformers. The best single models on the main split were XGBoost and CatBoost, tied at CV 0.83643.
3. **Public predictions.** Other competitors shared out-of-fold predictions under open licences. Each file is pinned by SHA-256, and its folds and reported score are checked before use.
4. **Stacking.** An L2-regularized logistic regression combines up to 270 sets of predictions on the logit scale.
5. **Final blend.** A plain 50/50 average with an independent set of stacks. It improved all 5 folds.

### Deciding what counts as an improvement

Score differences here are tiny, so a change was accepted only if it passed all three tests:

- CV AUC went up
- a paired DeLong test gave p < 0.05
- at least 4 of 5 folds improved

Of the 60 recorded runs, 25 were accepted. The rest are kept too, in [`experiments/results.csv`](experiments/results.csv).

## What I learned

- **A higher CV score can be a warning.** B0018 tied for my best CV but lost on both leaderboards. Removing one group of predictions at a time pointed to a single source whose out-of-fold values seemed to carry label information.
- **The public leaderboard was misleading.** 335 teams scored 0.84 or more in public, apparently by probing its labels in most cases. Only 33 of them reached the private top 100. I went from 454th in public to 55th in private.
- **Public predictions did most of the work.** My own models added very little on top of them. Closing the gap to first place would have needed an original idea.
- **Keep checking until the end.** The winning blend used data published on December 30.

More detail: [final results and lessons](docs/analysis/2027-01-01-final-results.md).

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and a Kaggle account that has accepted the competition rules. An NVIDIA GPU is optional.

```bash
git clone https://github.com/viditpawar/kaggle-attrition-lab.git
cd kaggle-attrition-lab
uv sync                                   # add --extra nn for the neural nets
uv run python scripts/install_git_hooks.py

# data (not included in this repo)
kaggle competitions download -c playground-series-s6e12 -p data/raw
unzip data/raw/playground-series-s6e12.zip -d data/raw
kaggle datasets download uditjain13/employee-attrition-and-hr-analytics-2026 -p data/external/original --unzip
uv run python -m attrition.manifest verify

# train one experiment, compare two, list the best runs
uv run python -m attrition.train --config configs/experiments/E0005.yaml
uv run python -m attrition.evaluate compare E0002 E0005
uv run python -m attrition.report

# tests
uv run pytest && uv run ruff check .
```

The single models run from the steps above. Rebuilding the large stacks also needs the public prediction sets credited below;
their sources, paths and checksums are in [`banks.py`](src/attrition/banks.py) and [`bank_pins.json`](configs/bank_pins.json).
B0025 itself was built by a one-off script, [`final361.py`](scripts/pilots/final361.py), which depends on local intermediate files.

## Project layout

| Path | Contents |
|---|---|
| [`src/attrition/`](src/attrition) | Data loading, folds, features, models, stacking, evaluation |
| [`configs/experiments/`](configs/experiments) | One YAML file per experiment |
| [`experiments/`](experiments) | Results of every run, with full metadata |
| [`docs/`](docs) | [Research log](docs/RESEARCH.md), [decisions](docs/DECISIONS.md), [analysis](docs/analysis), [reviews](docs/reviews) |
| [`scripts/pilots/`](scripts/pilots) | One-off studies, kept as a record |
| [`tests/`](tests) | Checks for leakage, folds, statistics, submissions and repo hygiene |

## How it was built

I directed the project and made the submission decisions. AI agents did most of the coding and analysis: Claude Code led, with Codex CLI
for isolated tasks and second opinions, and ChatGPT as an outside reviewer. Their shared rules are in [`AGENTS.md`](AGENTS.md).

## Credits

Thanks to the Kaggle community, and to everyone who published the data these results build on:

| Dataset | Licence |
|---|---|
| [uditjain13/employee-attrition-and-hr-analytics-2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) (original data) | CC0 |
| [dimitriostsiakoulias/s6e12-attrition-oof-test-predictions](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions) | CC0 |
| [qiuqiuh/s6e12-gentf-surprise-oof-audit-bank](https://www.kaggle.com/datasets/qiuqiuh/s6e12-gentf-surprise-oof-audit-bank) | CC0 |
| [superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof) | CC0 |
| [superduperspacezebra/s6e12-giraffe-pure-oof-bank](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) | CC0 |
| [dariushafshar/s6e12-oof-super-bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) | CC BY 4.0 |
| [vedant26s/s6e12-gpt2-fixed-order-oof](https://www.kaggle.com/datasets/vedant26s/s6e12-gpt2-fixed-order-oof) | CC BY 4.0 |
| [anshumansingh001/s6e12-endgame-r383-r385](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) | CC0 |
| anshumansingh001/s6e12-endgame-361v3 ([RankGauss](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rg-5f), [RankLogit](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-361v3-22u-rl-5f)) | CC0 |

No competition data or third-party predictions are redistributed here.

## Licence

The code is released under the [MIT Licence](LICENSE), © 2026 Vidit Pawar. The datasets above keep their own licences.
