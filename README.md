# hiertrade-forecasting

Code and results of the article *Panel Fine-Tuning of a Time-Series Foundation Model for Coherent and Calibrated Hierarchical Forecasting of Iraqi Commodity Trade from Partner Mirror Data*.

The repository fine-tunes Chronos-2 on a hierarchical panel of Iraqi trade, reconciles the forecasts and calibrates their intervals with conformal prediction.

## Contents

| Path | Content |
|---|---|
| `src/hiertradenet/` | panel, reconciliation, conformal intervals, fine-tuning and the final tests |
| `src/trackf/` | data access, baselines and evaluation protocol of the companion study |
| `configs/` | pull, panel, protocol and model settings |
| `experiments/` | tables of the first (`final/`) and second (`final_r4/`) evaluation |
| `docs/` | data card and result trace |

## Installation

```
pip install -r requirements-gate2.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- UN Comtrade public preview API (https://comtradeapi.un.org), with FRED, EIA, World Bank, IMF and geopolitical-risk series as covariates; see `docs/DATA_CARD.md`

## Use

```
export PYTHONPATH=src WORK=work
python -m hiertradenet.data.f2_pull             # data pull (long: the public API is rate-limited)
python -m hiertradenet.base_job                 # panel and base forecasts
PHASES=val,test,test2 SEEDS=0,1,2,3,4 FT_VARIANTS=c2-ftxl-full python -m hiertradenet.ft_job
python -m hiertradenet.final_round4 --help
```

The test years 2024 and 2025 were evaluated twice, once with the first design and once with the fine-tuned model; both sets of tables are included.

## Archive

The panel, raw API responses, forecasts and fine-tuned weights will be placed on Zenodo under the reserved DOI 10.5281/zenodo.23942887. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
