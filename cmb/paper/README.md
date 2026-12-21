# Archived condition-bank experiments

This directory contains the MZ bank, baselines and supporting experiments. The final conformal CUSUM driver is separate and is not included here. See the [method map](../../docs/METHOD.md) and [reported results](../../docs/RESULTS.md) for scope.

Run `sha256sum -c SHA256SUMS` in this directory to verify the archived Python files.

| File | Content |
|---|---|
| `gcm_core.py` | Gaussian utilities: unit-normalisation, Ledoit-Wolf shrinkage, Mahalanobis scores |
| `mcc5_study.py` | Window blocks (stream / support / query), balanced accuracy |
| `cttda2.py` | `LDAModule`, `Bank` (modules + likelihood router), protocol constants |
| `cttda4.py` | Runner base class, k-means, typical-window naming baseline (TypiClust) |
| `cttda5.py` | Operator / autonomous runners, open-set runner |
| `cttda6.py` | Median-statistic `ShiftDetector`, robust novelty radius, ECE, continual metrics |
| `cttda7.py` | Fault-candidate pool, back-off rule |
| `cttda8.py` | Pooled covariance (PC) and the component switches (AC, BR, SSEM); protocol loop |
| `cttda11.py` | Held-out test driver (seeds 40-42, query windows 85-99) and the label-refinement ablation |
| `cttda12.py` | Exploratory refinement study and RanPAC-style global-classifier baseline reported in the paper (`GlobalRidge`, arm `ranpac`) |
| `curve.py` | Label-efficiency curve |
| `tta_bench.py`, `tta_bench2.py` | Label-free CTTA baselines through FMCTTA, tuned learning rates, budget-matched active fine-tuning |
| `var_features.py` | Feature extraction for the encoder-size round |

Some cluster entry points require SLURM. For local use, follow the [evaluation guide](../../docs/REPRODUCE.md).
