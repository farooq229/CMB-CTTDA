# Experiment code used for the paper (unchanged)

These files are the code that produced the reported results. They are kept byte-identical
(`sha256sum -c SHA256SUMS`) and are therefore written in the compact style of the experiment rounds,
with each round building on the previous one:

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
| `cttda12.py` | Post-hoc refinement study (preregistered after the held-out results) and the RanPAC-style global-classifier baseline reported in the paper (`GlobalRidge`, arm `ranpac`) |
| `curve.py` | Label-efficiency curve |
| `tta_bench.py`, `tta_bench2.py` | Label-free CTTA baselines through FMCTTA, tuned learning rates, budget-matched active fine-tuning |
| `var_features.py` | Feature extraction for the encoder-size round |

The command-line entry points of these files refuse to run outside a SLURM job (a rule of the
cluster they were written for). Use the wrappers in `cmb/` and `scripts/`, which call the same
functions directly.
