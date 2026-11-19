# Results reported in the manuscript (held-out test)

Final balanced accuracy A_last in %, mean of 18 runs, k = 5 / 10 / 20.

## Main results (UniFreq-base)
| Dataset | CMB-FS-PC | CMB-AL-Op-PC | CMB-AL-Drift-PC |
|---|---|---|---|
| PU | 98.98 / 99.35 / 99.64 | 97.24 / 97.53 / 98.10 | 94.21 / 96.52 / 96.18 |
| MCC5 | 95.66 / 96.12 / 96.26 | 93.29 / 93.70 / 94.04 | 93.12 / 93.76 / 93.28 |
| MCC5-order | 96.81 / 97.13 / 97.58 | 94.67 / 94.57 / 95.03 | 94.15 / 94.80 / 94.78 |

- CMB-AL-Op-PC closes 94–96% of the gap between source-only and the fully labelled reference with 32–55% of its labels.
- Single global classifier (RanPAC-style ridge head on random ReLU features, no routing, same labels as Ref-LDA): PU 98.5 / 99.1 / 99.4, MCC5 95.0 / 95.8 / 96.1, MCC5-order 96.2 / 96.9 / 97.2; 0.3–0.7 pp below Ref-LDA. CMB-AL-Op-PC stays within 1.2–2.3 pp of it with 32–55% of its labels (PU, k = 5: 97.2% with 154 labels vs 98.5% with 280). Code: `cmb/paper/cttda12.py`, arm `ranpac`.
- Forgetting is below 0.6 pp in every dataset and mode.
- Nine label-free CTTA methods trail by 29–56 pp; active fine-tuning with the same labels trails by 6–26 pp.
- New fault (autonomous mode): 89.6–99.3% recall from about five expert queries.

## Encoder size (features re-extracted for all three encoders)
| Dataset | Encoder | CMB-FS-PC | CMB-AL-Op-PC | CMB-AL-Drift-PC | Ref-LDA |
|---|---|---|---|---|---|
| PU | base (256-D) | 98.99 / 99.35 / 99.64 | 97.24 / 97.48 / 98.12 | 94.08 / 96.52 / 96.18 | 98.83 / 99.54 / 99.76 |
| PU | small (192-D) | 98.43 / 98.89 / 98.93 | 94.55 / 95.01 / 94.15 | 93.14 / 92.38 / 92.66 | 98.36 / 99.27 / 99.40 |
| PU | tiny (128-D) | 97.64 / 98.26 / 98.57 | 91.96 / 92.49 / 92.74 | 89.38 / 90.83 / 90.77 | 97.74 / 98.74 / 99.40 |
| MCC5 | base | 95.66 / 96.12 / 96.25 | 93.29 / 93.70 / 93.90 | 93.11 / 93.76 / 93.29 | 95.76 / 96.32 / 96.49 |
| MCC5 | small | 95.40 / 95.79 / 96.31 | 93.14 / 93.21 / 93.43 | 92.46 / 92.51 / 93.14 | 95.32 / 96.05 / 96.53 |
| MCC5 | tiny | 95.02 / 95.65 / 95.99 | 92.50 / 93.22 / 93.02 | 91.58 / 92.40 / 92.58 | 95.13 / 95.87 / 96.24 |
| MCC5-order | base | 96.81 / 97.13 / 97.58 | 94.67 / 94.57 / 95.03 | 94.15 / 94.80 / 94.78 | 96.64 / 97.15 / 97.62 |
| MCC5-order | small | 96.70 / 97.12 / 97.45 | 94.51 / 94.36 / 94.92 | 94.16 / 94.03 / 94.05 | 96.63 / 97.07 / 97.39 |
| MCC5-order | tiny | 96.55 / 97.15 / 97.60 | 94.18 / 94.13 / 94.92 | 93.93 / 93.86 / 93.88 | 96.55 / 97.31 / 97.58 |

## Known limits
- On PU the autonomous mode loses 1–3 pp to false drift alarms, and the label-light modes lose 2.5–5.4 pp with the smaller encoders.
- Expert answers are assumed correct.
- MCC5 and CWRU provide one recording per class and condition.
- Published results of other methods on PU and MCC5 use different class sets and protocols; no ranking against them is claimed.
