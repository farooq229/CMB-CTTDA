# Method-to-code map

Equation numbers refer to the manuscript. All files are in `cmb/paper/`.

| Paper | What | Where |
|---|---|---|
| Sec. V-A, Eq. (15) | Frozen encoder, L2-normalised feature | `scripts/extract_features.py`; `gcm_core.unit` |
| Sec. V-B, Eq. (16)–(18) | Condition module: class means, Mahalanobis score, class posterior | `cttda2.LDAModule` |
| Sec. V-C, Eq. (19)–(21) | Pooled covariance from confident residuals, Ledoit–Wolf shrinkage | `cttda8.FinalRunner8` (`_add_res`, `_refresh_cov`); shrinkage in `gcm_core` |
| Sec. V-D, Eq. (22)–(25) | Likelihood router (temperature 16) and posterior mixture | `cttda2.Bank` (`weights`, `predict`) |
| Eq. (26) | Router assignment accuracy | `cttda8.run_order` (`raa`) |
| Sec. V-E, Eq. (27)–(29) | Distance, robust novelty radius | `cttda6._robust`, `cttda6._radius` |
| Sec. V-E, Eq. (30)–(31) | Median-statistic drift detector | `cttda6.ShiftDetector` |
| Sec. V-F, Eq. (32)–(36) | Naming pool, k-means (2C), typical-window queries, label propagation, mean-shift transport | `cttda4.kmeans`, `cttda8.typical`, `cttda8.FinalRunner8.name_pool` |
| Sec. V-G | Modes: few-shot / operator / autonomous | runner names `final_full` / `final` / `final_auto` (`cmb.MODES`) |
| Sec. V-H, Eq. (38)–(40) | Fault-candidate pool, novelty score, back-off, new class in all modules | `cttda7.OpenRunner7`, `cttda8.OpenRunner8` |
| Sec. IV, Eq. (6)–(14) | A_last, A_avg, BWT, FGT, gap closed, ECE, recall, WAR, FAR | `cttda6.cl_metrics`, `cttda6.ece`, `cttda8.run_newfault` |
| Sec. VI-C | Protocol: windows 0–39 stream, 45–64 support, 70–84 dev, 85–99 test; seeds | `mcc5_study.py`, `cttda11.py` |
| Sec. VII-D | Label-refinement ablation (label spreading, STL, oracle) | `cttda11.py` |
| Sec. VII-B | Label-free CTTA baselines, tuned learning rates, active fine-tuning | `tta_bench.py`, `tta_bench2.py` |
| Sec. VII-C | Label-efficiency curve | `curve.py` |

Constants (frozen before the held-out test): router temperature 16; novelty radius median + 3 × 1.4826 MAD;
drift window W = max(64, 4C), threshold 5 at two consecutive checks; naming pool max(64, 16C); 2C clusters;
typicality with K = 20 neighbours; confident-window threshold 0.9; fault trigger 12 with back-off to 96.
