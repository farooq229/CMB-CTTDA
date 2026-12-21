# CMB: Condition-Module Bank

Code for the paper **"CMB: A Condition-Module Bank for Label-Efficient Continual Test-Time Adaptation of
Frozen Fault-Diagnosis Foundation Models"** (manuscript in preparation for IEEE Transactions on
Instrumentation and Measurement).

A fault-diagnosis foundation model is trained once, but the machine it monitors keeps changing speed and
load. CMB keeps the foundation model **frozen** and adapts on top of its features:

1. **Condition module** – one mean per health class for each operating condition.
2. **Pooled covariance** – one shrunk covariance shared by all modules.
3. **Likelihood router** – weighs the modules for every window; a returning condition needs no labels.
4. **Drift detector** – a median statistic that notices an unknown condition.
5. **Active condition naming** – for each new condition, the model selects representative windows for expert labelling, with a total budget of up to 2C queries, where C is the number of health classes.
6. **Open-set path** – windows outside every module's radius are collected and an unseen fault is learned.

Three modes: `few-shot` (CMB-FS), `operator` (CMB-AL-Op) and `autonomous` (CMB-AL-Drift).

## Install

```bash
git clone <this repository> && cd <repository>
pip install -r requirements.txt        # numpy, scipy, h5py; the method itself runs on CPU
python scripts/demo_synthetic.py       # 10-second example on synthetic features
python -m pytest -q                    # 3 checks, about 30 s
```

## Use

```python
import numpy as np
from cmb import CMB

model = CMB(n_classes=14, shots=10, mode='operator')
x = CMB.normalise(features)                      # frozen-encoder features, one row per window
model.commission(x_support, y_support)           # k labelled windows per class under the first condition
rng = np.random.default_rng(0)
for xb, yb in stream:                            # unlabelled batches of 16 windows
    pred = model.step(xb, yb, rng)               # yb is read only for the windows the method queries
model.commission(x_support_2, y_support_2)       # operator signal: the condition has changed
proba = model.predict_proba(x_new)
```

Expert answers are simulated from ground-truth labels, as in the paper. For deployment, replace them with
an annotator's answers for the queried windows.

## Reproduce the paper

1. Obtain the datasets and the encoder checkpoint (`docs/REPRODUCE.md`).
2. Cache features: `python scripts/extract_features.py --mat ... --checkpoint ... --fmctta ... --out feats/pu.npz`
3. Run the held-out test: `python scripts/run_protocol.py --features feats/pu.npz --dataset pu --shots 10`
   (or `sbatch slurm/heldout_test.sbatch` for all 9 settings).

`--arms paper` reproduces the reported runs exactly; `--arms final` runs only the three CMB modes and the
reference methods and is about twice as fast.

## Results (held-out test, UniFreq-base, final accuracy in %, k = 5 / 10 / 20)

| Dataset | CMB-FS | CMB-AL-Op (up to 2C queries per new condition) | CMB-AL-Drift |
|---|---|---|---|
| PU (14 classes, 4 conditions) | 98.98 / 99.35 / 99.64 | 97.24 / 97.53 / 98.10 | 94.21 / 96.52 / 96.18 |
| MCC5 motor (23 classes, 22 conditions) | 95.66 / 96.12 / 96.26 | 93.29 / 93.70 / 94.04 | 93.12 / 93.76 / 93.28 |
| MCC5 motor, order domain | 96.81 / 97.13 / 97.58 | 94.67 / 94.57 / 95.03 | 94.15 / 94.80 / 94.78 |

A source-only model ends at 41–69%. Forgetting is below 0.6 percentage points in every setting. More tables,
including the encoder-size study and the limitations, are in `docs/RESULTS.md`.

## Repository layout

| Path | Content |
|---|---|
| `cmb/api.py` | Public interface: `CMB`, `run_protocol`, `summarise` |
| `cmb/paper/` | The experiment code that produced the results, unchanged (`SHA256SUMS`) |
| `scripts/` | Demo, feature extraction, protocol runner |
| `slurm/` | Example SLURM array for the held-out test |
| `docs/` | Method-to-code map, reproduction guide, result tables |
| `tests/` | Synthetic checks, including that the interface equals the paper driver |

## Status and limitations

- The interface is a thin wrapper: every call is forwarded to the unchanged experiment code.
- Expert answers are assumed correct; label noise has not been studied.
- All encoders tested belong to the UniFreq / FreqFault family.
- The label-free baselines (`cmb/paper/tta_bench*.py`) need the FMCTTA code base and a GPU.

## Citation and license

See `CITATION.cff`. No license has been chosen yet; until one is added, all rights are reserved by the authors.
