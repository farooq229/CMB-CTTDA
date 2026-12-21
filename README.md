# CMB-CC · Continual fault diagnosis

Research materials for **Fault diagnosis under changing operating conditions with a frozen foundation model**.

Muhammad Farooq Siddique, Muhammad Umar, Bojian Chen, Xinmin Zhang and Emadeldeen Eldele

The Condition-Module Bank with Conformal Drift Control (CMB-CC) keeps the vibration encoder frozen. Each operating condition has its own class prototypes, while the bank shares a covariance estimate across conditions. A likelihood router combines module predictions. When a new module is needed, active querying requests up to **2C labels in total**, where C is the number of health classes. Several queries can return the same class.

## Public materials and code access

This repository includes the archived condition bank with the median-based detector (MZ), a synthetic example, tests and evaluation scripts. The [reported results](docs/RESULTS.md) cover both MZ and conformal CUSUM (CC). The included runner evaluates MZ only.

The final CC implementation and evaluation driver are private. To request access, contact [Muhammad Farooq Siddique](mailto:Muhammad.siddique@ku.ac.ae) with a brief description of the intended research use. Access is subject to author review and approval.

| Resource | Contents |
|---|---|
| [Method](docs/METHOD.md) | Operating modes and links to the archived implementation |
| [Evaluation guide](docs/REPRODUCE.md) | Dataset sources, feature extraction and MZ protocol |
| [Results](docs/RESULTS.md) · [CSV](docs/accuracy.csv) | Manuscript summaries and final balanced accuracy by label budget |
| [Figures](figures/README.md) | Ten plotting scripts, including a simplified Figure 7 |

Raw recordings, model weights and individual experimental runs are excluded. The plotting scripts use illustrations and aggregate values.

## Quick start

Use a virtual environment. The following commands assume a POSIX shell and Python 3.11.

```bash
git clone --single-branch --branch main https://github.com/farooq229/CMB-CTTDA.git cmb-cttda
cd cmb-cttda
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/demo_synthetic.py
python -m pytest -q
```

The demo simulates expert answers using synthetic labels. Its printed accuracies illustrate the API only. For an example with a real feature cache, follow the [evaluation guide](docs/REPRODUCE.md).

## Citation and reuse

Use [CITATION.cff](CITATION.cff) for the manuscript title and author order. No open-source license is provided for the archived code. Please contact the authors about reuse. External datasets, checkpoints and dependencies retain their own terms.

See [CONTRIBUTING.md](CONTRIBUTING.md) for testing and data handling guidelines.
