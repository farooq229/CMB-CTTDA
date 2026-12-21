# CMB-CC · Continual fault diagnosis

Research materials for **Fault diagnosis under changing operating conditions with a frozen foundation model**.

Muhammad Farooq Siddique, Muhammad Umar, Bojian Chen, Xinmin Zhang and Emadeldeen Eldele

CMB-CC keeps the vibration encoder frozen. Each operating condition has its own class prototypes, while the bank shares a covariance estimate across conditions. A likelihood router combines module predictions. When a new module is needed, active querying requests up to **2C labels in total**, where C is the number of health classes. Several queries can return the same class.

## Code availability

The original CMB-CC source code is maintained privately. Researchers may request access by contacting [Muhammad Farooq Siddique](mailto:Muhammad.siddique@ku.ac.ae) with a brief description of the intended use. Access is subject to review and approval by the authors.

## What can be run

| Component | Coverage |
|---|---|
| Synthetic demo and tests | Run locally without datasets or checkpoints |
| Condition bank and median-based detector (MZ) | Python interface, feature-cache evaluation and SLURM example |
| Conformal CUSUM detector (CC) | Reported summaries and illustrations only. The final evaluation driver and per-run records are not included in this snapshot. |
| Figures | Ten plotting scripts, including a simplified comparison plot for Figure 7 |
| Real vibration data and frozen weights | Obtain separately under the providers’ terms |

## Quick start

Use a virtual environment. The following commands assume a POSIX shell and Python 3.11.

```bash
git clone https://github.com/farooq229/cmb-cttda.git
cd cmb-cttda
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/demo_synthetic.py
python -m pytest -q
```

The demo simulates expert answers using synthetic labels. Its printed accuracies illustrate the API only. For an example with a real feature cache, follow the [evaluation guide](docs/REPRODUCE.md).

## Results and resources

- [Method and code map](docs/METHOD.md) explains the operating modes and detector coverage.
- [Reported results](docs/RESULTS.md) distinguish the main bank comparison from the paired detector study.
- [Machine-readable accuracy table](docs/accuracy.csv) contains means and standard deviations for each representation and label budget.
- [Figure scripts](figures/README.md) render the diagrams and aggregate plots without training a model.
- [Contribution guidelines](CONTRIBUTING.md) describe testing and data handling.

## Citation and reuse

Use [CITATION.cff](CITATION.cff) for the manuscript title and author order. All rights reserved for the original code. Redistribution requires permission from the rights holders. External datasets, checkpoints and dependencies retain their own terms.
