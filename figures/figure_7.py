"""Plot the k=10 comparison using the manuscript MZ results and selected baselines."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / "docs" / "accuracy.csv").open() as stream:
    rows = [row for row in csv.DictReader(stream) if row["k"] == "10"]
methods = {
    "CMB-AL-Op-PC": [float(row["op_mz_mean"]) for row in rows],
    "CMB-AL-Drift-PC": [float(row["drift_mz_mean"]) for row in rows],
    "AL-FT": [90.53, 79.09, 74.92],
    "NOTE": [68.24, 42.29, 39.05],
    "SAR": [60.23, 29.62, 28.56],
    "TENT": [29.48, 12.18, 7.05],
}
fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True, layout="constrained")
for i, (ax, row, ref) in enumerate(zip(axes, rows, [99.54, 96.32, 97.15])):
    vals = [v[i] for v in methods.values()]
    bars = ax.barh(list(methods), vals, color=["#186499", "#218271", "#b06a19"] + ["#738191"] * 3)
    for bar, value in zip(bars, vals):
        inside = value >= 30
        ax.text(value - 2 if inside else value + 2, bar.get_y() + bar.get_height()/2,
                f"{value:.2f}", va="center", ha="right" if inside else "left",
                fontsize=8, color="white" if inside else "black")
    ax.axvline(ref, ls="--", color="#333333", lw=0.9)
    ax.set(xlim=(0, 117), title=row["dataset"], xticks=[0, 25, 50, 75, 100])
axes[0].invert_yaxis()
fig.supxlabel("Final balanced accuracy (%)    |    Dashed line: Ref-LDA", fontsize=10)
(root / "rendered").mkdir(exist_ok=True)
fig.savefig(root / "rendered" / "figure_7.pdf")
