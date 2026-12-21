# Figure scripts

Install requirements-dev.txt and run from the repository root.

```bash
for script in figures/figure_*.py; do python "$script" || exit 1; done
```

PDFs appear in the ignored rendered directory. The scripts use Matplotlib. Local fonts can change text spacing.

| Number | Content |
|---|---|
| 1–2 | Changing conditions and the architecture |
| 3–4 | Routing and prototype shifts |
| 5 | Illustrative conformal score with 200 calibration distances |
| 6 | Active query selection |
| 7 | Simplified comparison of selected methods at k = 10, using docs/accuracy.csv for the two bank rows |
| 8 | Label budget sweep |
| 9 | Component ablation |
| 10 | Detector comparison |

The first six diagrams illustrate the method. The remaining scripts plot summary values, including constants embedded in the scripts. Rendering a plot does not rerun the experiments or estimate new confidence intervals. Layouts may differ from the typeset paper.
