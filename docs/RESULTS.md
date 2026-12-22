# Reported results

[Download the final balanced accuracy table](accuracy.csv). These are FreqFault-base aggregate values transcribed from the manuscript, in percent. The columns pair each mean with its sample standard deviation across three seed means. Each seed averages six orders. The CSV contains rounded values, so paired differences computed before rounding can differ by 0.01 percentage points.

## FreqFault-base at k = 10

| Representation | Few-shot | Operator MZ | Operator CC | Drift MZ | Drift CC |
|---|---:|---:|---:|---:|---:|
| PU | 99.35 | 97.48 | 98.16 | 97.13 | 97.67 |
| MCC5 | 96.12 | 93.70 | 94.38 | 93.28 | 93.89 |
| MCC5-order | 97.13 | 94.57 | 95.80 | 94.27 | 95.50 |

Here k denotes the number of labelled windows per class at commissioning. The main bank comparison uses MZ for active modes. The paired detector comparison evaluates both MZ and CC. At k = 10, switching from MZ to CC in drift mode increased mean final balanced accuracy by 0.54, 0.61 and 1.23 percentage points, respectively. MCC5 and MCC5-order use the same recordings.

## Unseen faults and condition changes

These FreqFault-base results use the paired open-set evaluation. Recall measures recognition of the withheld fault. WAR and FAR are reported separately from the condition-change alarms below.

| Detector | Recall (%) | WAR (%) | FAR (%) |
|---|---:|---:|---:|
| MZ | 87.5 | 10.8 | 4.5 |
| CC | 93.1 | 7.8 | 4.4 |

Across 27 dataset × k × seed clusters, paired CC minus MZ differences in percentage points were +5.6 [3.2, 8.2] for recall, −3.0 [−4.9, −1.1] for WAR and −0.1 [−0.3, 0.0] for FAR (95% bootstrap intervals). The FAR interval includes zero.

In the FreqFault-base detector study, CC detected 99% of the evaluated operating changes. The MZ arm did not log alarm times. Its detection rate and delay cannot be inferred from unseen-fault recall.

## Interpreting operational measurements

- Recovery uses the first three-batch rolling mean reaching 90% accuracy, counting from the change in batches of 16 windows. Pooled medians among qualifying runs were 496 windows for operator mode and 368 for drift mode. In each mode 99% qualified. Module timing includes the first served batch in operator mode and ends at creation in drift mode.
- The scaling comparison uses operator MZ and drift CC. Inference time is per query window on cached features.
- At A = 10,000, empirical windows per alarm were 750,000 for calibration draws, 45,918 for later draws and 13,747 for four-window blocks. Sampling ranges and dependence differ. These values do not guarantee a field alarm rate.

See [implementation coverage](METHOD.md) before comparing a local run with these summaries.
