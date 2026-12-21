# Method and code map

The frozen encoder maps each vibration window to a feature vector. Condition-specific means capture shifts in class location. A pooled covariance estimate supplies the common distance metric. The router combines predictions from stored conditions.

| Component | Implementation |
|---|---|
| Feature extraction and normalization | `scripts/extract_features.py`, `cmb.CMB.normalise` |
| Class prototypes and router | `cmb/paper/cttda2.py` · LDAModule and Bank |
| Covariance update | `cmb/paper/cttda8.py` · FinalRunner8 |
| Representative queries and mean shift | `cmb/paper/cttda4.py` and `cttda8.py` · kmeans, typical and name_pool |
| Median detector (MZ) | `cmb/paper/cttda6.py` · ShiftDetector |
| Unseen-fault evaluation | `cmb/paper/cttda7.py` and `cttda8.py` · OpenRunner7 and OpenRunner8 |
| Evaluation and calibration metrics | `cmb/paper/cttda6.py` · cl_metrics and ece |
| Protocol interface | `cmb/api.py` · run_protocol and summarise |

## Choosing a mode

- **few-shot** receives k labelled windows per class at each new condition.
- **operator** receives an announcement of a change and queries representatives from the stream.
- **autonomous** uses the MZ detector in the included Python interface.

The two active modes have a total query budget of up to 2C per new condition. One representative is queried per selected cluster. A class may receive no direct label.

## Detector coverage

MZ compares a standardized median with a threshold. In the manuscript, CC instead accumulates evidence from the largest eligible module conformal p-value and restarts after a labelling episode. Its alarm threshold is nominal. The split-conformal radius experiment in `cttda12.py` is a separate ablation. Neither that radius nor the Figure 5 illustration implements the sequential CC evaluation.

The scripts under `cmb/paper/` retain historical experiment names. Their checksums are in `SHA256SUMS` in that directory. Use the [evaluation guide](REPRODUCE.md) for the supported entry points.
