# Evaluation guide for the MZ bank

## Data
| Name | Source | Preparation used in the paper |
|---|---|---|
| PU | [Paderborn University](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) | 64 kHz housing vibration, windows of 6400 samples (0.1 s), 14 bearings (K001, KA04, KA15, KA16, KA22, KA30, KB23, KB24, KB27, KI14, KI16, KI17, KI18, KI21), 4 operating points |
| MCC5 | [MCC5-THU v2](https://doi.org/10.17632/6s3dggj9mw.2) | 12.8 kHz tri-axial motor vibration, windows of 1024 samples, 23 health states, 22 steady conditions (two plateaus of 11 programmes) |
| MCC5-order | same recordings | angle resampling from the key-phase channel, 256 samples per revolution, windows of 1024 samples |

Keep rows in time order within each class and condition, with 100 windows per pair. Use zero-based class IDs. For MCC5 retain the original domain scheme: 3p and 3p+1 are the two steady plateaus and 3p+2 is excluded. Do not renumber the 22 steady domains consecutively.

## Feature cache

Use a MAT file with data shaped (windows, samples) or (windows, channels, samples) and matching label and domain vectors. The extractor expects keys `data`, `label`, `domain`. For HDF5 MAT files check axis order before extraction. The script consumes already windowed signals. Raw signal segmentation and shaft-angle resampling must be performed separately.

Install the external [FMCTTA](https://github.com/Bojian-Chen/FMCTTA) environment with PyTorch and safetensors. Supply a compatible FreqFault checkpoint directory containing config.json and model.safetensors. Replace the example paths below with local paths. Record the checkpoint digest from the generated sidecar for each cache.

```bash
python scripts/extract_features.py --mat data/PU_windows.mat --checkpoint ckpt/FreqFault-base --fmctta /path/to/FMCTTA --out feats/pu.npz
```

The NPZ fields are features, labels and domains. FreqFault-base produces 256-dimensional fused features. The small and tiny variants produce 192 and 128 dimensions respectively.

## Held-out protocol

Each run visits four conditions in random order before the first two recur. Within each class and condition, zero-based indices 0–39 form the stream, 45–64 the support pool, 70–84 the development queries and 85–99 the held-out queries. The manuscript uses development seed groups 0–2, 10–12, 20–22 and 30–32. For the held-out comparison, average six orders within each of seeds 40–42, then report the mean and sample SD across the three seed means. The CLI prints pooled means. Keep the JSON rows for seed-level analysis.

## Running the included protocol

Run from the repository root after installing the dependencies in the [quick start](../README.md). Each example needs the corresponding cache.

```bash
python scripts/run_protocol.py --features feats/pu.npz        --dataset pu        --shots 5  --out results/heldout-pu-k5.json
python scripts/run_protocol.py --features feats/mcc5.npz      --dataset mcc5      --shots 10 --out results/heldout-mcc5-k10.json
python scripts/run_protocol.py --features feats/mcc5order.npz --dataset mcc5order --shots 20 --out results/heldout-mcc5order-k20.json
```

Use k = 5, 10 and 20 for each cache. For a cluster run, create logs and results directories first, then adapt the resource directives and run `sbatch slurm/heldout_test.sbatch`. The nine tasks each evaluate three seeds. The legacy arm names `paper` and `final` select different sets of MZ experiments and can consume random numbers differently. Neither runs the final CC study. The aggregate tables document the values reported in the manuscript. The public runner alone cannot verify the CC results.

## External baselines

The scripts `cmb/paper/tta_bench.py` and `tta_bench2.py` depend on external FMCTTA implementations, raw windows and GPU resources. Their cluster entry points are separate from the CPU demo. The global ridge baseline is in `cmb/paper/cttda12.py`.
