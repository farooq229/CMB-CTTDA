# Reproducing the paper

## Data
| Name | Source | Preparation used in the paper |
|---|---|---|
| PU | Paderborn University bearing data set | 64 kHz housing vibration, windows of 6400 samples (0.1 s), 14 bearings (K001, KA04, KA15, KA16, KA22, KA30, KB23, KB24, KB27, KI14, KI16, KI17, KI18, KI21), 4 operating points |
| MCC5 | MCC5-THU motor data set | 12.8 kHz tri-axial motor vibration, windows of 1024 samples, 23 health states, 22 steady conditions (two plateaus of 11 programmes) |
| MCC5-order | same recordings | angle resampling from the key-phase channel, 256 samples per revolution, windows of 1024 samples |
| CWRU | Case Western Reserve University | 12 kHz drive end, 4 classes at 0.007 in, loads 0–3 hp, windows of 1024 samples (saturated: 100% for all methods) |

Every (class, condition) pair contributes 100 non-overlapping windows in time order. Store them in a MAT file
with `data`, `label`, `domain` and run `scripts/extract_features.py`.

## Encoder
UniFreq-base (now distributed as FreqFault-base): 128-dimensional time and frequency branches, 4 heads,
4 layers per branch, 256-dimensional fused feature, 1.67 M parameters. SHA-256 of the checkpoint used:
`cbfbf565b98aa4fdff1c5c69f2fc46492d3ce77c9ae499f83471d5065e941624`. The smaller checkpoints (small: 192-D,
tiny: 128-D) were used for the encoder-size study. The model is loaded through the FMCTTA code base.

## Protocol
- Each run visits 4 conditions in random order, then the first 2 recur.
- k = 5, 10 or 20 labelled windows per class at commissioning.
- 3 seeds × 6 condition orders = 18 runs per setting.
- Development: seeds 30–32, query windows 70–84. Held-out test: seeds 40–42, query windows 85–99.
- All constants were fixed before the held-out test was run.

## Commands
```bash
python scripts/run_protocol.py --features feats/pu.npz        --dataset pu        --shots 5  --out results/heldout-pu-k5.json
python scripts/run_protocol.py --features feats/mcc5.npz      --dataset mcc5      --shots 10 --out results/heldout-mcc5-k10.json
python scripts/run_protocol.py --features feats/mcc5order.npz --dataset mcc5order --shots 20 --out results/heldout-mcc5order-k20.json
```
Re-extracting features on different hardware changes them at floating-point level; in our own re-extraction
the results moved by at most 0.2 percentage points.

## Baselines
`cmb/paper/tta_bench.py` and `tta_bench2.py` wrap the FMCTTA implementations of TENT, EATA, SAR, NOTE, RoTTA,
CoTTA, ViDA and GOLD (commit `dd476d1`) and the budget-matched active fine-tuning baseline. They expect raw
windows, the FMCTTA repository and a GPU, and their command-line entry points require a SLURM job.

`cmb/paper/cttda12.py` holds the RanPAC-style global-classifier baseline (`GlobalRidge`, arm `ranpac`) that is run on the same held-out protocol with the Ref-LDA labels; its stage-B run on seeds 40-42 produced the baseline numbers in `docs/RESULTS.md`. Its command-line entry point requires a SLURM job, like the other experiment files.
