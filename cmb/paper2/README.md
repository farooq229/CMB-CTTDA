# Paper 2: CFA-Bank (working name)

Condition-Fault disentangled Adapter Bank for continual test-time adaptation of frozen UniFreq encoders. It addresses
the three project objectives together, and the paper-1 CMB serves as a frozen statistical teacher.

| Objective | Component | Adopted from |
|---|---|---|
| O1 | One LoRA entry per condition inside the frozen encoder. Reuse, update or create by conformal fit. The source entry is the identity. | DPCore (ICML 2025), BECoTTA (ICML 2024) |
| O2 | Label-free training on in-distribution windows: statistics alignment, geometry preservation, distillation from the CMB teacher, and a class-balanced memory. | DOCO (CVPR 2026), test-time distillation (CVPR 2026 F), STAMP (ECCV 2024) |
| O3 | Fault candidate = novel for the teacher AND still novel after compensation, with conformal thresholds. | DOCO (CVPR 2026), subpopulation-shift conformal (2025) |

Files: `cfab.py` (method), `run_cfab.py` (protocol driver, summary, self-test). The SLURM jobs are
`slurm/cfab.sbatch` (81 GPU tasks: 3 variants x 3 datasets x 9), `slurm/cfab_summary.sbatch` and `slurm/cfab_selftest.sbatch`.
The protocol, seeds (40-42), query windows (85-99) and metrics are those of the paper-1 held-out test. Constants are fixed
in `cfab.py` before any real-data run.
