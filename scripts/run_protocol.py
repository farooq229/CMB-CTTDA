"""Run the evaluation protocol of the paper on a feature cache and print the mean metrics per method.

  python scripts/run_protocol.py --features feats/pu.npz --dataset pu --shots 10 --seeds 40 41 42 --out results/pu_k10.json

The held-out test of the paper is: --split test, --seeds 40 41 42, --shots 5 / 10 / 20, --arms paper, for the
datasets pu, mcc5 and mcc5order (3 x 3 x 3 = 27 runs of this script, 6 condition orders each).
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cmb

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--features', required=True, help='.npz with features, labels, domains')
p.add_argument('--dataset', required=True, choices=['pu', 'cwru', 'mcc5', 'mcc5order'])
p.add_argument('--shots', type=int, default=10, choices=[5, 10, 20])
p.add_argument('--seeds', type=int, nargs='+', default=[40, 41, 42])
p.add_argument('--split', default='test', choices=['test', 'dev'])
p.add_argument('--arms', default='paper', choices=['paper', 'final'])
p.add_argument('--orders', type=int, default=None, help='condition orders per seed (default 6)')
p.add_argument('--no-new-fault', action='store_true')
p.add_argument('--out', default=None, help='write all result rows to this JSON file')
a = p.parse_args()
rows = []
for seed in a.seeds:
    rows += cmb.run_protocol(a.features, a.dataset, a.shots, seed, a.split, a.orders, not a.no_new_fault, a.arms)
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(rows, open(a.out, 'w'), indent=1)
print(f'{a.dataset}  k={a.shots}  split={a.split}  seeds={a.seeds}  runs per method={len(a.seeds) * (a.orders or 6)}')
print(f'{"method":44s} A_last  A_avg    FGT    BWT    ECE  labels')
for name, m in cmb.summarise(rows).items():
    print(f'{name:44s} {m["A_last"]:6.2f} {m["A_avg"]:6.2f} {m["FGT"]:6.2f} {m["BWT"]:6.2f} {m["ECE"]:6.2f} {m["labels"]:7.1f}')
