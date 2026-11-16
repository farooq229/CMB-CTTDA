"""Minimal end-to-end example of the public interface on synthetic features (about 10 s on a laptop CPU).

A machine is commissioned under condition 0, moves to two new conditions and then returns to condition 0.
The synthetic features only exercise the code path; they say nothing about accuracy on real machines.
"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from cmb import CMB, synthetic_features

C, K = 8, 5
path = synthetic_features(os.path.join(tempfile.gettempdir(), 'cmb_demo.npz'), n_classes=C, n_conditions=3, noise=1.5)
z = np.load(path); x = CMB.normalise(z['features']); y, d = z['labels'], z['domains']
idx = lambda cond, lo, hi: np.concatenate([np.flatnonzero((d == cond) & (y == c))[lo:hi] for c in range(C)])   # windows lo..hi of every class
acc = lambda m, cond: 100.0 * np.mean(m.predict(x[idx(cond, 85, 100)]) == y[idx(cond, 85, 100)])               # held-out windows 85-99

for mode in ('few-shot', 'operator', 'autonomous'):
    m = CMB(n_classes=C, shots=K, mode=mode); rng = np.random.default_rng(0); order = np.random.default_rng(1)
    for j, cond in enumerate((0, 1, 2)):
        stream = order.permutation(idx(cond, 0, 40)); sup = idx(cond, 45, 45 + K)
        if j > 0:                                    # the condition has changed; nobody has told the model yet
            for i in range(0, 160, 16): m.step(x[stream[i:i + 16]], y[stream[i:i + 16]], rng)
            stream = stream[160:]
        m.commission(x[sup], y[sup])                 # commissioning (j = 0) or the operator's signal (j > 0)
        for i in range(0, len(stream), 16): m.step(x[stream[i:i + 16]], y[stream[i:i + 16]], rng)
    before = m.expert_labels
    back = order.permutation(idx(0, 0, 40))          # condition 0 returns
    for i in range(0, len(back), 16): m.step(x[back[i:i + 16]], y[back[i:i + 16]], rng)
    print(f'{mode:10s} | modules {m.n_modules} | expert labels {m.expert_labels:3d} (+{m.expert_labels - before} at recurrence) | '
          f'accuracy per condition: ' + ' / '.join(f'{acc(m, c):5.1f}' for c in (0, 1, 2)))
