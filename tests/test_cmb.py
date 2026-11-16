"""Fast checks on synthetic features (run with:  python -m pytest -q)."""
import os, sys, json, hashlib, tempfile
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, ROOT)
import cmb


def test_paper_code_is_unchanged():
    d = os.path.join(ROOT, 'cmb', 'paper')
    for line in open(os.path.join(d, 'SHA256SUMS')):
        h, f = line.split(); assert hashlib.sha256(open(os.path.join(d, f), 'rb').read()).hexdigest() == h, f


def test_modes_learn_new_conditions_without_forgetting():
    C, K = 6, 5
    p = cmb.synthetic_features(os.path.join(tempfile.gettempdir(), 'cmb_t1.npz'), n_classes=C, n_conditions=3, noise=1.5)
    z = np.load(p); x = cmb.CMB.normalise(z['features']); y, d = z['labels'], z['domains']
    idx = lambda c, lo, hi: np.concatenate([np.flatnonzero((d == c) & (y == k))[lo:hi] for k in range(C)])
    for mode in cmb.MODES:
        m = cmb.CMB(C, K, mode); rng = np.random.default_rng(0); o = np.random.default_rng(1)
        for j, c in enumerate((0, 1, 2)):
            s = o.permutation(idx(c, 0, 40)); sup = idx(c, 45, 45 + K)
            if j:
                for i in range(0, 120, 16): m.step(x[s[i:i + 16]], y[s[i:i + 16]], rng)
                s = s[120:]
            m.commission(x[sup], y[sup])
            for i in range(0, len(s), 16): m.step(x[s[i:i + 16]], y[s[i:i + 16]], rng)
        assert m.n_modules == 3, mode
        for c in (0, 1, 2):
            q = idx(c, 85, 100); assert np.mean(m.predict(x[q]) == y[q]) > 0.9, (mode, c)
    assert cmb.CMB(C, K, 'operator').expert_labels == 0


def test_wrapper_equals_paper_driver():
    """cmb.run_protocol(arms='paper') must return exactly what the held-out test driver of the paper writes."""
    t = tempfile.mkdtemp(); p = cmb.synthetic_features(os.path.join(t, 'f.npz'), n_classes=6, n_conditions=5)
    S = cmb.paper.heldout; old = S.ORDERS; S.ORDERS = 1
    try:
        rows = cmb.run_protocol(p, 'pu', shots=5, seed=40, arms='paper')
        json.dump({'selected': 'stl_l0'}, open(os.path.join(t, 'sel.json'), 'w'))
        S.test_task('pu', p, os.path.join(t, 'out'), 0, os.path.join(t, 'sel.json'))
    finally: S.ORDERS = old
    assert json.loads(json.dumps(rows)) == json.load(open(os.path.join(t, 'out', 'test-pu-task-0.json')))
