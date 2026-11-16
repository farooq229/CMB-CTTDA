"""LABEL-EFFICIENCY CURVE: accuracy vs expert queries per class (q = 1..4) under the held-out test protocol
(seeds 40-42, 6 orders, query windows 85-99). Arms: CMB-AL-Op-PC with q queries per class (our naming, AC off, PC on) and
TypiClust with q*C clusters (same unexplained-memory pool, typical-window query, cluster-label propagation); bounds
Source-only LDA and Ref-LDA; the original typiclust2 arm is rerun as a check (must equal typi_q2). Same metric code (cttda8.run_order). No method change, reporting only."""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
import cttda4 as C4
import cttda8 as C8
from cttda2 import SHOTS, ORDERS, LENGTH
from mcc5_study import blocks

SEEDS_TEST, Q_TEST = (40, 41, 42), (85, 100)
ARMS = ['first_only', 'lda_bank', 'typiclust2'] + [f'cmb_q{q}' for q in (1, 2, 3, 4)] + [f'typi_q{q}' for q in (1, 2, 3, 4)]

class TypiQ(C4.Runner):
    """Original TypiClust-2q arm (cttda4, incl. its label-free radius calibration) with q*C clusters instead of 2C."""
    def __init__(self, n, shots, q):
        super().__init__('typiclust2', n, shots); self.q = q
    def commission(self, j, xs, ys, gs, xpool_true=None, rng=None):
        if j == 0: return C4.Runner.commission(self, j, xs, ys, gs, xpool_true=xpool_true, rng=rng)
        orig = C4.kmeans; q, n = self.q, self.n
        C4.kmeans = lambda X, c, r, **k: orig(X, min(q * n, len(X) // 2), r, **k)
        try: return C4.Runner.commission(self, j, xs, ys, gs, xpool_true=xpool_true, rng=rng)
        finally: C4.kmeans = orig

def make(a, n, shots):
    if a.startswith('cmb_q'): return C8.FinalRunner8('final', n, shots, cpc=int(a[-1]), AC=False)
    if a.startswith('typi_q'): return TypiQ(n, shots, int(a[-1]))
    return C4.Runner(a, n, shots)

def task(dataset, features, outdir, tid):
    C8.QUERY = Q_TEST; C8.ARMS, C8.make, C8.RNG_ARMS = ARMS, make, {a for a in ARMS if a.startswith('cmb_q')}
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    B = blocks(y, d, conds, n); shots, seed = SHOTS[tid // 3], SEEDS_TEST[tid % 3]; res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        r = C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items():
            v = dict(v); v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
            res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm=a, **v))
        print('curve done', dataset, shots, seed, order, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'curve-{dataset}-task-{tid}.json'), 'w'), indent=1)

if __name__ == '__main__':
    if sys.argv[1] != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
        task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        import curve as M; M.ORDERS = 1
        M.task('pu', '/tmp/c11.npz', '/tmp/curveout', 0)
        for r in json.load(open('/tmp/curveout/curve-pu-task-0.json')): print(r['arm'], r['labels'], round(r['A_last'], 2), round(r['FGT'], 2))
