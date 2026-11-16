"""MCC5-Motor transfer of the Gaussian condition-module (GCM) CTTDA study.

PREREGISTERED (written 2026-11-12 before any MCC5 run; constants in gcm_core.CONFIG unchanged from PU):
  Data: frozen UniFreq fused features, 23 classes (voltage_unbalance_L absent from the public archive),
        22 steady operating conditions (11 profiles x steady_1/steady_2), 100 windows per class/condition.
  Per class/condition (index order = time order): stream windows 0-39, support pool 45-64, queries 70-99.
        Gaps limit adjacent-window leakage; support, stream and queries still share one recording.
  Run: 4 conditions in a random order. For each condition: uncommissioned stream (windows 0-19, unlabeled,
        predict then update), commission with k labels/class, commissioned stream (windows 20-39), then score
        queries of every visited condition (queries scored without router state, never used for updates). Cases: k in {5,10,20} x seeds {0,1,2}; 6 orders each (18 runs/k).
  H1 (Objective 1): gauss_sticky final seen BA >= gauss_bank, and its mean forgetting <= 2 pp.
  H2 (Objective 2): gcm_full - gauss_sticky prequential BA on uncommissioned windows > 0 in >= 12 of 18 runs.
  Diagnostic arm oracle_route uses the TRUE condition and is NOT deployable. No post-hoc arm promotion.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G

SHOTS, SEEDS, ORDERS, LENGTH = (5, 10, 20), (0, 1, 2), 6, 4
STREAM, SUPPORT, QUERY = (0, 40), (45, 65), (70, 100)
ARMS = ['static_first', 'ncm_bank', 'pooled_gaussian', 'gauss_bank', 'gauss_sticky', 'gauss_sticky_drift', 'gcm_full', 'oracle_route']

def ba(y, p, n):
    rec = [np.mean(p[y == c] == c) for c in range(n) if np.any(y == c)]
    return 100.0 * float(np.mean(rec))

def load(path):
    z = np.load(path)
    x, y, d = G.unit(z['features'].astype(np.float64)), z['labels'].astype(int), z['domains'].astype(int)
    meta = json.load(open(path + '.json')) if os.path.exists(path + '.json') else {}
    return x, y, d, meta

def blocks(y, d, conditions, n):
    """Index blocks per (condition, class) in time order."""
    out = {}
    for c in conditions:
        for k in range(n):
            ids = np.flatnonzero((d == c) & (y == k))
            if len(ids) < QUERY[1]: raise RuntimeError(f'condition {c} class {k}: {len(ids)} windows < {QUERY[1]}')
            out[c, k] = ids
    return out

class Arm:
    """Uniform interface: commission(cond, xs, ys, gs); predict(x, cond) -> labels; observe(...)."""
    def __init__(self, name, n):
        self.name, self.n = name, n
        flags = dict(gauss_bank=(0, 0, 0, 0), gauss_sticky=(1, 0, 0, 0), gauss_sticky_drift=(1, 1, 0, 0), gcm_full=(1, 1, 1, 1))
        self.sys = G.GCMSystem(n, *map(bool, flags[name])) if name in flags else None
        self.bank = G.NCMBank(n) if name == 'ncm_bank' else G.GaussianBank(n) if name in ('static_first', 'oracle_route') else None
        self.conds, self.pool = [], ([], [], [])
        self.pooled = None
    def commission(self, cond, xs, ys, gs):
        if self.sys is not None: self.sys.commission(cond, xs, ys, gs)
        elif self.name == 'ncm_bank': self.bank.commission(cond, xs, ys)
        elif self.name == 'static_first':
            if not self.conds: self.bank.commission(cond, xs, ys, gs)
        elif self.name == 'oracle_route': self.bank.commission(cond, xs, ys, gs)
        elif self.name == 'pooled_gaussian':
            for a, b in zip(self.pool, (xs, ys, gs)): a.append(b)
            X, Y, Gr = (np.concatenate(a) for a in self.pool)
            c = X.mean(0)
            self.pooled = G.build_module('pooled', c, G.unit(X - c), X, G.onehot(Y, self.n), Gr, Y, self.n, True)
        self.conds.append(cond)
    def predict(self, x, cond, stateful=True):
        if self.sys is not None:
            p, w, probs = self.sys.predict(x, use_state=stateful); return p.argmax(1), (w, probs)
        if self.name == 'static_first': return self.bank.module_probability(x, self.conds[0]).argmax(1), None
        if self.name == 'pooled_gaussian': return self.pooled.class_probability(x).argmax(1), None
        if self.name == 'oracle_route':
            e = cond if cond in self.conds else None
            if e is None:   # uncommissioned: oracle knows the condition but has no module; uses nearest by centre
                cs = np.array([self.bank.modules[c].center for c in self.conds]); e = self.conds[int(np.argmin(np.linalg.norm(cs - x.mean(0), axis=1)))]
            return self.bank.module_probability(x, e).argmax(1), None
        # ncm_bank: hard route each window to the nearest commissioned centre
        cs = np.array([self.bank.centers[c] for c in self.conds])
        r = np.argmin(((x[:, None, :] - cs[None]) ** 2).sum(-1), 1)
        out = np.empty(len(x), int)
        for j, c in enumerate(self.conds):
            m = r == j
            if m.any(): out[m] = self.bank.module_probability(x[m], c).argmax(1)
        return out, None
    def observe(self, x, extra):
        if self.sys is not None and extra is not None: self.sys.observe(x, *extra)

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: Arm(a, n) for a in ARMS}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned')}
    best, rows = {a: {} for a in ARMS}, []
    def run_stream(cond, lo, hi, phase):
        ids = np.concatenate([B[cond, k][lo:hi] for k in range(n)]); ids = rng.permutation(ids)
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p, extra = arm.predict(x[b], cond)
                stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
                arm.observe(x[b], extra)
    for j, cond in enumerate(order):
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
        sup = np.concatenate([rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False) for k in range(n)])
        sup = np.sort(sup); gs = np.concatenate([np.arange(shots) % 2 for _ in range(n)])
        ys = np.repeat(np.arange(n), shots)
        sup = np.concatenate([np.sort(sup[ys == k]) for k in range(n)])
        for arm in arms.values(): arm.commission(cond, x[sup], ys, gs)
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a, arm in arms.items():
            for e in order[:j + 1]:
                q = np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)])
                s = ba(y[q], arm.predict(x[q], e, stateful=False)[0], n)
                best[a][e] = max(best[a].get(e, -1), s)
                if j == len(order) - 1: rows.append(dict(arm=a, cond=int(e), final=s, best=best[a][e]))
    out = {}
    for a in ARMS:
        fin = [r for r in rows if r['arm'] == a]
        res = dict(final_seen_ba=float(np.mean([r['final'] for r in fin])),
                   mean_forget=float(np.mean([r['best'] - r['final'] for r in fin])),
                   worst_forget=float(np.max([r['best'] - r['final'] for r in fin])))
        for ph in ('uncommissioned', 'commissioned'):
            yy, pp = stream[a, ph]
            res[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n) if yy else float('nan')
        yy = sum((stream[a, ph][0] for ph in ('uncommissioned', 'commissioned')), []); pp = sum((stream[a, ph][1] for ph in ('uncommissioned', 'commissioned')), [])
        res['stream_all'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if arms[a].sys is not None: res['provisional_created'] = arms[a].sys.log['provisional_created']; res['novel'] = arms[a].sys.log['novel']
        out[a] = res
    return out

def task(features, outdir, tid):
    x, y, d, meta = load(features)
    n = int(y.max()) + 1
    steady = sorted(c for c in np.unique(d) if c % 3 != 2)       # domain labels: 3p steady_1, 3p+1 steady_2, 3p+2 stream
    B = blocks(y, d, steady, n)
    shots, seed = SHOTS[tid // len(SEEDS)], SEEDS[tid % len(SEEDS)]
    results = []
    for o in range(ORDERS):
        rng = np.random.default_rng([seed, o, 7701])
        order = [int(c) for c in rng.choice(steady, LENGTH, replace=False)]
        r = run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items(): results.append(dict(shots=shots, seed=seed, order='-'.join(map(str, order)), arm=a, **v))
        print('done', shots, seed, order, flush=True)
    os.makedirs(outdir, exist_ok=True)
    json.dump(results, open(os.path.join(outdir, f'task-{tid}.json'), 'w'), indent=1)

def summary(outdir):
    rows = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith('task-') and f.endswith('.json'): rows += json.load(open(os.path.join(outdir, f)))
    tasks = len({(r['shots'], r['seed']) for r in rows})
    L = [f'MCC5-MOTOR GCM CTTDA (frozen UniFreq fused, 23 classes, 22 steady conditions, {LENGTH} per run). Tasks complete: {tasks}/9.',
         'oracle_route uses the TRUE condition and is NOT deployable.', '',
         'shots | arm | final seen BA | mean forget | worst forget | stream uncommissioned | stream commissioned | stream all']
    get = lambda s, a, k: np.array([r[k] for r in rows if r['shots'] == s and r['arm'] == a])
    for s in SHOTS:
        for a in ARMS:
            if not len(get(s, a, 'final_seen_ba')): continue
            L.append(f'{s:2d} | {a:18s} | ' + ' | '.join(f'{np.nanmean(get(s, a, k)):6.2f}' for k in ('final_seen_ba', 'mean_forget', 'worst_forget', 'stream_uncommissioned', 'stream_commissioned', 'stream_all')))
    L += ['', 'PAIRED (per run, 18 runs per shot budget): shots | comparison | metric | mean diff pp | 95% t-interval | runs > 0']
    pairs = [('gcm_full', 'gauss_sticky', 'stream_uncommissioned'), ('gcm_full', 'gauss_sticky', 'stream_all'), ('gauss_sticky', 'gauss_bank', 'final_seen_ba'),
             ('gauss_sticky', 'gauss_bank', 'stream_all'), ('gcm_full', 'pooled_gaussian', 'final_seen_ba'), ('gauss_bank', 'ncm_bank', 'final_seen_ba'), ('gauss_bank', 'static_first', 'final_seen_ba')]
    key = lambda r: (r['seed'], r['order'])
    verdict = {}
    for s in SHOTS:
        for a, b, m in pairs:
            A = {key(r): r[m] for r in rows if r['shots'] == s and r['arm'] == a}; Bb = {key(r): r[m] for r in rows if r['shots'] == s and r['arm'] == b}
            dd = np.array([A[k] - Bb[k] for k in A if k in Bb]); dd = dd[np.isfinite(dd)]
            if len(dd) < 2: continue
            h = 2.11 * dd.std(ddof=1) / np.sqrt(len(dd))
            L.append(f'{s:2d} | {a} - {b} | {m} | {dd.mean():+6.2f} | [{dd.mean()-h:+.2f}, {dd.mean()+h:+.2f}] | {int((dd > 0).sum())}/{len(dd)}')
            if (a, b, m) == ('gcm_full', 'gauss_sticky', 'stream_uncommissioned'): verdict[s, 'H2'] = int((dd > 0).sum()) >= 12
            if (a, b, m) == ('gauss_sticky', 'gauss_bank', 'final_seen_ba'): verdict[s, 'H1a'] = dd.mean() >= 0
        verdict[s, 'H1b'] = bool(np.nanmean(get(s, 'gauss_sticky', 'mean_forget')) <= 2.0) if len(get(s, 'gauss_sticky', 'mean_forget')) else None
    L += ['', 'PREREGISTERED CHECKS (mechanical):']
    for s in SHOTS:
        L.append(f'{s:2d}-shot | H1 sticky >= bank on final BA: {verdict.get((s,"H1a"))} ; sticky mean forgetting <= 2pp: {verdict.get((s,"H1b"))} | H2 gcm_full > sticky on uncommissioned in >=12/18 runs: {verdict.get((s,"H2"))}')
    L += ['', 'Limits: one recording per class and condition, so support, stream and queries share recordings (separated by window gaps);',
          'one physical setup per class; results are conditional on these recordings. Report absent gains as absent.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        r = np.random.default_rng(0); n, D = 23, 256
        means = {(c, k): r.normal(size=D) * 0.6 + r.normal(size=D) * 0.3 for c in range(33) for k in range(n)}
        cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(33):
            shift = r.normal(size=D) * 0.8
            for k in range(n):
                X.append(cls[k] + shift + 1.2 * r.normal(size=D) + 3.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        p = '/tmp/mcc5_selftest.npz'; np.savez(p, features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        ORDERS = 2
        task(p, '/tmp/mcc5_selftest_out', 0); summary('/tmp/mcc5_selftest_out')
