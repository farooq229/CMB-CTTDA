"""CTTDA study 2: label-free and health-only adaptation of Gaussian condition modules (MCC5 and PU).

PREREGISTERED (written 2026-11-12, before any run of this file). gcm_core.CONFIG constants unchanged.
Protocol identical to mcc5_study (4 conditions per run, uncommissioned stream -> commissioning -> commissioned
stream -> queries without router state; k in {5,10,20} x seeds {0,1,2} x 6 orders = 18 runs per k).
Datasets: MCC5 (23 classes, 22 steady conditions) and PU (14 bearing classes, 4 conditions); health class = label 0.
New arms (shared-covariance Gaussian (LDA) modules in the common feature space):
  lda_bank    : every condition commissioned with k labels per class; likelihood routing. Reference.
  em_new      : lda_bank + label-free new modules. Novel windows (outside every module's 99% radius, set label-free from the
                first 200 stream windows it confidently owns after commissioning; leave-group-out radius until then) are buffered; at 64 within 256 windows a module is opened from the nearest one, shifted to the
                buffer mean, then refined by EM with free per-class means (MAP pull kappa=k toward the shifted means,
                no confidence gates) and kept updating online from windows it owns. Labelled commissioning
                later replaces provisional modules.
  health_only : conditions 2..4 commissioned with k HEALTHY windows only: all class means transported by the
                healthy-mean shift of the nearest module; covariance and radius inherited. Labels used are reported.
  health_em   : health_only, then EM refinement on the unlabeled windows seen in that condition (healthy mean fixed).
Hypotheses (checked mechanically per dataset and k):
  H3 health_only final seen BA >= lda_bank - 3 pp (mean), using 1/C of the labels on conditions 2..4.
  H4 em_new - lda_bank on uncommissioned stream BA: mean >= +5 pp and > 0 in >= 12/18 runs.
  H5 health_em - health_only final seen BA > 0 in >= 12/18 runs.
  D1 (diagnostic) fraction of uncommissioned windows that pass gcm_full's update gates.
Reported as measured; no arm is promoted post hoc.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, Arm, STREAM, SUPPORT, QUERY

SHOTS, SEEDS, ORDERS, LENGTH, HEALTH = (5, 10, 20), (0, 1, 2), 6, 4, 0
OLD = ['pooled_gaussian', 'gauss_bank', 'gcm_full', 'oracle_route']
NEW = ['lda_bank', 'em_new', 'health_only', 'health_em']
ARMS = OLD + NEW
T, Q = G.CONFIG['router_temperature'], G.CONFIG['novelty_quantile']

class LDAModule:
    def __init__(self, means, gauss_ref=None, x=None, y=None, groups=None, n=None, q=None):
        if gauss_ref is None:                       # fitted from labels
            self.g, _ = G.fit_gaussian(x, G.onehot(y, n))
            d = G.logo_distances(x, y, groups, n); self.q = float(np.quantile(d, Q))
        else:                                       # transported: inherit covariance and radius
            self.g = G.Gaussian(means, gauss_ref.cov); self.q = q
        self.anchored = gauss_ref is None
        self.mu0 = self.g.means.copy(); self.S = np.zeros_like(self.mu0); self.N = np.zeros(len(self.mu0)); self.kappa = 0.0
        self.own_d = []
    def radius(self):
        return float(np.quantile(self.own_d, Q)) if len(self.own_d) >= 50 else self.q
    def scores(self, x): return self.g.class_scores(x)
    def loglik(self, x): return self.g.log_likelihood(x)
    def dmin(self, x): return self.g.mahalanobis(x).min(1)
    def set_means(self, m): self.g.means = m
    def online(self, x, r):                        # MAP online EM on class means (no confidence gate)
        self.S += r.T @ x; self.N += r.sum(0)
        self.set_means((self.S + self.kappa * self.mu0) / (self.N + self.kappa)[:, None])

def em_refine(mod, X, kappa, iters=10, fix=None):
    mu0 = mod.g.means.copy()
    for _ in range(iters):
        r = G.softmax(mod.scores(X))
        m = (r.T @ X + kappa * mu0) / (r.sum(0) + kappa)[:, None]
        if fix is not None: m[fix] = mu0[fix]
        mod.set_means(m)
    mod.mu0, mod.kappa = mod.g.means.copy(), kappa
    mod.S[:] = 0; mod.N[:] = 0
    return mod

class Bank:
    def __init__(self, name, n, shots):
        self.name, self.n, self.k = name, n, shots
        self.mods, self.labels, self.buffer, self.t, self.memory, self.opened = [], 0, [], 0, [], 0
    def weights(self, x):
        ll = np.column_stack([m.loglik(x) for m in self.mods]) / T
        return G.softmax(ll)
    def predict(self, x):
        w = self.weights(x); p = sum(w[:, [j]] * G.softmax(m.scores(x)) for j, m in enumerate(self.mods))
        return p.argmax(1), w
    def nearest(self, x):
        return int(np.argmax([m.loglik(x).mean() for m in self.mods]))
    def commission(self, j, xs, ys, gs):
        health = self.name.startswith('health') and j > 0
        if not health:
            self.mods = [m for m in self.mods if m.anchored] + [LDAModule(None, x=xs, y=ys, groups=gs, n=self.n)]
            self.labels += len(ys); self.memory = []; return
        h = xs[ys == HEALTH]; self.labels += len(h)
        ref = self.mods[int(np.argmin([m.g.mahalanobis(h)[:, HEALTH].mean() for m in self.mods if m.anchored]))]
        new = LDAModule(ref.g.means + (h.mean(0) - ref.g.means[HEALTH]), gauss_ref=ref.g, q=ref.q)
        new.anchored = True
        if self.name == 'health_em' and self.memory:
            M = np.array(self.memory); own = new.loglik(M) >= np.max([m.loglik(M) for m in self.mods], 0)
            if own.sum() >= 2 * self.n: em_refine(new, M[own], kappa=float(self.k), fix=HEALTH)
        self.mods.append(new); self.memory = []
    def observe(self, x, w):
        self.memory.extend(list(x)); self.memory = self.memory[-G.CONFIG['memory_cap']:]
        if self.name != 'em_new': return
        self.t += len(x)
        owner = w.argmax(1)
        for j, m in enumerate(self.mods):          # label-free radius: first 200 confidently owned windows after commissioning
            if m.anchored and len(m.own_d) < 200:
                t = (owner == j) & (w[:, j] >= 0.9)
                if t.any(): m.own_d += list(m.dmin(x[t]))[:200 - len(m.own_d)]
        novel = np.min(np.column_stack([m.dmin(x) / m.radius() for m in self.mods]), 1) > 1.0
        self.buffer += [(self.t, v) for v in x[novel]]
        self.buffer = [(t, v) for t, v in self.buffer if self.t - t <= G.CONFIG['buffer_horizon']]
        for j, m in enumerate(self.mods):
            if not m.anchored and (owner == j).any():
                take = (owner == j) & (w[:, j] >= 0.5)
                if take.any(): m.online(x[take], G.softmax(m.scores(x[take])))
        if len(self.buffer) >= G.CONFIG['buffer_min'] and sum(not m.anchored for m in self.mods) < G.CONFIG['max_provisional']:
            B = np.array([v for _, v in self.buffer]); ref = self.mods[self.nearest(B)]
            new = LDAModule(ref.g.means + (B.mean(0) - ref.g.means.mean(0)), gauss_ref=ref.g, q=ref.radius())
            new.own_d = []
            self.mods.append(em_refine(new, B, kappa=float(self.k))); self.buffer = []; self.opened += 1

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: (Bank(a, n, shots) if a in NEW else Arm(a, n)) for a in ARMS}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned')}
    gate = dict(seen=0, updated=0, novel=0); best, final = {a: {} for a in ARMS}, {a: {} for a in ARMS}
    def run_stream(cond, lo, hi, phase):
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in range(n)]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                if a in NEW:
                    p, w = arm.predict(x[b]); arm.observe(x[b], w)
                else:
                    p, extra = arm.predict(x[b], cond)
                    if a == 'gcm_full' and extra is not None:
                        info, nov = arm.sys.observe(x[b], *extra)
                        if phase == 'uncommissioned': gate['seen'] += len(b); gate['updated'] += info['updated']; gate['novel'] += int(nov.sum())
                    else: arm.observe(x[b], extra)
                stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
    for j, cond in enumerate(order):
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in range(n)])
        ys = np.repeat(np.arange(n), shots); gs = np.tile(np.arange(shots) % 2, n)
        for a, arm in arms.items():
            if a in NEW: arm.commission(j, x[sup], ys, gs)
            else: arm.commission(cond, x[sup], ys, gs)
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a, arm in arms.items():
            for e in order[:j + 1]:
                q = np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)])
                p = arm.predict(x[q])[0] if a in NEW else arm.predict(x[q], e, stateful=False)[0]
                s = ba(y[q], p, n); best[a][e] = max(best[a].get(e, -1), s); final[a][e] = s
    out = {}
    for a in ARMS:
        f = [final[a][e] for e in order]; fg = [best[a][e] - final[a][e] for e in order]
        r = dict(final_seen_ba=float(np.mean(f)), mean_forget=float(np.mean(fg)), worst_forget=float(np.max(fg)),
                 labels=(arms[a].labels if a in NEW else shots * n * len(order)))
        for ph in ('uncommissioned', 'commissioned'):
            yy, pp = stream[a, ph]; r[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if a == 'em_new': r['modules_opened'] = arms[a].opened
        out[a] = r
    out['gcm_full'].update(gate_seen=gate['seen'], gate_updated=gate['updated'], gate_novel=gate['novel'])
    return out

def task(dataset, features, outdir, tid):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset == 'mcc5' else sorted(np.unique(d).tolist())
    B = blocks(y, d, conds, n)
    shots, seed = SHOTS[tid // len(SEEDS)], SEEDS[tid % len(SEEDS)]
    res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        r = run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items(): res.append(dict(dataset=dataset, shots=shots, seed=seed, order='-'.join(map(str, order)), arm=a, **v))
        print('done', dataset, shots, seed, order, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'{dataset}-task-{tid}.json'), 'w'), indent=1)

def summary(outdir):
    rows = []
    for f in sorted(os.listdir(outdir)):
        if f.endswith('.json') and '-task-' in f: rows += json.load(open(os.path.join(outdir, f)))
    L = ['CTTDA STUDY 2: label-free (em_new) and health-only commissioning of Gaussian condition modules.',
         'oracle_route uses the TRUE condition and is NOT deployable. Queries scored without router state.']
    key = lambda r: (r['seed'], r['order'])
    for ds in sorted({r['dataset'] for r in rows}):
        R = [r for r in rows if r['dataset'] == ds]
        L += ['', f'===== {ds.upper()}: tasks {len({(r["shots"], r["seed"]) for r in R})}/9 =====',
              'shots | arm | labels | final seen BA | mean forget | worst forget | uncommissioned | commissioned']
        g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == a], float)
        for s in SHOTS:
            for a in ARMS:
                if len(g(s, a, 'final_seen_ba')):
                    L.append(f'{s:2d} | {a:15s} | {np.mean(g(s,a,"labels")):6.0f} | ' + ' | '.join(f'{np.mean(g(s,a,k)):6.2f}' for k in ('final_seen_ba','mean_forget','worst_forget','stream_uncommissioned','stream_commissioned')))
        L += ['', 'PAIRED per run: shots | comparison | metric | mean diff pp | 95% t-interval | runs > 0']
        verdict = {}
        def pair(s, a, b, m):
            A = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == a}; Bb = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == b}
            dd = np.array([A[k] - Bb[k] for k in A if k in Bb])
            if len(dd) < 2: return None
            h = 2.11 * dd.std(ddof=1) / np.sqrt(len(dd))
            L.append(f'{s:2d} | {a} - {b} | {m} | {dd.mean():+6.2f} | [{dd.mean()-h:+.2f}, {dd.mean()+h:+.2f}] | {int((dd>0).sum())}/{len(dd)}')
            return dd
        for s in SHOTS:
            d4 = pair(s, 'em_new', 'lda_bank', 'stream_uncommissioned'); pair(s, 'em_new', 'gcm_full', 'stream_uncommissioned')
            pair(s, 'em_new', 'lda_bank', 'final_seen_ba')
            d3 = pair(s, 'health_only', 'lda_bank', 'final_seen_ba'); d5 = pair(s, 'health_em', 'health_only', 'final_seen_ba')
            pair(s, 'lda_bank', 'gauss_bank', 'final_seen_ba')
            verdict[s] = dict(H3=None if d3 is None else bool(d3.mean() >= -3), H4=None if d4 is None else bool(d4.mean() >= 5 and (d4 > 0).sum() >= 12),
                              H5=None if d5 is None else bool((d5 > 0).sum() >= 12))
        L += ['', 'PREREGISTERED CHECKS (mechanical):']
        for s in SHOTS:
            gs_, gu = g(s, 'gcm_full', 'gate_seen').sum(), g(s, 'gcm_full', 'gate_updated').sum(); gn = g(s, 'gcm_full', 'gate_novel').sum()
            op = g(s, 'em_new', 'modules_opened').mean() if len(g(s, 'em_new', 'modules_opened')) else float('nan')
            L.append(f'{s:2d}-shot | em_new opened {op:.2f} modules/run | H3 health_only within 3pp of lda_bank: {verdict[s]["H3"]} | H4 em_new >= +5pp & >=12/18 on uncommissioned: {verdict[s]["H4"]} | '
                     f'H5 health_em > health_only in >=12/18: {verdict[s]["H5"]} | D1 gcm_full updated {100*gu/max(gs_,1):.1f}% of uncommissioned windows, flagged novel {100*gn/max(gs_,1):.1f}%')
    L += ['', 'Limits: MCC5 has one recording per class and condition; PU uses 14 bearing-ID classes; results conditional on these recordings;',
          'runs share seeds and data, so t-intervals are optimistic. Report absent gains as absent.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(4):
            shift = r.normal(size=D) * 0.8; rot = r.normal(size=(n, D)) * 0.6
            for k in range(n): X.append(cls[k] + shift + rot[k] + 3.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        p = '/tmp/c2_selftest.npz'; np.savez(p, features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        ORDERS = 2; import shutil; shutil.rmtree('/tmp/c2_out', ignore_errors=True)
        task('pu', p, '/tmp/c2_out', 0); summary('/tmp/c2_out')
