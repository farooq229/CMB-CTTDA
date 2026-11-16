"""CTTDA study 4: DOTA (NeurIPS 2025) on frozen UniFreq features, with and without uncertainty-triggered feedback.

PREREGISTERED (2026-11-12, before any run of this file). Protocol/seeds/orders/blocks identical to cttda2/3.
DOTA (Han et al., NeurIPS 2025) as published: one Gaussian per class with shared covariance, initialised from the first
commissioning (means; covariance = Ledoit-Wolf; mass c_k = k), updated online from every window with soft
responsibilities r = fused posterior (Eq. mean/cov updates with accumulated mass), precision [(1-e)S + eI]^-1, e=1e-4;
prediction softmax(prior_logits + lam * f), lam = min(rho*n_seen, eta), rho=0.01, eta=0.5 (mid grid values).
The prior ('zero-shot' role) is the lda_bank posterior (log). Feedback (DOTA Sec. 3.2): a window whose prior confidence
falls below the running gamma-percentile of all confidences so far is labelled and enters the update one-hot.
Arms:
  lda_bank  : every condition commissioned with k labels/class (reference).
  em_new    : cttda2 label-free modules, every condition commissioned (reference).
  dota      : DOTA on top of lda_bank; commissioning labels also enter DOTA one-hot.
  first_only: commissioned on condition 1 only; no further labels or adaptation (lower bound).
  dota_fb5 / dota_fb15 : commissioning on condition 1 only; afterwards labels ONLY via DOTA feedback (gamma 5% / 15%).
  em_fb5 / em_fb15     : em_new modules, condition 1 commissioned only; feedback labels (same rule) update the module
                         that owns the window (one-hot, online MAP) and count as labels.
  typiclust : (TypiClust, ICML 2022) conditions 2..4 are NOT commissioned with k labels; at the commissioning moment the
              windows seen since the last commissioning that no existing module explains (outside every module's
              radius, calibrated label-free from its first 200 confidently owned stream windows; all windows if fewer than 2C) are clustered (k-means, C clusters, 5 inits), the densest window per
              cluster (typicality = 1 / mean distance to its 20 nearest neighbours within the cluster) is labelled, the label is
              given to the whole cluster, and a module is fitted (means + Ledoit-Wolf covariance from the pseudo-labelled
              windows; classes never named keep the nearest module's means shifted by the batch mean). C labels per condition.
  random_c  : same budget: C random windows from the same pool are labelled; pool windows take the label of their
              nearest labelled window; same module fit.
  lda_1shot : same budget but class-balanced oracle sampling: 1 labelled window per class (standard 1-shot commissioning),
              means = those windows, covariance from condition 1.
  typiclust2: as typiclust with 2C clusters (2C labels per condition), to reduce merged or unnamed classes.
  confirm rate (typiclust, typiclust2): before each query, the cluster's name is PROPOSED label-free (argmax of the mean
              posterior of its windows under the nearest module shifted to the pool mean); the share of proposals equal to the
              queried label = share of expert answers that are a confirmation instead of a fresh label.
Hypotheses: H14 typiclust2 - typiclust final seen BA: mean >= +3 pp and > 0 in >= 12/18 runs.
  H12 typiclust - random_c final seen BA: mean >= +5 pp and > 0 in >= 12/18 runs.
  H13 typiclust final seen BA >= lda_1shot - 3 pp (same labels per condition, no class-balanced sampling needed).
  H9  dota - lda_bank on uncommissioned stream BA: mean >= +5 pp and > 0 in >= 12/18 runs.
  H10 (label efficiency, k=5 and 10): best of dota_fb5/em_fb5 final seen BA within 3 pp of lda_bank while using fewer labels.
  H11 dota_fb15 final seen BA within 3 pp of lda_bank at every k (labels reported).
Reported as measured; no post-hoc promotion.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, STREAM, SUPPORT, QUERY
from cttda2 import Bank, LDAModule, SHOTS, SEEDS, ORDERS, LENGTH

ARMS = ['lda_bank', 'em_new', 'dota', 'first_only', 'dota_fb5', 'dota_fb15', 'em_fb5', 'em_fb15', 'typiclust', 'typiclust2', 'random_c', 'lda_1shot']
NAMING = ('typiclust', 'typiclust2', 'random_c', 'lda_1shot')
GAMMA = dict(dota_fb5=0.05, dota_fb15=0.15, em_fb5=0.05, em_fb15=0.15)

class Dota:
    def __init__(self, n, rho=0.01, eta=0.5, eps=1e-4):
        self.n, self.rho, self.eta, self.eps, self.mu = n, rho, eta, eps, None; self.seen = 0
    def init(self, xs, ys, k):
        g, _ = G.fit_gaussian(xs, G.onehot(ys, self.n)); self.mu, self.S, self.c = g.means.copy(), g.cov.copy(), np.full(self.n, float(k)); self._prec()
    def _prec(self):
        A = (1 - self.eps) * self.S + self.eps * np.eye(len(self.S)); self.L = np.linalg.cholesky(np.linalg.inv(A))
    def f(self, x):
        xw, mw = x @ self.L, self.mu @ self.L
        return -0.5 * np.maximum((xw ** 2).sum(1)[:, None] - 2 * xw @ mw.T + (mw ** 2).sum(1)[None, :], 0)
    def fuse(self, prior_logits, x):
        lam = min(self.rho * self.seen, self.eta); return G.softmax(prior_logits + lam * self.f(x))
    def update(self, x, r):
        m = r.sum(0); tot = self.c.sum()
        resid = sum((r[:, k:k + 1] * (x - self.mu[k])).T @ (x - self.mu[k]) for k in range(self.n) if m[k] > 1e-9)
        self.S = (tot * self.S + resid) / (tot + m.sum())
        self.mu = (self.c[:, None] * self.mu + r.T @ x) / (self.c + m)[:, None]; self.c = self.c + m; self._prec(); self.seen += len(x)

def kmeans(X, c, rng, inits=5, iters=30):
    best = None
    for _ in range(inits):
        C = X[rng.choice(len(X), c, replace=False)]
        for _ in range(iters):
            a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(c)])
        inertia = ((X - C[a]) ** 2).sum()
        if best is None or inertia < best[0]: best = (inertia, a)
    return best[1]

def module_from_pseudo(bank, X, yp, n):
    ref = bank.mods[bank.nearest(X)]
    resp = G.onehot(yp, n); named = resp.sum(0) > 0
    g, _ = G.fit_gaussian(X, resp)
    means = ref.g.means + (X.mean(0) - ref.g.means.mean(0)); means[named] = g.means[named]
    m = LDAModule(means, gauss_ref=g, q=ref.radius()); m.anchored = True; m.own_d = []; return m

class Runner:
    """One arm: a Bank (lda_bank / em_new behaviour) plus optional DOTA and feedback."""
    def __init__(self, name, n, shots):
        self.name, self.n = name, n
        self.bank = Bank('em_new' if name.startswith('em') else 'lda_bank', n, shots)
        self.dota = Dota(n) if name.startswith('dota') else None
        self.gamma = GAMMA.get(name); self.confs = []; self.fb_labels = 0; self.confirm_hits = 0; self.confirm_total = 0
        self.commission_all = name in ('lda_bank', 'em_new', 'dota')
    def commission(self, j, xs, ys, gs, xpool_true=None, rng=None):
        if self.name in NAMING and j > 0:
            n = self.n; b = self.bank
            if self.name == 'lda_1shot':
                pick = np.array([np.flatnonzero(ys == k)[0] for k in range(n)])
                ref = b.mods[0]; m = LDAModule(xs[pick], gauss_ref=ref.g, q=ref.radius()); m.anchored = True
                self.fb_labels += n
            else:
                X = np.array(b.memory); Y = np.array(b.memory_y); assert len(X) == len(Y)
                unexplained = np.min(np.column_stack([m.dmin(X) / m.radius() for m in b.mods]), 1) > 1.0
                if unexplained.sum() >= 2 * n: X, Y = X[unexplained], Y[unexplained]
                if self.name.startswith('typiclust'):
                    nc = n if self.name == 'typiclust' else min(2 * n, len(X) // 2)
                    a = kmeans(X, nc, rng); yp = np.empty(len(X), int)
                    ref = b.mods[b.nearest(X)]; shifted = G.Gaussian(ref.g.means + (X.mean(0) - ref.g.means.mean(0)), ref.g.cov)
                    post = G.softmax(shifted.class_scores(X))
                    for c in np.unique(a):
                        idx = np.flatnonzero(a == c); Z = X[idx]
                        if len(idx) > 1:
                            D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(20, len(idx) - 1)
                            typ = 1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12); q = idx[int(typ.argmax())]
                        else: q = idx[0]
                        yp[idx] = Y[q]; self.fb_labels += 1
                        self.confirm_total += 1; self.confirm_hits += int(post[idx].mean(0).argmax() == Y[q])
                else:
                    q = rng.choice(len(X), n, replace=False); self.fb_labels += n
                    yp = Y[q][((X[:, None] - X[q][None]) ** 2).sum(-1).argmin(1)]
                m = module_from_pseudo(b, X, yp, n)
            b.mods.append(m); b.memory = []; b.memory_y = []
            return
        if j == 0 or self.commission_all:
            self.bank.commission(j, xs, ys, gs); self.bank.memory_y = []
            if self.dota is not None:
                if self.dota.mu is None: self.dota.init(xs, ys, len(ys) // self.n)
                else: self.dota.update(xs, G.onehot(ys, self.n))
    @property
    def labels(self): return self.bank.labels + self.fb_labels
    def prior(self, x):
        w = self.bank.weights(x); p = sum(w[:, [j]] * G.softmax(m.scores(x)) for j, m in enumerate(self.bank.mods)); return p, w
    def predict(self, x):
        p, w = self.prior(x)
        if self.dota is not None and self.dota.mu is not None: p = self.dota.fuse(np.log(p + 1e-12), x)
        return p, w
    def step(self, x, ytrue, adapt=True):
        p, w = self.predict(x); pred = p.argmax(1)
        if not adapt or self.name == 'first_only': return pred
        fb = np.zeros(len(x), bool)
        if self.gamma is not None:
            conf = p.max(1)
            for i, s in enumerate(conf):
                if len(self.confs) >= 20 and s < np.quantile(self.confs, self.gamma): fb[i] = True
                self.confs.append(float(s))
            self.fb_labels += int(fb.sum())
        if not hasattr(self.bank, 'memory_y'): self.bank.memory_y = []
        self.bank.memory_y = (self.bank.memory_y + list(ytrue))[-G.CONFIG['memory_cap']:]
        r = p.copy(); r[fb] = G.onehot(ytrue[fb], self.n)
        if self.dota is not None: self.dota.update(x, r)
        self.bank.observe(x, w)
        if self.name in NAMING:                    # label-free radius calibration (as em_new): first 200 confidently owned windows
            owner = w.argmax(1)
            for j, m in enumerate(self.bank.mods):
                if len(m.own_d) < 200:
                    t = (owner == j) & (w[:, j] >= 0.9)
                    if t.any(): m.own_d += list(m.dmin(x[t]))[:200 - len(m.own_d)]
        if fb.any() and self.name.startswith('em'):
            owner = w.argmax(1)
            for j, m in enumerate(self.bank.mods):
                t = fb & (owner == j)
                if t.any():
                    if m.anchored: m.kappa = max(m.kappa, 1.0); m.mu0 = m.g.means.copy() if m.N.sum() == 0 else m.mu0
                    m.online(x[t], G.onehot(ytrue[t], self.n))
        return pred

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: Runner(a, n, shots) for a in ARMS}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned')}
    best, final = {a: {} for a in ARMS}, {a: {} for a in ARMS}
    def run_stream(cond, lo, hi, phase):
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in range(n)]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b]); stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
    for j, cond in enumerate(order):
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in range(n)])
        ys = np.repeat(np.arange(n), shots); gs = np.tile(np.arange(shots) % 2, n)
        for arm in arms.values(): arm.commission(j, x[sup], ys, gs, rng=np.random.default_rng([j, shots, 99]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a, arm in arms.items():
            for e in order[:j + 1]:
                q = np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)])
                s = ba(y[q], arm.predict(x[q])[0].argmax(1), n); best[a][e] = max(best[a].get(e, -1), s); final[a][e] = s
    out = {}
    for a in ARMS:
        f = [final[a][e] for e in order]; fg = [best[a][e] - final[a][e] for e in order]
        r = dict(final_seen_ba=float(np.mean(f)), mean_forget=float(np.mean(fg)), worst_forget=float(np.max(fg)), labels=int(arms[a].labels))
        for ph in ('uncommissioned', 'commissioned'):
            yy, pp = stream[a, ph]; r[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if arms[a].confirm_total: r['confirm_rate'] = 100.0 * arms[a].confirm_hits / arms[a].confirm_total
        out[a] = r
    return out

def task(dataset, features, outdir, tid):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())  # pu, cwru: all domains
    B = blocks(y, d, conds, n); shots, seed = SHOTS[tid // len(SEEDS)], SEEDS[tid % len(SEEDS)]; res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        r = run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items(): res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm=a, **v))
        print('done', dataset, shots, seed, order, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'{dataset}-task-{tid}.json'), 'w'), indent=1)

def summary(outdir):
    rows = []
    for f in sorted(os.listdir(outdir)):
        if f.endswith('.json') and '-task-' in f: rows += json.load(open(os.path.join(outdir, f)))
    key = lambda r: (r['seed'], r['o'])
    L = ['CTTDA STUDY 4: DOTA (NeurIPS 2025) on frozen UniFreq features; uncertainty-triggered feedback replaces commissioning.',
         'labels = all labels used per run (commissioning + feedback). Stream BA is prequential (predict, then any label).']
    def pair(R, s, a, b, m):
        A = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == a}; Bd = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == b}
        dd = np.array([A[k] - Bd[k] for k in A if k in Bd])
        if len(dd) < 2: return None, ''
        h = 2.11 * dd.std(ddof=1) / np.sqrt(len(dd)); return dd, f'{dd.mean():+6.2f} | [{dd.mean()-h:+.2f}, {dd.mean()+h:+.2f}] | {int((dd>0).sum())}/{len(dd)}'
    for ds in [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds]; g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == a], float)
        L += ['', f'===== {ds.upper()}: tasks {len({(r["shots"], r["seed"]) for r in R})}/9 =====',
              'shots | arm | labels | final seen BA | mean forget | worst forget | uncommissioned | commissioned']
        for s in SHOTS:
            for a in ARMS:
                if len(g(s, a, 'final_seen_ba')):
                    L.append(f'{s:2d} | {a:10s} | {np.mean(g(s,a,"labels")):6.0f} | ' + ' | '.join(f'{np.mean(g(s,a,k)):6.2f}' for k in ('final_seen_ba','mean_forget','worst_forget','stream_uncommissioned','stream_commissioned')))
        L += ['', 'PAIRED: shots | comparison | metric | mean diff pp | 95% t-interval | runs > 0 | verdict']
        for s in SHOTS:
            dd, t = pair(R, s, 'dota', 'lda_bank', 'stream_uncommissioned')
            if dd is not None: L.append(f'{s:2d} | dota - lda_bank | uncommissioned | {t} | H9 {"PASS" if dd.mean() >= 5 and (dd>0).sum() >= 12 else "FAIL"}')
            dd, t = pair(R, s, 'dota', 'lda_bank', 'final_seen_ba'); L.append(f'{s:2d} | dota - lda_bank | final seen | {t} |')
            for a in ('dota_fb5', 'em_fb5', 'dota_fb15', 'em_fb15', 'first_only'):
                dd, t = pair(R, s, a, 'lda_bank', 'final_seen_ba')
                if dd is None: continue
                lab = np.mean(g(s, a, 'labels')) / max(np.mean(g(s, 'lda_bank', 'labels')), 1)
                L.append(f'{s:2d} | {a} - lda_bank | final seen | {t} | labels {100*lab:.0f}% of lda_bank')
            for a in NAMING:
                dd, t = pair(R, s, a, 'lda_bank', 'final_seen_ba')
                if dd is not None: L.append(f'{s:2d} | {a} - lda_bank | final seen | {t} | labels {100*np.mean(g(s,a,"labels"))/max(np.mean(g(s,"lda_bank","labels")),1):.0f}% of lda_bank')
            d12, t12 = pair(R, s, 'typiclust', 'random_c', 'final_seen_ba'); d13, t13 = pair(R, s, 'typiclust', 'lda_1shot', 'final_seen_ba')
            if d12 is not None:
                L.append(f'{s:2d} | typiclust - random_c | final seen | {t12} | H12 {"PASS" if d12.mean() >= 5 and (d12>0).sum() >= 12 else "FAIL"}')
                L.append(f'{s:2d} | typiclust - lda_1shot | final seen | {t13} | H13 {"PASS" if d13.mean() >= -3 else "FAIL"}')
            d14, t14 = pair(R, s, 'typiclust2', 'typiclust', 'final_seen_ba')
            if d14 is not None: L.append(f'{s:2d} | typiclust2 - typiclust | final seen | {t14} | H14 {"PASS" if d14.mean() >= 3 and (d14>0).sum() >= 12 else "FAIL"}')
            for a in ('typiclust', 'typiclust2'):
                cr = [r['confirm_rate'] for r in R if r['shots'] == s and r['arm'] == a and 'confirm_rate' in r]
                if cr: L.append(f'{s:2d} | {a} | proposed cluster name already correct (expert only confirms): {np.mean(cr):.1f}% of queries')
            fb5 = [pair(R, s, a, 'lda_bank', 'final_seen_ba')[0] for a in ('dota_fb5', 'em_fb5')]
            fewer = [np.mean(g(s, a, 'labels')) < np.mean(g(s, 'lda_bank', 'labels')) for a in ('dota_fb5', 'em_fb5')]
            h10 = any(d is not None and d.mean() >= -3 and f for d, f in zip(fb5, fewer)) if s in (5, 10) else None
            d15 = pair(R, s, 'dota_fb15', 'lda_bank', 'final_seen_ba')[0]
            L.append(f'{s:2d}-shot | H10 {"n/a" if h10 is None else ("PASS" if h10 else "FAIL")} | H11 {"PASS" if d15 is not None and d15.mean() >= -3 else "FAIL"}')
    L += ['', 'GAP CLOSED (% of the final-seen-BA gap between first_only = 0% and lda_bank = 100%; fairer across datasets of different difficulty)',
          'dataset | shots | gap pp | ' + ' | '.join(a for a in ARMS if a not in ('lda_bank', 'first_only'))]
    for ds in [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds]
        for s in SHOTS:
            m = lambda a: np.mean([r['final_seen_ba'] for r in R if r['shots'] == s and r['arm'] == a] or [np.nan])
            lo, hi = m('first_only'), m('lda_bank'); gap = hi - lo
            L.append(f'{ds} | {s:2d} | {gap:5.1f} | ' + ' | '.join(f'{100*(m(a)-lo)/gap:5.0f}%' if gap > 1 else '  n/a' for a in ARMS if a not in ('lda_bank', 'first_only')))
    L += ['', 'Limits: DOTA hyperparameters fixed at mid-grid values (no tuning); feedback labels come from the true labels and',
          'are assumed correct; MCC5 one recording per class/condition; t-intervals optimistic.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        import shutil; shutil.rmtree('/tmp/c4_out', ignore_errors=True)
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(4):
            shift = r.normal(size=D) * 2.0; rot = r.normal(size=(n, D)) * 0.8
            for k in range(n): X.append(cls[k] + shift + rot[k] + 2.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c4_pu.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda4 as M; M.ORDERS = 2; M.task('pu', '/tmp/c4_pu.npz', '/tmp/c4_out', 0); M.summary('/tmp/c4_out')
