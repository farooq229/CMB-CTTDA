"""SEEDED TRANSDUCTIVE LABELLING (STL) RUN: dev -> preregistered selection -> held-out test, one submission.

WHY. The diagnostic run (DX, dev split) located the Objective-2 loss of CMB-AL-PC in the naming step: every pool window
inherited the label of its k-means cluster's queried window (hard cluster-level pseudo-labels; 16-31% impure clusters;
pool pseudo-label accuracy 87-93%). Oracle pool labels closed the whole named-condition gap to Ref-LDA (+2.4 to +3.7 pp);
better query choice (<= +0.8 pp) and a clean pool (<= +1.3 pp, vanishing with correct labels) did not.
FIX (literature). Replace hard cluster labels by joint transductive inference over the naming pool, with the expert answers
as clamped seeds:  min_Z  sum_i sum_c z_ic * a_ic  -  lambda * sum_ij w_ij z_i.z_j ,  z_i on the simplex,
  a_ic = 0.5 * Mahalanobis(x_i, mu_c; pooled covariance) / sigma   (Gaussian/LDA unary = the module's own model; TransCLIP,
         NeurIPS 2024; sigma = median top-1/top-2 unary margin of the pool, so lambda is in units of a typical margin),
  w_ij = row-normalised symmetric cosine kNN graph of the pool (Laplacian term; LaplacianShot, ICML 2020),
  seeds: queried windows clamped to the expert label (replaces TransCLIP's text-prior KL anchor),
  no class-balance prior; classes may stay empty (StatA, CVPR 2025: variable number of effective classes).
Solved by block majorize-minimize: decoupled z-updates z_i = softmax(-a_i + lambda * (W z)_i) (5 inner bound steps), then
means of expert-named classes re-estimated from soft assignments (MAP, kappa = 2 toward the cluster-label means); 10 outer
steps. Ownership filter: only pool windows that the new module explains better than every older module (plus the seeds)
update means and residuals; all windows stay in the graph. (Fixed on synthetic data before any real-data run: without it
old-condition windows in the pool raised forgetting to 2-7 pp; with it FGT 0.1-0.5 pp, RAA(old) 96-99%.)
Pooled covariance unchanged (PC); only owned windows with max z >= 0.9 enter the pooled residuals. Query selection, label
budget (2 queries/class), routing, drift detection, novelty radius: unchanged from CMB-PC.
Alternative: seeded label spreading (LS; Zhou et al., NIPS 2004; alpha = 0.99, same graph), hard labels from argmax.

PROTOCOL (fixed before any run of this file, 2026-11-13).
 STAGE 1  DEV: seeds 30-32, query windows 70-84; PU, MCC5, MCC5-order; k in {5,10,20}; 6 orders; operator and drift modes.
          Candidates: LS; STL lambda in {0,1,2,4} with kNN k = 10; STL lambda = 2 with k in {5,20}. Also CMB-PC base, oracle
          all-labels ceiling, Ref-LDA, Source-only.
 SELECTION (automatic, in the select job): score = mean over dataset x k x mode of A_new(candidate) - A_new(CMB-PC base,
          same mode). Eligible iff in every dataset x k x mode: FGT <= 1 pp and FGT <= base FGT + 0.5 pp and RAA(old) >=
          base RAA(old) - 1 pp. Selected = highest score among eligible (ties -> smaller lambda). If none eligible or no
          positive score, the highest-scoring candidate is still carried to test and the readout says "no dev gain".
 STAGE 2  TEST: seeds 40-42, query windows 85-99 (never read before); PU, CWRU, MCC5, MCC5-order; main + new-fault scenario.
 HYPOTHESES (test; per dataset and k; gap = Ref-LDA - Source-only A_last; gap checks n/a when gap < 1 pp):
  S1 Obj2  CMB-AL-Op-STL - CMB-AL-Op-PC (same 2 queries/class): mean > 0 and > 0 in >= 12/18 runs.
  S2 Obj2  CMB-AL-Op-STL - TypiClust-2q (equal budget): mean > 0 and > 0 in >= 12/18 runs.
  S3 Obj2  CMB-AL-Op-STL closes >= 95% of the gap.
  S4 Obj1  CMB-AL-Op-STL and CMB-AL-Drift-STL: FGT <= 1 pp.
  S5 Obj2  CMB-AL-Drift-STL: 0 recurrence labels in >= 16/18 runs and A_last >= CMB-AL-Op-STL - 2 pp.
  S6 Obj1  CMB-FS-PC: A_last >= Ref-LDA - 0.5 pp, FGT <= 1 pp, BWT >= -1 pp.
  S7 Obj3  OSR-Drift-STL vs Closed-Drift-STL: novel recall >= 80%, <= 6 fault queries, old FGT <= twin + 0.5 pp,
           old A_last >= twin - 1 pp, WAR <= 20%.
 Reported as measured; no post-hoc changes.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import blocks
from cttda2 import LDAModule, SHOTS, ORDERS, LENGTH
from cttda4 import Runner
import cttda5 as V1
import cttda8 as C8

SEEDS_DEV, SEEDS_TEST = (30, 31, 32), (40, 41, 42)
Q_DEV, Q_TEST = (70, 85), (85, 100)
OUTER, INNER, KAPPA, LS_ALPHA = 10, 5, 2.0, 0.99
OWN = True    # ownership filter: only windows the new module explains better than every older module update means/residuals
CAND = {'ls': ('ls', 0.0, 10), 'stl_l0': ('stl', 0.0, 10), 'stl_l1': ('stl', 1.0, 10), 'stl_l2': ('stl', 2.0, 10),
        'stl_l4': ('stl', 4.0, 10), 'stl_l2_k5': ('stl', 2.0, 5), 'stl_l2_k20': ('stl', 2.0, 20)}
DEV_DS = ('pu', 'mcc5', 'mcc5order')

def knn_graph(X, k):
    S = X @ X.T; np.fill_diagonal(S, -np.inf); k = min(k, len(X) - 1)
    nb = np.argpartition(-S, k, 1)[:, :k]; A = np.zeros_like(S); A[np.arange(len(X))[:, None], nb] = 1.0
    return np.maximum(A, A.T)

def label_spreading(X, qi, ql, n, k):
    W = knn_graph(X, k); d = W.sum(1); d[d == 0] = 1; Sm = W / np.sqrt(d)[:, None] / np.sqrt(d)[None]
    Y0 = np.zeros((len(X), n)); Y0[qi, ql] = 1.0
    F = np.linalg.solve(np.eye(len(X)) - LS_ALPHA * Sm, Y0); F = np.maximum(F, 0)
    cm = F.sum(0); F = F / np.where(cm > 0, cm, 1.0)[None]          # class-mass normalisation (Zhu et al., 2003)
    s = F.sum(1, keepdims=True); Z = np.where(s > 0, F / np.maximum(s, 1e-12), 0.0); return Z

def stl_assign(X, qi, ql, means0, cov, allowed, named, lam, k, own=None):
    n = len(means0); g = G.Gaussian(means0, cov); means = means0.copy(); Q = G.onehot(ql, n)
    P = knn_graph(X, k); P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    U = -0.5 * g.mahalanobis(X, means); U[:, ~allowed] = -np.inf
    top = np.sort(U[:, allowed], 1)
    sig = float(np.median(top[:, -1] - top[:, -2])) if top.shape[1] >= 2 else 1.0; sig = max(sig, 1e-6)
    Z = G.softmax(U / sig); Z[qi] = Q
    for _ in range(OUTER):
        U = -0.5 * g.mahalanobis(X, means) / sig; U[:, ~allowed] = -np.inf
        for _ in range(INNER):
            Z = G.softmax(U + lam * (P @ Z)); Z[qi] = Q
        Zw = Z if own is None else Z * own[:, None]; cnt = Zw.sum(0); upd = named & (cnt > 0)
        means[upd] = (Zw.T @ X + KAPPA * means0)[upd] / (cnt + KAPPA)[upd][:, None]
    return Z, means

def stl_name_pool(self, X, Y, rng):
    """CMB-PC naming (AC off) with the label-inference step replaced by LS / STL / oracle."""
    before = self.namings; n = self.n; anc = self.anchored()
    ref = anc[int(np.argmax([m.loglik(X).mean() for m in anc]))]
    base = ref.g.means + (X.mean(0) - ref.g.means.mean(0))
    nc = min(self.cpc * n, len(X) // 2)
    if nc < 2: return
    a = V1.kmeans(X, nc, rng); groups = [np.flatnonzero(a == c) for c in np.unique(a)]
    post = G.softmax(G.Gaussian(base, ref.g.cov).class_scores(X)); yp = np.empty(len(X), int); qi, ql = [], []
    for idx in groups:
        q = C8.typical(X, idx); yp[idx] = Y[q]; qi.append(q); ql.append(int(Y[q])); self.extra_labels += 1
        self.confirm_total += 1; self.confirm_hits += int(post[idx].mean(0).argmax() == Y[q])
    qi, ql = np.array(qi), np.array(ql); self.last_q = ql
    named = np.bincount(ql, minlength=n) > 0
    g, _ = G.fit_gaussian(X, G.onehot(yp, n)); means = base.copy(); means[named] = g.means[named]
    cov = G.ledoit_wolf(np.array(self.res))[0] if self.PC and len(self.res) >= 2 else g.cov
    emc = self._em_classes(ref, named); r = G.onehot(yp, n); pl0 = float((yp == Y).mean())
    own = np.ones(len(X), bool)
    if OWN and self.method in ('ls', 'stl'):
        own = G.Gaussian(means, cov).log_likelihood(X) >= np.max(np.column_stack([a_.loglik(X) for a_ in anc]), 1); own[qi] = True
    if self.method == 'oracle':
        r = G.onehot(Y, n); named = named | (np.bincount(Y, minlength=n) > 0)
        g2, _ = G.fit_gaussian(X, r); means[named] = g2.means[named]
    elif self.method == 'ls':
        Z = label_spreading(X, qi, ql, n, self.knn); ok = Z.sum(1) > 0
        lab = np.where(ok, Z.argmax(1), yp); conf = np.where(ok, Z.max(1), 0.0); r = G.onehot(lab, n)
        rw = r * own[:, None]; cnt = rw.sum(0); upd = named & (cnt > 0); means[upd] = (rw.T @ X)[upd] / cnt[upd][:, None]
    elif self.method == 'stl':
        allowed = emc.copy(); allowed[named] = True
        r, means = stl_assign(X, qi, ql, means, cov, allowed, named, self.lam, self.knn, own if OWN else None)
    if self.method != 'ls': conf = r.max(1)
    self.diag.append(dict(pool=int(len(X)), pl_cluster=pl0, pl_final=float((r.argmax(1) == Y).mean()),
                          kept=float((r.max(1) >= C8.CONF_RES).mean())))
    m = LDAModule(means, gauss_ref=G.Gaussian(means, cov), q=ref.radius()); m.anchored = True; m.own_d = []
    self.bank.mods = anc + [m]; self.bank.buffer = []; self.namings += 1
    if self.PC:
        keep = (conf >= C8.CONF_RES) & emc[r.argmax(1)] & own
        if keep.any(): self._add_res(X[keep], r.argmax(1)[keep], means)
        self._refresh_cov()
    if self.namings != before: self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []

class STLRunner(C8.FinalRunner8):
    def __init__(self, name, n, shots, method='base', lam=0.0, knn=10):
        super().__init__(name, n, shots, cpc=2, AC=False); self.method, self.lam, self.knn, self.diag = method, lam, knn, []
    def name_pool(self, X, Y, rng):
        if self.method == 'base': C8.FinalRunner8.name_pool(self, X, Y, rng); return
        stl_name_pool(self, X, Y, rng)

class OpenSTL(C8.OpenRunner8):
    def __init__(self, name, n, shots, F, method='base', lam=0.0, knn=10):
        super().__init__(name, n, shots, F); self.AC = False; self.BR = False; self.SSEM = False; self.PC = True
        self.method, self.lam, self.knn, self.diag = method, lam, knn, []
    def name_pool(self, X, Y, rng):
        if self.method == 'base': C8.OpenRunner8.name_pool(self, X, Y, rng); return
        before = self.namings; stl_name_pool(self, X, Y, rng)
        if self.namings != before:
            m = self.bank.mods[-1]; anc = [a for a in self.bank.mods[:-1] if hasattr(a, 'act')]
            m.act = (anc[0].act.copy() if anc else np.ones(self.n, bool)) | (np.bincount(self.last_q, minlength=self.n) > 0)
            if not self.learn: m.act[self.F] = False
        if not hasattr(self, 'src'): self.src = {}
        self.mask(); self._sync()

# ---------------- arms ----------------
SPEC = {}; TECH = {}; LIVE = []
def _spec(arm, mode, method, lam=0.0, knn=10, tech=''):
    SPEC[arm] = (mode, method, lam, knn); TECH[arm] = tech
def dev_arms(group):
    SPEC.clear(); TECH.clear(); mode, px, tag = ('final', 'op', 'Op') if group == 0 else ('final_auto', 'dr', 'Drift')
    _spec(f'{px}_base', mode, 'base', tech=f'CMB-AL-{tag}-PC'); _spec(f'{px}_orc', mode, 'oracle', tech=f'CMB-AL-{tag} +oracle labels')
    for c, (meth, lam, kk) in CAND.items():
        _spec(f'{px}_{c}', mode, meth, lam, kk, tech=f'CMB-AL-{tag}-' + ('LS' if meth == 'ls' else f'STL(l={lam:g},k={kk})'))
    TECH.update(lda_bank='Ref-LDA', first_only='Source-only')
    return list(SPEC) + ['lda_bank', 'first_only']
def test_arms(sel):
    SPEC.clear(); TECH.clear(); meth, lam, kk = CAND[sel]; nm = 'LS' if meth == 'ls' else 'STL'
    _spec('pc_fs', 'final_full', 'base', tech='CMB-FS-PC'); _spec('op_base', 'final', 'base', tech='CMB-AL-Op-PC')
    _spec('dr_base', 'final_auto', 'base', tech='CMB-AL-Drift-PC')
    _spec('op_new', 'final', meth, lam, kk, tech=f'CMB-AL-Op-{nm}'); _spec('dr_new', 'final_auto', meth, lam, kk, tech=f'CMB-AL-Drift-{nm}')
    if meth == 'stl' and lam > 0: _spec('op_nolap', 'final', 'stl', 0.0, kk, tech=f'CMB-AL-Op-STL w/o Laplacian')
    if meth != 'ls': _spec('op_ls', 'final', 'ls', 0.0, 10, tech='CMB-AL-Op-LS (label spreading)')
    _spec('op_orc', 'final', 'oracle', tech='CMB-AL-Op +oracle labels (ceiling)')
    TECH.update(lda_bank='Ref-LDA', first_only='Source-only', lda_1shot='Rand-1shot', typiclust2='TypiClust-2q',
                closed_pc='Closed-FS-PC', closed_auto_pc='Closed-Drift-PC', final_full_open_pc='OSR-FS-PC',
                final_auto_open_pc='OSR-Drift-PC', oracle_new_pc='Oracle-OSR-PC',
                closed_auto_new=f'Closed-Drift-{nm}', final_auto_open_new=f'OSR-Drift-{nm}')
    nf = ('closed_pc', 'closed_auto_pc', 'final_full_open_pc', 'final_auto_open_pc', 'oracle_new_pc', 'closed_auto_new', 'final_auto_open_new')
    NFSPEC.clear(); NFSPEC.update({a: (a.rsplit('_', 1)[0], 'base', 0.0, 10) for a in nf[:5]})
    NFSPEC.update(closed_auto_new=('closed_auto', meth, lam, kk), final_auto_open_new=('final_auto_open', meth, lam, kk))
    return list(SPEC) + ['lda_bank', 'first_only', 'lda_1shot', 'typiclust2'], nf
NFSPEC = {}

def make(a, n, shots):
    if a in SPEC:
        mode, meth, lam, kk = SPEC[a]; r = STLRunner(mode, n, shots, meth, lam, kk); r.arm_name = a; LIVE.append(r); return r
    return Runner(a, n, shots)
def make_nf(a, n, shots, F):
    nm, meth, lam, kk = NFSPEC[a]; r = OpenSTL(nm, n, shots, F, meth, lam, kk); r.arm_name = 'NF:' + a; LIVE.append(r); return r

def _load(features, dataset):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    return x, y, n, conds, blocks(y, d, conds, n)

def _collect(res, r, dataset, shots, seed, o, prefix='', **extra):
    dg = {rr.arm_name: rr.diag for rr in LIVE}
    for a, v in r.items():
        v = dict(v)
        if 'Amat' in v: v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
        v['diag'] = dg.get(prefix + a, [])
        res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm=prefix + a, **extra, **v))

def dev_task(dataset, features, outdir, tid, group):
    C8.QUERY = Q_DEV; arms = dev_arms(group); C8.ARMS, C8.RNG_ARMS, C8.make = arms, set(SPEC), make
    x, y, n, conds, B = _load(features, dataset); shots, seed = SHOTS[tid // 3], SEEDS_DEV[tid % 3]; res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        LIVE.clear(); r = C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        _collect(res, r, dataset, shots, seed, o); print('dev done', dataset, group, shots, seed, order, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'dev-{dataset}-g{group}-task-{tid}.json'), 'w'), indent=1)

def select(devdir, outfile):
    rows = []
    for f in sorted(os.listdir(devdir)):
        if f.startswith('dev-') and f.endswith('.json'): rows += json.load(open(os.path.join(devdir, f)))
    tasks = {(r['dataset'], r['shots'], r['seed'], r['arm'][:2]) for r in rows if r['arm'][:3] in ('op_', 'dr_')}
    L = ['DEV STAGE (seeds 30-32, query windows 70-84): candidates for the naming-pool label inference.',
         f'Completed (dataset, k, seed, mode) cells: {len(tasks)}/54', '',
         'A_new = final BA over the 3 named conditions; PL = pseudo-label accuracy of pool windows (cluster labels -> after inference).']
    m = lambda ds, s, a, k: float(np.nanmean([r[k] for r in rows if r['dataset'] == ds and r['shots'] == s and r['arm'] == a and k in r] or [np.nan]))
    def pl(ds, s, a, k):
        D = [e[k] for r in rows if r['dataset'] == ds and r['shots'] == s and r['arm'] == a for e in r['diag']]
        return 100 * float(np.mean(D)) if D else float('nan')
    for ds in DEV_DS:
        L += ['', f'===== {ds.upper()} =====', 'k | arm | A_last | A_new | FGT | RAA(old) | PL cluster -> final']
        for s in SHOTS:
            for a in ['lda_bank', 'first_only'] + [f'{p}_{c}' for p in ('op', 'dr') for c in ['base', 'orc'] + list(CAND)]:
                tn = TECH.get(a) or a
                L.append(f'{s:2d} | {a:14s} | {m(ds,s,a,"A_last"):6.2f} | {m(ds,s,a,"A_new"):6.2f} | {m(ds,s,a,"FGT"):5.2f} | '
                         f'{m(ds,s,a,"RAA_old"):5.1f} | {pl(ds,s,a,"pl_cluster"):5.1f} -> {pl(ds,s,a,"pl_final"):5.1f}')
    score, elig = {}, {}
    for c in CAND:
        d, ok = [], True
        for ds in DEV_DS:
            for s in SHOTS:
                for p in ('op', 'dr'):
                    a, b = f'{p}_{c}', f'{p}_base'
                    d.append(m(ds, s, a, 'A_new') - m(ds, s, b, 'A_new')); fa, fb = m(ds, s, a, 'FGT'), m(ds, s, b, 'FGT')
                    ok &= bool(fa <= 1 and fa <= fb + 0.5 and m(ds, s, a, 'RAA_old') >= m(ds, s, b, 'RAA_old') - 1)
        score[c] = float(np.nanmean(d)) if not np.all(np.isnan(d)) else float('-inf'); elig[c] = ok and not np.any(np.isnan(d))
    order = sorted(CAND, key=lambda c: (-score[c], CAND[c][1]))
    el = [c for c in order if elig[c]]; sel = el[0] if el else order[0]; gain = bool(el and score[sel] > 0)
    L += ['', 'SELECTION (preregistered): score = mean A_new(candidate) - A_new(base), over 3 datasets x 3 k x 2 modes',
          'candidate | score (pp) | eligible (FGT <= 1, FGT <= base + 0.5, RAA(old) >= base - 1 in every cell)']
    L += [f'{c:11s} | {score[c]:+6.2f} | {elig[c]}' for c in order]
    L.append(f'SELECTED: {sel} ({CAND[sel]})' + ('' if gain else '   -- NO DEV GAIN: carried to test as best-scoring candidate'))
    json.dump(dict(selected=sel, spec=CAND[sel], score=score, eligible=elig, dev_gain=gain, cells=len(tasks)), open(outfile, 'w'), indent=1)
    open(os.path.join(devdir, 'DEV_READOUT.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))

def test_task(dataset, features, outdir, tid, selfile):
    sel = json.load(open(selfile))['selected']; C8.QUERY = Q_TEST; arms, nf = test_arms(sel)
    C8.ARMS, C8.NF_ARMS, C8.RNG_ARMS, C8.make, C8.make_nf = arms, nf, set(SPEC), make, make_nf
    x, y, n, conds, B = _load(features, dataset); shots, seed = SHOTS[tid // 3], SEEDS_TEST[tid % 3]; res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        LIVE.clear(); r = C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        _collect(res, r, dataset, shots, seed, o)
        F = int(np.random.default_rng([seed, o, 7703]).integers(1, n))
        LIVE.clear(); r = C8.run_newfault(x, y, B, order, shots, np.random.default_rng([seed, o, 7704]), n, F)
        _collect(res, r, dataset, shots, seed, o, prefix='NF:', F=F); print('test done', dataset, shots, seed, order, 'F', F, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'test-{dataset}-task-{tid}.json'), 'w'), indent=1)

def summary(outdir, selfile):
    S = json.load(open(selfile)); sel = S['selected']; arms, nf = test_arms(sel); rows = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith('test-') and f.endswith('.json'): rows += json.load(open(os.path.join(outdir, f)))
    key = lambda r: (r['seed'], r['o']); P = lambda ok: 'PASS' if ok else 'FAIL'; NA = 'n/a (gap < 1 pp)'
    L = ['STL RUN - HELD-OUT TEST (seeds 40-42, query windows 85-99; never read before). Frozen UniFreq-tiny, Condition-Module Bank.',
         f'Dev selection: {sel} {tuple(S["spec"])}, dev score {S["score"][sel]:+.2f} pp' + ('' if S['dev_gain'] else '  (NO DEV GAIN)'),
         'BA (%) on query windows scored in batches of 16; 18 runs per k. A_new = BA over the 3 named conditions. PL = pool',
         'pseudo-label accuracy (cluster labels -> after inference). gap closed = (arm - Source-only)/(Ref-LDA - Source-only).']
    cols = ('A_last', 'A_new', 'A_avg', 'BWT', 'FGT', 'ZS', 'ECE', 'stream_recurrence')
    dss = [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and not r['arm'].startswith('NF:')]
        g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == a and k in r], float)
        m = lambda s, a, k: float(np.mean(g(s, a, k))) if len(g(s, a, k)) else float('nan')
        def pair(s, a, b, k):
            X = {key(r): r[k] for r in R if r['shots'] == s and r['arm'] == a}; Yd = {key(r): r[k] for r in R if r['shots'] == s and r['arm'] == b}
            return np.array([X[q] - Yd[q] for q in X if q in Yd])
        def pl(s, a, k):
            D = [e[k] for r in R if r['shots'] == s and r['arm'] == a for e in r['diag']]; return 100 * float(np.mean(D)) if D else float('nan')
        L += ['', f'===== {ds.upper()}: tasks {len({(r["shots"], r["seed"]) for r in R})}/9 =====',
              'k | arm | labels | rec.labels | A_last | A_new | A_avg | BWT | FGT | ZS | ECE | recurrence BA | gap closed | RAA(old) | PL']
        for s in SHOTS:
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last')
            for a in arms:
                if not len(g(s, a, 'A_last')): continue
                gc = f'{100*(m(s,a,"A_last")-lo)/(hi-lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                L.append(f'{s:2d} | {TECH[a]:30s} | {m(s,a,"labels"):5.0f} | {m(s,a,"recurrence_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in cols) +
                         f' | {gc} | {m(s,a,"RAA_old"):5.1f} | {pl(s,a,"pl_cluster"):5.1f}->{pl(s,a,"pl_final"):5.1f}')
        L += ['', 'CHECKS: k | check | detail | verdict']
        for s in SHOTS:
            if not len(g(s, 'op_new', 'A_last')): continue
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last'); gap = hi - lo >= 1
            for h, b in (('S1', 'op_base'), ('S2', 'typiclust2')):
                dd = pair(s, 'op_new', b, 'A_last')
                L.append(f'{s:2d} | {h} Obj2 | {TECH["op_new"]} - {TECH[b]} {dd.mean():+.2f} pp, > 0 in {int((dd > 0).sum())}/{len(dd)} | '
                         + (P(dd.mean() > 0 and (dd > 0).sum() >= 12) if gap else NA))
            fb = m(s, 'op_new', 'A_last')
            L.append(f'{s:2d} | S3 Obj2 | {TECH["op_new"]} ' + (f'closes {100*(fb-lo)/(hi-lo):.0f}% of the gap' if gap else 'gap < 1 pp') +
                     f' ({m(s,"op_new","labels"):.0f} labels vs Ref-LDA {m(s,"lda_bank","labels"):.0f}) | ' + (P(100 * (fb - lo) / (hi - lo) >= 95) if gap else NA))
            fa, fd = m(s, 'op_new', 'FGT'), m(s, 'dr_new', 'FGT')
            L.append(f'{s:2d} | S4 Obj1 | FGT {TECH["op_new"]} {fa:.2f}, {TECH["dr_new"]} {fd:.2f} | {P(fa <= 1 and fd <= 1)}')
            rl = g(s, 'dr_new', 'recurrence_labels'); da = pair(s, 'dr_new', 'op_new', 'A_last').mean()
            L.append(f'{s:2d} | S5 Obj2 | {TECH["dr_new"]}: 0 recurrence labels in {int((rl == 0).sum())}/{len(rl)}; A_last {da:+.2f} vs operator | '
                     f'{P((rl == 0).sum() >= 16 and da >= -2)}')
            d1 = pair(s, 'pc_fs', 'lda_bank', 'A_last').mean(); fg, bw = m(s, 'pc_fs', 'FGT'), m(s, 'pc_fs', 'BWT')
            L.append(f'{s:2d} | S6 Obj1 | CMB-FS-PC - Ref-LDA {d1:+.2f} pp, FGT {fg:.2f}, BWT {bw:+.2f} | {P(d1 >= -0.5 and fg <= 1 and bw >= -1)}')
    L += ['', 'NEW-FAULT SCENARIO (Objective 3; novel fault F hidden until condition 3). k | arm | labels | fault queries | old A_last | old FGT |',
          '  novel recall | all-class BA (cond 3-4) | ECE | novel recall in recurrence | WAR % | FAR % | QP %']
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]
        if not R: continue
        L.append(f'--- {ds.upper()} ---'); g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == 'NF:' + a], float)
        m = lambda s, a, k: float(np.nanmean(g(s, a, k))) if len(g(s, a, k)) and not np.all(np.isnan(g(s, a, k))) else float('nan')
        for s in SHOTS:
            if not len(g(s, 'closed_pc', 'old_final_ba')): continue
            for a in nf:
                L.append(f'{s:2d} | {TECH[a]:16s} | {m(s,a,"labels"):5.0f} | {m(s,a,"fault_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in
                         ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'ECE_new_conditions', 'f_recall_recurrence', 'WAR', 'false_flag', 'QP')))
            a, ref = 'final_auto_open_new', 'closed_auto_new'
            ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= m(s, ref, 'old_forget') + 0.5
                  and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
            L.append(f'{s:2d} | S7 Obj3 | {TECH[a]}: recall {m(s,a,"f_recall"):.1f}%, {m(s,a,"fault_labels"):.1f} queries, old FGT {m(s,a,"old_forget"):.2f} '
                     f'(twin {m(s,ref,"old_forget"):.2f}), old A_last vs twin {m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
    L += ['', 'Limits: expert answers assumed correct; one recording per class and condition (MCC5, CWRU); CWRU may be in UniFreq',
          'pretraining; 18 paired runs share data (no t-intervals); dev and test use disjoint seeds and disjoint query windows.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'dev': dev_task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif mode == 'select': select(sys.argv[2], sys.argv[3])
    elif mode == 'test': test_task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6])
    elif mode == 'summary': summary(sys.argv[2], sys.argv[3])
    elif mode == 'selftest':
        import shutil, time
        for p in ('/tmp/c11_dev', '/tmp/c11_test'): shutil.rmtree(p, ignore_errors=True)
        r = np.random.default_rng(3); n, D = 14, 256; cls = r.normal(size=(n, D)) * 0.9; X, Y, Dm = [], [], []
        for c in range(6):
            shift = r.normal(size=D) * 1.2; rot = r.normal(size=(n, D)) * 0.5
            for k in range(n): X.append(cls[k] + shift + rot[k] + 3.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c11.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda11 as M; M.ORDERS = 1; t0 = time.time()
        for ds in M.DEV_DS:
            for grp in (0, 1): M.dev_task(ds, '/tmp/c11.npz', '/tmp/c11_dev', 0, grp)
        print('dev seconds', time.time() - t0); M.select('/tmp/c11_dev', '/tmp/c11_sel.json'); t0 = time.time()
        M.test_task('pu', '/tmp/c11.npz', '/tmp/c11_test', 0, '/tmp/c11_sel.json'); print('test seconds', time.time() - t0)
        M.summary('/tmp/c11_test', '/tmp/c11_sel.json')
