"""CMB-R REFINEMENT STUDY: weakness-driven refinements of the Condition-Module Bank, dev -> selection -> held-out test.

PREREGISTERED (2026-11-18, after the paper's held-out results and before any run of this file). Shared code (cttda2-11,
mcc5_study, gcm_core) is unchanged; this file only patches module constants per run and adds two runner variants and one
baseline. Nothing here was tuned on the held-out test split (seeds 40-42, query windows 85-99).

WEAKNESSES READ OFF THE REPORTED RESULTS (UniFreq-base unless noted; A_last in %, k = 5 / 10 / 20)
 W1 Autonomy cost on PU. CMB-AL-Drift-PC trails CMB-AL-Op-PC by 3.0 / 1.0 / 1.9 pp on PU (94.21 / 96.52 / 96.18 vs 97.24 /
    97.53 / 98.10) and is non-monotone in k; on MCC5 the cost is 0.2-0.8 pp. The detector (z > 5 at two checks) fires on mild
    PU shifts; the onset estimate (detection time - W) decides what the naming pool contains. -> candidate family DET.
 W2 Weak separation. With UniFreq-small / -tiny the label-light modes lose 2.5-5.4 pp on PU (CMB-AL-Op 97.5 -> 95.0 -> 92.5)
    while Ref-LDA loses < 0.9 pp, and new-fault recall falls 98.7 -> 89.6 -> 83.5%; constants (router temperature, radius) were
    set on base features and never retuned. -> families TAU (router temperature), RAD (radius rule), RP (representation).
 W3 Label-information limit. The operator mode trails Ref-LDA by 1.6-2.6 pp because 7-13% of the naming-pool windows (87-93%
    pseudo-label accuracy) inherit a wrong cluster label; hard-label inference changes (LS, STL) did not help, one extra
    query per class gives ~1 pp. -> family RP (a richer frozen representation is the only lever not yet tried) and the add-on
    ADQ (spend a fraction of one extra query per class on the most ambiguous pool windows, with a random-query control).
 W4 Open-set margin. On MCC5 the open-set CMB trails the oracle by 3.1 pp all-class BA (92.89 vs 95.99) and 2.2 pp recall;
    on PU WAR is 13%. The novelty radius is a heuristic (median + 3 x 1.4826 MAD). -> family RAD (split-conformal radius).
 W5 Reviewer exposure. A single global classifier on random features (RanPAC, NeurIPS 2023) trained on all labelled windows is
    the obvious simple alternative to condition modules; it was never run. -> baseline RANPAC (labels = Ref-LDA labels).

CANDIDATES (each a patch of one constant or one transformation; all constants below are fixed before any run)
 base   CMB-PC as published.
 rp     RP    frozen random-feature expansion: z -> unit([z, relu(R z)/||relu(R z)||]), R ~ N(0, 1/D) with 256 columns,
               fixed seed (RanPAC-style; no training, applied to every window before the bank).
 tau8, tau32  TAU  router temperature 8 or 32 (published: 16).
 det8c3, det8 DET  drift threshold z > 8 at 3 consecutive checks, or z > 8 at 2 (published: z > 5 at 2).
 cf01, cf05   RAD  split-conformal radius: the ceil((n+1)(1-a))/n empirical quantile of the owned-window distances, a = 0.01 or
               0.05 (published: median + 3 x 1.4826 MAD).
 adq    ADQ   add-on, not part of selection: CMB-AL-Op with n//2 extra queries on the pool windows of smallest posterior margin
               (farthest-first among the 3 x n//2 smallest), against CMB-AL-Op with n//2 extra RANDOM pool windows (same labels).
STAGES  DEV1 (seeds 30-32, query windows 70-84; PU, MCC5, MCC5-order, PU-small, PU-tiny; k in {5,10,20}; 6 orders): every
 candidate alone. SELECT1: per family, the best eligible candidate with score >= +0.3 pp; combo = union of family winners.
 DEV2: combo. SELECT2: the best of {combo, winners alone} by score; ties within 0.1 pp -> fewer families; none -> base.
 TEST (seeds 40-42, query windows 85-99; PU, CWRU, MCC5, MCC5-order; main + new-fault): base and the selected R, paired.
SCORE (main) = mean over dataset x k of the mean of dA_last(Op) and dA_last(Drift) against base. ELIGIBLE: in every cell
 FGT <= 1 pp and <= base + 0.5 pp; and per-dataset mean dA_last >= -0.5 pp in both modes. RAD candidates are scored on the
 new-fault scenario instead (dBA of OSR-Drift on conditions 3-4) and must keep old FGT <= base + 0.5 and false flags <= base + 2.
HYPOTHESES (test, per dataset and k; gap = Ref-LDA - Source-only, gap checks n/a below 1 pp)
 R1 Obj2  R-Op - B-Op: mean >= +0.5 pp and > 0 in >= 12/18 runs.        R2 Obj2  R-Drift - B-Drift: same.
 R3 Obj1  FGT(R-Op), FGT(R-Drift) <= 1 pp and <= base + 0.5.
 R4 Obj3  OSR-Drift: all-class BA (cond 3-4) R - B >= +0.5 pp, recall R >= B - 1, old FGT <= B + 0.5.
 R5       ADQ: Op-adq - Op-rnd > 0 in >= 12/18 runs (same labels).
 R6       RANPAC-style global classifier with Ref-LDA labels vs CMB-AL-Op with 32-55% of those labels (reported, no threshold).
Reported as measured; no post-hoc changes of thresholds, constants or arms.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
import cttda2 as C2
import cttda6 as R6
import cttda8 as C8
import cttda11 as C11
import cttda5 as V1
from cttda2 import LDAModule, SHOTS, ORDERS, LENGTH
from cttda4 import Runner
from mcc5_study import blocks

SEEDS_DEV, SEEDS_TEST = (30, 31, 32), (40, 41, 42)
Q_DEV, Q_TEST = (70, 85), (85, 100)
T0, Z0, P0, ROBUST0 = C2.T, R6.Z_SHIFT, R6.PERSIST, R6._robust
RP_DIM, RP_SEED, THRESH, TIE = 256, 2026, 0.3, 0.1
CFGS = {'base': {}, 'rp': {'rp': RP_DIM}, 'tau8': {'tau': 8.0}, 'tau32': {'tau': 32.0},
        'det8c3': {'z': 8.0, 'persist': 3}, 'det8': {'z': 8.0}, 'cf01': {'alpha': 0.01}, 'cf05': {'alpha': 0.05}, 'adq': {}}
CFG_ORDER = list(CFGS)
FAM = {'rp': ['rp'], 'tau': ['tau8', 'tau32'], 'det': ['det8c3', 'det8'], 'rad': ['cf01', 'cf05']}
FAM_OF = {c: f for f, cs in FAM.items() for c in cs}
DEV_DS = ('pu', 'mcc5', 'mcc5order', 'pu_small', 'pu_tiny')
NF_ARMS_DEV = ('closed_auto', 'final_auto_open')

def conformal(alpha):
    def f(d):
        d = np.asarray(d, float); n = len(d); return float(np.quantile(d, min(1.0, (1 - alpha) * (1 + 1.0 / n)), method='higher'))
    return f

def apply(cfg):
    """Patch the shared constants for one configuration (always starts from the published values)."""
    C2.T, R6.Z_SHIFT, R6.PERSIST, R6._robust = cfg.get('tau', T0), cfg.get('z', Z0), cfg.get('persist', P0), ROBUST0
    if 'alpha' in cfg: R6._robust = conformal(cfg['alpha'])

def rp_map(x, m=RP_DIM, seed=RP_SEED):
    D = x.shape[1]; R = np.random.default_rng(seed).normal(size=(D, m)) / np.sqrt(D)
    h = np.maximum(x @ R, 0.0); h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
    return G.unit(np.hstack([x, h]))

def _load(features, dataset, cfg):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    if cfg.get('rp'): x = rp_map(x, cfg['rp'])
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    return x, y, n, conds, blocks(y, d, conds, n)

# ---------------- runner with optional extra (ambiguity-targeted / random) queries ----------------
class R12(C8.FinalRunner8):
    def __init__(self, name, n, shots, extra='none'):
        super().__init__(name, n, shots, cpc=2, AC=False, PC=True); self.extra, self.diag = extra, []
        self._rng = np.random.default_rng([{'final': 1, 'final_auto': 2}[name], shots, n, 1212])   # own stream: pairs B and R passes
    def step(self, x, ytrue, rng=None): return super().step(x, ytrue, self._rng)
    def name_pool(self, X, Y, rng):
        before = self.namings; n = self.n; anc = self.anchored()
        ref = anc[int(np.argmax([m.loglik(X).mean() for m in anc]))]
        base = ref.g.means + (X.mean(0) - ref.g.means.mean(0)); nc = min(self.cpc * n, len(X) // 2)
        if nc < 2: return
        a = V1.kmeans(X, nc, rng); groups = [np.flatnonzero(a == c) for c in np.unique(a)]
        post = G.softmax(G.Gaussian(base, ref.g.cov).class_scores(X)); yp = np.empty(len(X), int); qi, ql = [], []
        for idx in groups:
            q = C8.typical(X, idx); yp[idx] = Y[q]; qi.append(q); ql.append(int(Y[q])); self.extra_labels += 1
            self.confirm_total += 1; self.confirm_hits += int(post[idx].mean(0).argmax() == Y[q])
        pl0 = float((yp == Y).mean()); named = np.bincount(ql, minlength=n) > 0
        g, _ = G.fit_gaussian(X, G.onehot(yp, n)); means = base.copy(); means[named] = g.means[named]
        cov = G.ledoit_wolf(np.array(self.res))[0] if len(self.res) >= 2 else g.cov; ne = 0
        if self.extra != 'none':
            E = max(1, n // 2); taken = set(int(i) for i in qi); free = [i for i in range(len(X)) if i not in taken]
            if self.extra == 'margin':
                P = G.softmax(G.Gaussian(means, cov).class_scores(X)); s = np.sort(P, 1); marg = (s[:, -1] - s[:, -2])
                pool = [i for i in np.argsort(marg) if int(i) not in taken][:3 * E]; pick = [int(pool[0])]
                while len(pick) < min(E, len(pool)):
                    d = np.min(((X[pool][:, None] - X[pick][None]) ** 2).sum(-1), 1)
                    for p in pick: d[pool.index(p)] = -1.0
                    pick.append(int(pool[int(d.argmax())]))
            else:
                pick = [int(i) for i in np.random.default_rng([self.namings, len(X), 17]).choice(free, min(E, len(free)), replace=False)]
            for i in pick: yp[i] = Y[i]; qi.append(i); ql.append(int(Y[i])); self.extra_labels += 1
            ne = len(pick); named = np.bincount(ql, minlength=n) > 0
            g, _ = G.fit_gaussian(X, G.onehot(yp, n)); means = base.copy(); means[named] = g.means[named]
        self.last_q = np.array(ql); emc = self._em_classes(ref, named); r = G.onehot(yp, n)
        m = LDAModule(means, gauss_ref=G.Gaussian(means, cov), q=ref.radius()); m.anchored = True; m.own_d = []
        self.bank.mods = anc + [m]; self.bank.buffer = []; self.namings += 1
        keep = (r.max(1) >= C8.CONF_RES) & emc[r.argmax(1)]
        if keep.any(): self._add_res(X[keep], r.argmax(1)[keep], means)
        self._refresh_cov()
        lag = float(self.t - self.det.onset) if getattr(self.det, 'onset', None) is not None else float('nan')
        self.diag.append(dict(pool=int(len(X)), pl_cluster=pl0, pl_final=float((yp == Y).mean()), lag=lag, extra=ne))
        if self.namings != before: self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []

# ---------------- RanPAC-style global classifier (single ridge head on random ReLU features, no condition routing) ----------------
class GlobalRidge:
    """Simplified RanPAC (McDonnell et al., NeurIPS 2023): frozen random ReLU features + one ridge head on the cumulative labelled
    windows of all conditions; ridge parameter by leave-one-out on the labelled windows; no routing, no per-condition statistics."""
    def __init__(self, n, M=1000):
        self.n, self.M, self.X, self.Y, self.nl, self.R, self.name = n, M, [], [], 0, None, 'ranpac'
    @property
    def labels(self): return self.nl
    def _phi(self, x): return np.maximum(x @ self.R, 0.0)
    def commission(self, j, xs, ys, gs=None, xpool_true=None, rng=None):
        if self.R is None: self.R = np.random.default_rng(RP_SEED + 1).normal(size=(xs.shape[1], self.M)) / np.sqrt(xs.shape[1])
        self.X += list(xs); self.Y += list(ys); self.nl += len(ys)
        P = self._phi(np.array(self.X)); Yo = np.eye(self.n)[np.array(self.Y)]; self.mu, self.ym = P.mean(0), Yo.mean(0)
        Pc, Yc = P - self.mu, Yo - self.ym; U, s, Vt = np.linalg.svd(Pc, full_matrices=False); UY = U.T @ Yc; best = None
        for lam in s[0] ** 2 * np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]):
            f = s ** 2 / (s ** 2 + lam); H = (U ** 2) @ f; Yh = U @ (f[:, None] * UY); loo = (((Yc - Yh) / (1 - H)[:, None]) ** 2).mean()
            if best is None or loo < best[0]: best = (loo, lam)
        lam = best[1]; self.W = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UY)
    def predict(self, x): return G.softmax(8.0 * ((self._phi(x) - self.mu) @ self.W + self.ym)), None
    def step(self, x, ytrue, adapt=True): return self.predict(x)[0].argmax(1)

SPEC12 = {'op': ('final', 'none'), 'dr': ('final_auto', 'none'), 'op_adq': ('final', 'margin'), 'op_rnd': ('final', 'random')}
LIVE = []
def make(a, n, shots):
    if a in SPEC12:
        nm, ex = SPEC12[a]; r = R12(nm, n, shots, ex); r.arm_name = a; LIVE.append(r); return r
    if a == 'ranpac': return GlobalRidge(n)
    return Runner(a, n, shots)
def make_nf(a, n, shots, F):
    r = C11.OpenSTL(a, n, shots, F, 'base', 0.0, 10); r.arm_name = 'NF:' + a; LIVE.append(r); return r

TECH = dict(op='CMB-AL-Op-PC', dr='CMB-AL-Drift-PC', op_adq='CMB-AL-Op-PC +ambiguity queries', op_rnd='CMB-AL-Op-PC +random queries (control)',
            lda_bank='Ref-LDA', first_only='Source-only', lda_1shot='Rand-1shot', typiclust2='TypiClust-2q', ranpac='RanPAC-style global (Ref labels)',
            closed_auto='Closed-Drift-PC', final_auto_open='OSR-Drift-PC', oracle_new='Oracle-OSR-PC')

def arms_for(cfgname, stage):
    if stage == 'dev':
        if cfgname == 'adq': return ['op', 'op_adq', 'op_rnd'], ()
        a = ['op', 'dr'] + (['lda_bank', 'first_only'] if cfgname == 'base' else [])
        return a, (NF_ARMS_DEV if cfgname in ('base', 'cf01', 'cf05', 'combo') else ())
    if stage == 'testB': return ['op', 'dr', 'lda_bank', 'first_only', 'lda_1shot', 'typiclust2', 'ranpac'], ('closed_auto', 'final_auto_open', 'oracle_new')
    return ['op', 'dr', 'op_adq', 'op_rnd', 'lda_bank', 'first_only'], ('closed_auto', 'final_auto_open', 'oracle_new')

def _collect(res, r, dataset, shots, seed, o, cfgname, prefix='', **extra):
    dg = {rr.arm_name: rr for rr in LIVE}
    for a, v in r.items():
        v = dict(v); rr = dg.get(prefix + a)
        if 'Amat' in v: v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
        v['diag'] = getattr(rr, 'diag', []) if rr is not None else []
        v['det_events'] = float(getattr(getattr(rr, 'det', None), 'events', np.nan)) if rr is not None else float('nan')
        res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm=prefix + a, cfg=cfgname, **extra, **v))

def run_cfg(dataset, features, cfgname, cfg, stage, seeds, qwin, tid, with_nf, res, tag=''):
    apply(cfg); C8.QUERY = qwin; arms, nf = arms_for(tag or cfgname, stage)
    C8.ARMS, C8.NF_ARMS, C8.RNG_ARMS, C8.make, C8.make_nf = arms, nf, {a for a in arms if a in SPEC12}, make, make_nf
    x, y, n, conds, B = _load(features, dataset, cfg); shots, seed = SHOTS[tid // 3], seeds[tid % 3]
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        LIVE.clear(); r = C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        _collect(res, r, dataset, shots, seed, o, cfgname)
        if nf and with_nf:
            F = int(np.random.default_rng([seed, o, 7703]).integers(1, n)); LIVE.clear()
            r = C8.run_newfault(x, y, B, order, shots, np.random.default_rng([seed, o, 7704]), n, F)
            _collect(res, r, dataset, shots, seed, o, cfgname, prefix='NF:', F=F)
        print('done', dataset, cfgname, shots, seed, order, flush=True)
    apply({})

def dev_task(dataset, features, outdir, tid, cfgname, selfile=None):
    cfg = CFGS.get(cfgname) if cfgname != 'combo' else json.load(open(selfile))['combo']; res = []
    run_cfg(dataset, features, cfgname, cfg, 'dev', SEEDS_DEV, Q_DEV, tid, True, res)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'dev-{cfgname}-{dataset}-task-{tid}.json'), 'w'))

def _rows(d):
    rows = []
    for f in sorted(os.listdir(d)):
        if f.startswith('dev-') and f.endswith('.json'): rows += json.load(open(os.path.join(d, f)))
    return rows

def _mean(rows, cfg, ds, s, arm, k):
    v = [r[k] for r in rows if r['cfg'] == cfg and r['dataset'] == ds and r['shots'] == s and r['arm'] == arm and k in r and r[k] == r[k]]
    return float(np.mean(v)) if v else float('nan')

def _score(rows, cfg, nf):
    """Return (score, eligible, per-dataset detail) of one candidate against base."""
    d, ok, det = [], True, {}
    for ds in DEV_DS:
        dd = {'op': [], 'dr': []}
        for s in SHOTS:
            for arm in ('op', 'dr'):
                a, b = _mean(rows, cfg, ds, s, arm, 'A_last'), _mean(rows, 'base', ds, s, arm, 'A_last'); dd[arm].append(a - b)
                fa, fb = _mean(rows, cfg, ds, s, arm, 'FGT'), _mean(rows, 'base', ds, s, arm, 'FGT'); ok &= bool(fa <= 1 and fa <= fb + 0.5)
        ok &= bool(np.nanmean(dd['op']) >= -0.5 and np.nanmean(dd['dr']) >= -0.5); det[ds] = (float(np.nanmean(dd['op'])), float(np.nanmean(dd['dr'])))
        d += [(a + b) / 2 for a, b in zip(dd['op'], dd['dr'])]
    sc = float(np.nanmean(d))
    if nf:
        e = []
        for ds in DEV_DS[:3]:
            for s in SHOTS:
                m = lambda c, k: _mean(rows, c, ds, s, 'NF:final_auto_open', k)
                e.append(m(cfg, 'all_ba_new_conditions') - m('base', 'all_ba_new_conditions'))
                ok &= bool(m(cfg, 'old_forget') <= m('base', 'old_forget') + 0.5 and m(cfg, 'false_flag') <= m('base', 'false_flag') + 2)
        sc = float(np.nanmean(e)) if not np.all(np.isnan(e)) else float('-inf')
    return (sc if not np.isnan(sc) else float('-inf')), bool(ok), det

def select1(devdir, outfile):
    rows = _rows(devdir); L = ['DEV1 (seeds 30-32, query windows 70-84): every candidate alone; A_last in %, mean over 6 orders x 3 seeds.', '']
    L += ['WEAKNESS DIAGNOSTICS of the published model (base, autonomous mode): k | namings per run (3 expected) | detector events | pool pseudo-label acc. | onset lag']
    for ds in DEV_DS:
        for s in SHOTS:
            D = [e for r in rows if r['cfg'] == 'base' and r['dataset'] == ds and r['shots'] == s and r['arm'] == 'dr' for e in r['diag']]
            nm = _mean(rows, 'base', ds, s, 'dr', 'namings'); ev = _mean(rows, 'base', ds, s, 'dr', 'det_events')
            L.append(f'  {ds:10s} k={s:2d} | namings {nm:4.2f} | events {ev:4.2f} | PL {100*np.mean([e["pl_cluster"] for e in D]) if D else float("nan"):5.1f}% | '
                     f'lag {np.nanmean([e["lag"] for e in D]) if D else float("nan"):6.0f} | Op {_mean(rows,"base",ds,s,"op","A_last"):6.2f} Drift {_mean(rows,"base",ds,s,"dr","A_last"):6.2f} '
                     f'Ref {_mean(rows,"base",ds,s,"lda_bank","A_last"):6.2f}')
    L += ['', 'CANDIDATES: score (pp) | eligible | per-dataset mean dA_last (Op/Drift)']; sc, el = {}, {}
    for c in FAM_OF:
        sc[c], el[c], det = _score(rows, c, FAM_OF[c] == 'rad')
        L.append(f'  {c:7s} [{FAM_OF[c]:3s}] {sc[c]:+6.2f} | {el[c]} | ' + '  '.join(f'{ds}:{a:+.1f}/{b:+.1f}' for ds, (a, b) in det.items()))
    win = {}
    for f, cs in FAM.items():
        e = sorted([c for c in cs if el[c] and sc[c] >= THRESH], key=lambda c: -sc[c])
        if e: win[f] = e[0]
    combo = {}
    for c in win.values(): combo.update(CFGS[c])
    L += ['', f'FAMILY WINNERS: {win or "none (no eligible candidate with score >= +0.3 pp)"}', f'COMBO: {combo}']
    json.dump(dict(winners=win, combo=combo, score=sc, eligible=el), open(outfile, 'w'), indent=1); open(os.path.join(devdir, 'DEV1_READOUT.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))

def select2(devdir, sel1, outfile):
    rows = _rows(devdir); S = json.load(open(sel1)); win = S['winners']; L = ['DEV2: combo against winners alone.']
    if not win:
        out = dict(name='base', cfg={}, dev_gain=False); L.append('No winner: R = base (no dev gain); the test still runs the published model against itself plus the add-ons.')
    else:
        cand = {'combo': ('combo', len(win), None)}; cand.update({c: (c, 1, None) for c in win.values()}); res = {}
        for c in cand:
            nf = any(FAM_OF[w] == 'rad' for w in win.values()) if c == 'combo' else FAM_OF[c] == 'rad'
            sc, el, det = _score(rows, c, nf); res[c] = (sc, el)
            L.append(f'  {c:7s} score {sc:+6.2f} | eligible {el}')
        ok = [c for c in cand if res[c][1]]
        if not ok: out = dict(name='base', cfg={}, dev_gain=False); L.append('Nothing eligible: R = base.')
        else:
            best = max(res[c][0] for c in ok); near = [c for c in ok if res[c][0] >= best - TIE]; near.sort(key=lambda c: cand[c][1])
            ch = near[0]; cfg = S['combo'] if ch == 'combo' else CFGS[ch]; out = dict(name=ch, cfg=cfg, dev_gain=bool(best > 0)); L.append(f'SELECTED: {ch} {cfg}')
    json.dump(out, open(outfile, 'w'), indent=1); open(os.path.join(devdir, 'DEV2_READOUT.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))

def test_task(dataset, features, outdir, tid, selfile):
    S = json.load(open(selfile)); res = []
    run_cfg(dataset, features, 'B', {}, 'testB', SEEDS_TEST, Q_TEST, tid, True, res, tag='B')
    run_cfg(dataset, features, 'R', S['cfg'], 'testR', SEEDS_TEST, Q_TEST, tid, True, res, tag='R')
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'test-{dataset}-task-{tid}.json'), 'w'))

def summary(outdir, selfile):
    S = json.load(open(selfile)); rows = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith('test-') and f.endswith('.json'): rows += json.load(open(os.path.join(outdir, f)))
    P = lambda ok: 'PASS' if ok else 'FAIL'; key = lambda r: (r['seed'], r['o'])
    L = ['CMB-R REFINEMENT - HELD-OUT TEST (seeds 40-42, query windows 85-99). B = published CMB-PC, R = selected refinement.',
         f'Selected on dev: {S["name"]} {S["cfg"]}' + ('' if S['dev_gain'] else '   (NO DEV GAIN)'), 'A_last, A_new in %, FGT in pp; 18 runs per k; gap closed = (arm - Source-only)/(Ref-LDA - Source-only) within the same pass.']
    for ds in [d for d in ('pu', 'cwru', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds and not r['arm'].startswith('NF:')]
        g = lambda s, c, a, k: np.array([r[k] for r in R if r['shots'] == s and r['cfg'] == c and r['arm'] == a and k in r], float)
        m = lambda s, c, a, k: float(np.mean(g(s, c, a, k))) if len(g(s, c, a, k)) else float('nan')
        def pair(s, c1, a1, c2, a2, k):
            X = {key(r): r[k] for r in R if r['shots'] == s and r['cfg'] == c1 and r['arm'] == a1}; Y = {key(r): r[k] for r in R if r['shots'] == s and r['cfg'] == c2 and r['arm'] == a2}
            return np.array([X[q] - Y[q] for q in X if q in Y])
        L += ['', f'===== {ds.upper()} =====', 'k | pass:arm | labels | A_last | A_new | FGT | ECE | gap closed']
        for s in SHOTS:
            for c in ('B', 'R'):
                lo, hi = m(s, c, 'first_only', 'A_last'), m(s, c, 'lda_bank', 'A_last')
                for a in ('op', 'dr', 'op_adq', 'op_rnd', 'lda_bank', 'lda_1shot', 'typiclust2', 'ranpac', 'first_only'):
                    if not len(g(s, c, a, 'A_last')): continue
                    gc = f'{100*(m(s,c,a,"A_last")-lo)/(hi-lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                    L.append(f'{s:2d} | {c}:{TECH[a]:36s} | {m(s,c,a,"labels"):6.0f} | {m(s,c,a,"A_last"):6.2f} | {m(s,c,a,"A_new"):6.2f} | {m(s,c,a,"FGT"):5.2f} | {m(s,c,a,"ECE"):5.2f} | {gc}')
        L += ['', 'CHECKS: k | check | detail | verdict']
        for s in SHOTS:
            gap = m(s, 'B', 'lda_bank', 'A_last') - m(s, 'B', 'first_only', 'A_last') >= 1
            for h, a in (('R1', 'op'), ('R2', 'dr')):
                dd = pair(s, 'R', a, 'B', a, 'A_last')
                if len(dd): L.append(f'{s:2d} | {h} | {TECH[a]} R - B {dd.mean():+.2f} pp, > 0 in {int((dd > 0).sum())}/{len(dd)} | ' + (P(dd.mean() >= 0.5 and (dd > 0).sum() >= 12) if gap else 'n/a (gap < 1 pp)'))
            fo, fd = m(s, 'R', 'op', 'FGT'), m(s, 'R', 'dr', 'FGT'); bo, bd = m(s, 'B', 'op', 'FGT'), m(s, 'B', 'dr', 'FGT')
            L.append(f'{s:2d} | R3 | FGT R: Op {fo:.2f} Drift {fd:.2f}; B: Op {bo:.2f} Drift {bd:.2f} | {P(fo <= 1 and fd <= 1 and fo <= bo + 0.5 and fd <= bd + 0.5)}')
            if len(g(s, 'R', 'op_adq', 'A_last')):
                dd = pair(s, 'R', 'op_adq', 'R', 'op_rnd', 'A_last'); lb = m(s, 'R', 'op_adq', 'labels') - m(s, 'R', 'op', 'labels')
                L.append(f'{s:2d} | R5 | ambiguity - random extra queries {dd.mean():+.2f} pp, > 0 in {int((dd > 0).sum())}/{len(dd)} ({lb:.0f} extra labels) | {P(dd.mean() > 0 and (dd > 0).sum() >= 12)}')
            if len(g(s, 'B', 'ranpac', 'A_last')):
                L.append(f'{s:2d} | R6 | RanPAC-style {m(s,"B","ranpac","A_last"):.2f} ({m(s,"B","ranpac","labels"):.0f} labels) vs CMB-AL-Op {m(s,"B","op","A_last"):.2f} ({m(s,"B","op","labels"):.0f}) vs Ref-LDA {m(s,"B","lda_bank","A_last"):.2f} | reported')
    PAPER = {('pu', 'op'): (97.24, 97.53, 98.10), ('pu', 'dr'): (94.21, 96.52, 96.18), ('mcc5', 'op'): (93.29, 93.70, 94.04),
             ('mcc5', 'dr'): (93.12, 93.76, 93.28), ('mcc5order', 'op'): (94.67, 94.57, 95.03), ('mcc5order', 'dr'): (94.15, 94.80, 94.78)}
    L += ['', 'REPRODUCTION CHECK (pass B vs the published Table II; own random streams, so small differences are expected): dataset | arm | k=5/10/20 here | published']
    for (ds, a), pv in PAPER.items():
        v = [float(np.mean([r['A_last'] for r in rows if r['dataset'] == ds and r['shots'] == s and r['cfg'] == 'B' and r['arm'] == a] or [np.nan])) for s in SHOTS]
        if not np.all(np.isnan(v)): L.append(f'  {ds:10s} {TECH[a]:18s} ' + ' / '.join(f'{u:6.2f}' for u in v) + '  |  ' + ' / '.join(f'{u:6.2f}' for u in pv))
    L += ['', 'NEW-FAULT SCENARIO (k | pass:arm | fault queries | old A_last | old FGT | recall | all-class BA cond 3-4 | WAR | false flags)']
    for ds in [d for d in ('pu', 'cwru', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]
        if not R: continue
        L.append(f'--- {ds.upper()} ---'); g = lambda s, c, a, k: np.array([r[k] for r in R if r['shots'] == s and r['cfg'] == c and r['arm'] == 'NF:' + a], float)
        m = lambda s, c, a, k: float(np.nanmean(g(s, c, a, k))) if len(g(s, c, a, k)) else float('nan')
        for s in SHOTS:
            for c in ('B', 'R'):
                for a in ('closed_auto', 'final_auto_open', 'oracle_new'):
                    L.append(f'{s:2d} | {c}:{TECH[a]:16s} | {m(s,c,a,"fault_labels"):4.1f} | ' + ' | '.join(f'{m(s,c,a,k):6.2f}' for k in ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'WAR', 'false_flag')))
            a = 'final_auto_open'; ok = (m(s, 'R', a, 'all_ba_new_conditions') - m(s, 'B', a, 'all_ba_new_conditions') >= 0.5 and m(s, 'R', a, 'f_recall') >= m(s, 'B', a, 'f_recall') - 1
                                          and m(s, 'R', a, 'old_forget') <= m(s, 'B', a, 'old_forget') + 0.5)
            L.append(f'{s:2d} | R4 | OSR-Drift BA {m(s,"R",a,"all_ba_new_conditions")-m(s,"B",a,"all_ba_new_conditions"):+.2f} pp, recall {m(s,"R",a,"f_recall")-m(s,"B",a,"f_recall"):+.1f} | {P(ok)}')
    L += ['', 'Limits: expert answers assumed correct; one recording per class and condition (MCC5, CWRU); 18 paired runs share data; RanPAC-style baseline is a simplified',
          'single-head version (no first-session adaptation); the test split was not used for any selection.']
    open(os.path.join(outdir, 'READOUT.txt'), 'w').write('\n'.join(L)); print('\n'.join(L))

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'dev': dev_task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7] if len(sys.argv) > 7 else None)
    elif mode == 'select1': select1(sys.argv[2], sys.argv[3])
    elif mode == 'select2': select2(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == 'test': test_task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6])
    elif mode == 'summary': summary(sys.argv[2], sys.argv[3])
    elif mode == 'selftest':
        import shutil, time
        for p in ('/tmp/c12_dev', '/tmp/c12_test'): shutil.rmtree(p, ignore_errors=True)
        r = np.random.default_rng(3); n, D = 14, 256; cls = r.normal(size=(n, D)) * 0.9; X, Y, Dm = [], [], []
        for c in range(6):
            shift = r.normal(size=D) * 1.2; rot = r.normal(size=(n, D)) * 0.5
            for k in range(n): X.append(cls[k] + shift + rot[k] + 3.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c12.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda12 as M; M.ORDERS = 1
        for cfg in M.CFG_ORDER:
            t0 = time.time()
            for ds in ('pu', 'pu_small'): M.dev_task(ds, '/tmp/c12.npz', '/tmp/c12_dev', 0, cfg)
            print('dev', cfg, 'seconds', round(time.time() - t0, 1), flush=True)
        M.DEV_DS = ('pu', 'pu_small')
        M.select1('/tmp/c12_dev', '/tmp/c12_sel1.json')
        S = json.load(open('/tmp/c12_sel1.json')); S['combo'] = S['combo'] or {'tau': 32.0, 'rp': 256}; json.dump(S, open('/tmp/c12_sel1.json', 'w'))
        for ds in ('pu', 'pu_small'): M.dev_task(ds, '/tmp/c12.npz', '/tmp/c12_dev', 0, 'combo', '/tmp/c12_sel1.json')
        M.select2('/tmp/c12_dev', '/tmp/c12_sel1.json', '/tmp/c12_sel2.json')
        sel = json.load(open('/tmp/c12_sel2.json')); sel['cfg'] = sel['cfg'] or {'rp': 256}; json.dump(sel, open('/tmp/c12_sel2.json', 'w'))
        t0 = time.time(); M.test_task('pu', '/tmp/c12.npz', '/tmp/c12_test', 0, '/tmp/c12_sel2.json'); print('test seconds', round(time.time() - t0, 1))
        M.summary('/tmp/c12_test', '/tmp/c12_sel2.json')
