"""FX-PLUS: improved Condition-Module Bank (CMB+) for continual test-time domain adaptation (CTTDA) on frozen UniFreq-tiny
features. PU, CWRU, MCC5 and MCC5-order in one submission, main scenario and new-fault scenario.

PREREGISTERED (2026-11-13, after the final experiment FX (run finalexp.lF6NrA), before any run of this file). All constants
are fixed here and not tuned on target data. To keep the confirmatory result independent of the FX results that motivated
the changes, this run uses FRESH SEEDS (10, 11, 12) and therefore fresh condition orders and new-fault classes; the FX models
are re-run on the same fresh seeds as comparators. Protocol otherwise identical to FX (blocks, k in {5,10,20}, 6 orders,
recurrence phase, new-fault scenario, labels counted per expert answer).

TARGETS. Primary: Objective 1 (few-shot, forgetting-free continual adaptation) and Objective 2 (label-efficient online
adaptation). Secondary: Objective 3 (open set, new-fault scenario).

CANDIDATE CHANGES (each targets a measured FX shortfall). Before any real-data run, all four were tested on three hard
synthetic settings (3 orders each; contribution = full model minus leave-one-out): AC +11.8 / +3.0 / +10.2 pp and PC +2.1 /
+0.1 / +3.7 pp improved accuracy in every setting (PC also raised router assignment accuracy from 66-68% to 89-100% and cut
forgetting); BR -1.6 / +0.1 / -0.4 pp and SSEM (with ownership filter) -3.0 / +0.1 / +0.8 pp did not. The model CMB+ is
therefore PC + AC; BR and SSEM are run as add-on arms only and do not enter any hypothesis.
 BR  Batch-level routing. FX routed every window alone; at k = 5 the label-light modes sent only 64-80% of old-condition
     windows to their own module (router assignment accuracy, RAA) and forgot 1.4-3.1 pp. BR averages module
     log-likelihoods over the current batch of 16 windows (the stream batch size; test-time adaptation methods assume
     batches too) and applies one module weight vector to the batch; classification stays per window. Query sets are
     scored in random batches of 16 windows of one condition for EVERY arm (no effect on per-window arms).
 PC  Pooled within-class covariance. With k = 5 each module estimated a 256-D covariance from 70 (PU) to 115 (MCC5)
     windows. PC pools class-centred residuals of all labelled support windows and all confidently named windows (max
     responsibility >= 0.9) seen so far, shrinks with Ledoit-Wolf, and gives every labelled/named module this covariance;
     class means stay per condition and are never changed by PC. Novelty radii and drift statistics are recomputed from
     the stored calibration windows after each covariance update (the shared covariance puts all modules on one scale).
 AC  Class-anchored clustering for active labelling. FX seeded k-means randomly; with one cluster per class it merged and
     split classes (1 query/class was 7-12 pp below Rand-1shot). AC seeds k-means (Euclidean, 20 Lloyd steps) with the
     transported class means of the best-matching module; with 2 queries/class each anchored cluster is split by 2-means
     and the most typical window of each half is queried.
 SSEM Semi-supervised EM after naming. FX built named modules from hard cluster assignments. SSEM runs 10 EM steps on the
     whole naming pool with the queried windows clamped to their expert labels, updating the means of named classes
     (classes with responsibility mass >= 2); unnamed classes keep transported means. EM uses only pool windows that the
     new module explains better than every older module (ownership filter; without it EM pulled the new module towards
     old-condition windows in the synthetic self-test and caused forgetting).
CORRECTION (open-set arms only): in rounds 1-FX the open-set runner activated after a naming event every class whose TRUE
label occurred in the naming pool, even if no query returned it. The improved open-set arms activate only classes named by
the expert. FX open-set comparators are run unchanged (documented code) and are therefore not strictly comparable on
novel-class recall.

ARMS (technical names; code names in TECH): CMB+ = PC + AC.
 Main: CMB-FS+, CMB-AL-Op+, CMB-AL-Op-1q+, CMB-AL-Drift+; ablations CMB-AL-Op+ w/o PC, w/o AC; add-ons CMB-AL-Op+ +BR,
       +SSEM; FX models CMB-FS, CMB-AL-Op, CMB-AL-Op-1q, CMB-AL-Drift; baselines Ref-LDA, Source-only, Rand-1shot,
       TypiClust-2q.
 New fault: Closed-FS+, Closed-Drift+, OSR-FS+, OSR-Drift+, Oracle-OSR+ (CMB+ base) and the FX open-set arms Closed-FS,
       Closed-Drift, OSR-FS, OSR-Drift, Oracle-OSR.
HYPOTHESES (per dataset and k; gap = Ref-LDA - Source-only A_last; gap-based checks n/a when gap < 1 pp):
 PRIMARY, Objective 1
  Q1 CMB-FS+: A_last >= Ref-LDA - 0.5 pp, FGT <= 1 pp, BWT >= -1 pp.
  Q2 CMB-AL-Op+ and CMB-AL-Drift+: FGT <= 1 pp each (including k = 5).
 PRIMARY, Objective 2
  Q3 CMB-AL-Op+ closes >= 85% of the gap.
  Q4 CMB-AL-Op+ - CMB-AL-Op (FX): mean >= +1 pp and > 0 in >= 12/18 runs.
  Q5 Equal budget: CMB-AL-Op+ - TypiClust-2q mean >= +1 pp and > 0 in >= 12/18 runs.
  Q6 Equal budget: CMB-AL-Op-1q+ >= Rand-1shot - 1 pp (non-inferiority).
  Q7 CMB-AL-Drift+: 0 recurrence labels in >= 16/18 runs and A_last >= CMB-AL-Op+ - 2 pp.
  Component contributions (ablations, add-ons) and RAA are reported without hypotheses.
 SECONDARY, Objective 3
  T1 OSR-FS+: novel recall >= 80%, <= 6 fault queries, old-class FGT <= 1 pp, old A_last >= Closed-FS+ - 1 pp, WAR <= 20%.
  T2 OSR-Drift+ vs Closed-Drift+: novel recall >= 80%, <= 6 fault queries, old FGT <= twin + 0.5 pp,
     old A_last >= twin - 1 pp, WAR <= 20%.
Reported as measured; no post-hoc changes of thresholds, constants or arms.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, STREAM, SUPPORT, QUERY
from cttda2 import LDAModule, SHOTS, ORDERS, LENGTH, T as TEMP
from cttda4 import Runner
import cttda5 as V1
import cttda6 as R1B
import cttda7 as C7
from cttda6 import ece, cl_metrics, FAULT_H, MIN_OWN
from cttda7 import FX_MIN, BACKOFF_MAX, MIN_CLUSTER

SEEDS8 = (10, 11, 12)
EM_ITERS, CONF_RES, RES_CAP, CHUNK = 10, 0.9, 6000, 16

def batch_weights(mods, x):
    ll = np.column_stack([m.loglik(x) for m in mods]) / TEMP
    return np.repeat(G.softmax(ll.mean(0)[None])[0][None], len(x), 0)

def kmeans_init(X, C0, iters=20):
    C = np.array(C0, float); x2 = (X ** 2).sum(1)[:, None]
    for _ in range(iters):
        a = (x2 - 2 * X @ C.T + (C ** 2).sum(1)[None]).argmin(1)
        for c in range(len(C)):
            if (a == c).any(): C[c] = X[a == c].mean(0)
    return a

def typical(X, idx, kk=20):
    if len(idx) == 1: return idx[0]
    Z = X[idx]; D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(kk, len(idx) - 1)
    return idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())]

class FinalRunner8(C7.FinalRunner7):
    """CMB+ = FX runner + PC + AC (core); BR and SSEM available as add-ons."""
    def __init__(self, name, n, shots, cpc=2, BR=False, PC=True, AC=True, SSEM=False):
        super().__init__(name, n, shots, cpc=cpc); self.BR, self.PC, self.AC, self.SSEM = BR, PC, AC, SSEM
        self.res = []; self.last_q = np.zeros(0, int)
    def predict(self, x):
        if not self.BR: return super().predict(x)
        self._prop(); mods = self.bank.mods; w = batch_weights(mods, x)
        return sum(w[:, [j]] * G.softmax(m.scores(x)) for j, m in enumerate(mods)), w
    # ---- PC ----
    def _add_res(self, X, lab, means=None):
        for c in np.unique(lab):
            Z = X[lab == c]; mu = Z.mean(0) if means is None else means[c]; self.res += list(Z - mu)
        self.res = self.res[-RES_CAP:]
    def _refresh_cov(self):
        if not self.PC or len(self.res) < 2: return
        cov, _ = G.ledoit_wolf(np.array(self.res))
        for m in self.bank.mods:
            if m.anchored:
                m.g = G.Gaussian(m.g.means, cov, m.g.log_prior)
                if getattr(m, 'own_x', None): m.own_r = list(m.dmin(np.array(m.own_x)))
        cal = [m.radius() for m in self.anchored() if len(getattr(m, 'own_r', [])) >= MIN_OWN]
        if cal:
            for m in self.anchored():
                if len(getattr(m, 'own_r', [])) < MIN_OWN: m.q_fb = float(np.median(cal))
    def commission(self, j, xs, ys, gs, rng=None):
        super().commission(j, xs, ys, gs, rng)
        if self.PC and (j == 0 or self.name == 'final_full'): self._add_res(xs, ys); self._refresh_cov()
    # ---- AC + SSEM ----
    def _em_classes(self, ref, named): return np.ones(self.n, bool)
    def name_pool(self, X, Y, rng):
        before = self.namings; n = self.n; anc = self.anchored()
        ref = anc[int(np.argmax([m.loglik(X).mean() for m in anc]))]
        base = ref.g.means + (X.mean(0) - ref.g.means.mean(0))
        if self.AC:
            allowed = np.flatnonzero(getattr(ref, 'act', np.ones(n, bool))); a = kmeans_init(X, base[allowed]); groups = []
            for c in np.unique(a):
                idx = np.flatnonzero(a == c)
                if self.cpc >= 2 and len(idx) >= 4:
                    s = V1.kmeans(X[idx], 2, rng); groups += [idx[s == v] for v in np.unique(s)]
                else: groups.append(idx)
        else:
            nc = min(self.cpc * n, len(X) // 2)
            if nc < 2: return
            a = V1.kmeans(X, nc, rng); groups = [np.flatnonzero(a == c) for c in np.unique(a)]
        post = G.softmax(G.Gaussian(base, ref.g.cov).class_scores(X)); yp = np.empty(len(X), int); qi, ql = [], []
        for idx in groups:
            q = typical(X, idx); yp[idx] = Y[q]; qi.append(q); ql.append(int(Y[q])); self.extra_labels += 1
            self.confirm_total += 1; self.confirm_hits += int(post[idx].mean(0).argmax() == Y[q])
        qi, ql = np.array(qi), np.array(ql); self.last_q = ql
        named = np.bincount(ql, minlength=n) > 0
        g, _ = G.fit_gaussian(X, G.onehot(yp, n)); means = base.copy(); means[named] = g.means[named]
        cov = (G.ledoit_wolf(np.array(self.res))[0] if self.PC and len(self.res) >= 2 else g.cov)
        emc = self._em_classes(ref, named); r = G.onehot(yp, n)
        if self.SSEM:                                   # EM only on windows the new module explains better than every older module
            Gm = G.Gaussian(means, cov, np.where(emc, 0.0, -np.inf)); Q = G.onehot(ql, n)
            own = Gm.log_likelihood(X) >= np.max(np.column_stack([a_.loglik(X) for a_ in anc]), 1); own[qi] = True
            Xo = X[own]; qo = np.flatnonzero(own)[:0]; pos = np.cumsum(own) - 1; qloc = pos[qi]
            for _ in range(EM_ITERS):
                ro = G.softmax(Gm.class_scores(Xo)); ro[qloc] = Q
                cnt = ro.sum(0); upd = named & (cnt >= 2)
                means[upd] = (ro.T @ Xo)[upd] / cnt[upd][:, None]; Gm.means = means
            r = G.onehot(yp, n); r[own] = ro
        m = LDAModule(means, gauss_ref=G.Gaussian(means, cov), q=ref.radius()); m.anchored = True; m.own_d = []
        self.bank.mods = anc + [m]; self.bank.buffer = []; self.namings += 1
        if self.PC:
            keep = (r.max(1) >= CONF_RES) & emc[r.argmax(1)]
            if keep.any(): self._add_res(X[keep], r.argmax(1)[keep], means)
            self._refresh_cov()
        if self.namings != before: self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []
    # ---- step: FX step + storage of calibration windows (needed to recompute distances after a covariance update) ----
    def step(self, x, ytrue, rng=None):
        self._prop(); p, w = self.predict(x); pred = p.argmax(1)
        self.bank.observe(x, w); self._prop(); owner = w.argmax(1)
        for j, m in enumerate(self.bank.mods):
            if m.anchored and j < w.shape[1]:
                if not hasattr(m, 'own_r'): m.own_r = []
                if not hasattr(m, 'own_x'): m.own_x = []
                t = (owner == j) & (w[:, j] >= 0.5)
                if t.any() and len(m.own_r) < 200:
                    xs_ = x[t][:200 - len(m.own_r)]; m.own_r += list(m.dmin(xs_)); m.own_x += list(xs_)
        self.hist = (self.hist + [(self.t + i + 1, v, yy) for i, (v, yy) in enumerate(zip(x, ytrue))])[-2000:]
        self.pool_x = (self.pool_x + list(x))[-2000:]; self.pool_y = (self.pool_y + list(ytrue))[-2000:]
        self.t += len(x); self.det.update(x, self.t, self.anchored())
        if self.name == 'final_auto' and self.det.shifting and self.t - self.det.onset >= self.npool:
            X, Y = self._since(self.det.onset)
            if len(X) >= 2 * self.n: self.name_pool(X, Y, rng)
        return pred

class OpenRunner8(C7.OpenRunner7, FinalRunner8):
    """Open-set CMB+ (FX fault-query rule) with the activation correction."""
    def _em_classes(self, ref, named):
        e = getattr(ref, 'act', np.ones(self.n, bool)) | named
        if not self.learn: e = e.copy(); e[self.F] = False
        return e
    def name_pool(self, X, Y, rng):
        before = self.namings; FinalRunner8.name_pool(self, X, Y, rng)
        if self.namings != before:
            m = self.bank.mods[-1]; anc = [a for a in self.bank.mods[:-1] if hasattr(a, 'act')]
            m.act = (anc[0].act.copy() if anc else np.ones(self.n, bool)) | (np.bincount(self.last_q, minlength=self.n) > 0)
            if not self.learn: m.act[self.F] = False
        if not hasattr(self, 'src'): self.src = {}
        self.mask(); self._sync()
    def commission(self, j, xs, ys, gs, rng=None):
        super().commission(j, xs, ys, gs, rng)
        if self.PC and (j == 0 or self.name == 'final_full'): self._add_res(xs, ys); self._refresh_cov(); self.mask()
    def step(self, x, ytrue, rng=None):
        if not hasattr(self, 'src'): self.src = {}
        if not hasattr(self, 'backoff'): self.backoff = 1; self.fq_hits = 0; self.last_waste = -10 ** 9; self.st = 0
        self.mask(); pred = FinalRunner8.step(self, x, ytrue, rng); self.mask()
        anc = [m for m in self.bank.mods if m.anchored]
        novel = np.min(np.column_stack([m.dmin(x) / m.radius() for m in anc]), 1) > 1.0
        if not self.f_active():
            isf = ytrue == self.F; self.f_seen += int(isf.sum()); self.f_flag += int((novel & isf).sum())
            if getattr(self, 'phase', '') != 'uncommissioned':
                self.k_seen += int((~isf).sum()); self.k_flag += int((novel & ~isf).sum())
        self.recent = (self.recent + list(novel))[-2 * self.ntrig:]
        if not self.learn: return pred
        Wd = self.det.W
        settled = not self.det.shifting and (self.det.wait is not None or bool(self.det.last_z <= R1B.Z_SHIFT))
        if not settled:                                  # (d) drop candidates from the window that preceded a drift alarm
            self.fnov = [c for c in self.fnov if self.st - c[0] > Wd]; return pred
        self.st += len(x); tt = self.st                  # (g) settled-time clock: advances only while no drift is in progress
        self.fnov = [c for c in self.fnov if tt - c[0] <= FAULT_H * self.n]
        if self.backoff > 1 and tt - self.last_waste > FAULT_H * self.n: self.backoff = 1      # (e) back-off decay
        self.fnov += [(tt, v, yy) for v, yy in zip(x[novel], ytrue[novel])]
        elig = [c for c in self.fnov if tt - c[0] >= Wd]   # (d) eligible once a full detector window stayed quiet after it
        if len(elig) >= FX_MIN * self.backoff and np.mean(self.recent) < 0.5:
            X = np.array([v for _, v, _ in elig]); Y = np.array([yy for _, _, yy in elig])
            kf = int(min(6, max(2, len(X) // 6))); a = V1.kmeans(X, kf, rng)
            w = self.bank.weights(X); best = None
            for c in np.unique(a):
                idx = np.flatnonzero(a == c)
                if len(idx) < MIN_CLUSTER: continue
                own = self.bank.mods[int(w[idx].mean(0).argmax())]; s = float(own.dmin(X[idx].mean(0)[None])[0])
                if best is None or s > best[0]: best = (s, idx, own)
            if best is None: return pred
            _, idx, own = best; Z = X[idx]
            D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(10, len(idx) - 1)
            q = idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())]
            lab = int(Y[q]); self.fault_labels += 1; self.extra_labels += 1
            if not own.act[lab]:
                own.g.means[lab] = Z.mean(0); own.act[lab] = True; self.src[lab] = (own.g.means[lab].copy(), own)
                if hasattr(own, 'mu0'): own.mu0 = own.g.means.copy()
                self._sync(); self.backoff = 1; self.fq_hits += 1
            else: self.backoff = min(2 * self.backoff, BACKOFF_MAX); self.last_waste = tt
            self.fnov = [c for c in self.fnov if tt - c[0] < Wd]; self.mask()
        return pred

class Rand1BR(Runner):
    """Rand-1shot baseline given the same batch-level router (equal-budget comparator)."""
    def prior(self, x):
        w = batch_weights(self.bank.mods, x); return sum(w[:, [j]] * G.softmax(m.scores(x)) for j, m in enumerate(self.bank.mods)), w

TECH = {'fs_plus': 'CMB-FS+', 'op_plus': 'CMB-AL-Op+', 'op1q_plus': 'CMB-AL-Op-1q+', 'drift_plus': 'CMB-AL-Drift+',
        'op_noPC': 'CMB-AL-Op+ w/o PC', 'op_noAC': 'CMB-AL-Op+ w/o AC', 'op_addBR': 'CMB-AL-Op+ +BR', 'op_addSSEM': 'CMB-AL-Op+ +SSEM',
        'final_full': 'CMB-FS', 'final': 'CMB-AL-Op', 'final_1q': 'CMB-AL-Op-1q', 'final_auto': 'CMB-AL-Drift',
        'lda_bank': 'Ref-LDA', 'first_only': 'Source-only', 'lda_1shot': 'Rand-1shot', 'typiclust2': 'TypiClust-2q',
        'closed+': 'Closed-FS+', 'closed_auto+': 'Closed-Drift+', 'final_full_open+': 'OSR-FS+', 'final_auto_open+': 'OSR-Drift+',
        'oracle_new+': 'Oracle-OSR+', 'closed': 'Closed-FS', 'closed_auto': 'Closed-Drift', 'final_full_open': 'OSR-FS',
        'final_auto_open': 'OSR-Drift', 'oracle_new': 'Oracle-OSR'}
GLOSSARY = [
 'CMB-FS(+)       Condition-Module Bank, few-shot supervised commissioning (k labels/class) of every condition',
 'CMB-AL-Op(+)    CMB + active labelling of each new condition, operator-triggered, 2 queries/class',
 'CMB-AL-Op-1q(+) as CMB-AL-Op with 1 query/class (equal budget to Rand-1shot)',
 'CMB-AL-Drift(+) CMB + active labelling triggered by the median-statistic drift detector (no operator)',
 '"+"             improved model CMB+: PC pooled within-class covariance + AC class-anchored clustering for queries;',
 '                "w/o X" = ablation without X; "+BR" batch-level routing and "+SSEM" semi-supervised EM = optional add-ons',
 'Ref-LDA         reference: k labels/class in every condition, per-window routing (protocol upper bound)',
 'Source-only     only the first condition labelled; no adaptation (lower bound)',
 'Rand-1shot      1 random labelled window per class per new condition',
 'TypiClust-2q    TypiClust (ICML 2022) naming, 2 queries/class, random k-means seeds',
 'Closed-/OSR-/Oracle-  new-fault scenario: closed-set twin / open-set recognition / novel class labelled (upper bound)']
P8 = dict(fs_plus=('final_full', 2, {}), op_plus=('final', 2, {}), op1q_plus=('final', 1, {}), drift_plus=('final_auto', 2, {}),
          op_noPC=('final', 2, dict(PC=False)), op_noAC=('final', 2, dict(AC=False)),
          op_addBR=('final', 2, dict(BR=True)), op_addSSEM=('final', 2, dict(SSEM=True)))
FX7 = {'final_full': ('final_full', 2), 'final': ('final', 2), 'final_1q': ('final', 1), 'final_auto': ('final_auto', 2)}
ARMS = list(P8) + list(FX7) + ['lda_bank', 'first_only', 'lda_1shot', 'typiclust2']
NF_PLUS = ('closed+', 'closed_auto+', 'final_full_open+', 'final_auto_open+', 'oracle_new+')
NF_FX = ('closed', 'closed_auto', 'final_full_open', 'final_auto_open', 'oracle_new')
NF_ARMS = NF_PLUS + NF_FX
RNG_ARMS = set(P8) | set(FX7)

def make(a, n, shots):
    if a in P8: nm, c, kw = P8[a]; return FinalRunner8(nm, n, shots, cpc=c, **kw)
    if a in FX7: return C7.FinalRunner7(FX7[a][0], n, shots, cpc=FX7[a][1])
    if a == 'rand1_br': return Rand1BR('lda_1shot', n, shots)
    return Runner(a, n, shots)

def make_nf(a, n, shots, F):
    return OpenRunner8(a[:-1], n, shots, F) if a.endswith('+') else C7.OpenRunner7(a, n, shots, F)

def chunked(arm, X, seed):
    """Predict in random batches of CHUNK windows (all from one condition); identical for per-window arms."""
    perm = np.random.default_rng(seed).permutation(len(X)); P = None
    for i in range(0, len(X), CHUNK):
        b = perm[i:i + CHUNK]; p = arm.predict(X[b])[0]
        if P is None: P = np.zeros((len(X), p.shape[1]))
        P[b] = p
    return P

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: make(a, n, shots) for a in ARMS}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned', 'recurrence')}
    A = {a: [] for a in ARMS}; pre = {a: {} for a in ARMS}; nrng = np.random.default_rng([shots, 4242])
    def run_stream(cond, lo, hi, phase):
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in range(n)]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b], nrng) if a in RNG_ARMS else arm.step(x[b], y[b])
                stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
    qid = lambda e: np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)])
    probs = lambda arm, e: chunked(arm, x[qid(e)], [int(e), 5151])
    score = lambda arm, e: ba(y[qid(e)], probs(arm, e).argmax(1), n)
    for j, cond in enumerate(order):
        if j > 0:
            run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
            for a, arm in arms.items(): pre[a][cond] = score(arm, cond)
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in range(n)])
        ys = np.repeat(np.arange(n), shots); gs = np.tile(np.arange(shots) % 2, n)
        for arm in arms.values(): arm.commission(j, x[sup], ys, gs, rng=np.random.default_rng([j, shots, 99]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a in RNG_ARMS:
            for m in arms[a].anchored():
                if not hasattr(m, 'cond'): m.cond = cond
        for a, arm in arms.items(): A[a].append({e: score(arm, e) for e in order[:j + 1]})
    before = {a: arm.labels for a, arm in arms.items()}
    cal = {a: ece(np.vstack([probs(arm, e) for e in order]), np.concatenate([y[qid(e)] for e in order])) for a, arm in arms.items()}
    raa = {}
    for a in RNG_ARMS:
        arm = arms[a]; mods = arm.bank.mods; r = []
        for e in order:
            X = x[qid(e)]; perm = np.random.default_rng([int(e), 5151]).permutation(len(X)); hits = []
            for i in range(0, len(X), CHUNK):
                b = perm[i:i + CHUNK]
                wq = batch_weights(mods, X[b]) if getattr(arm, 'BR', False) else arm.bank.weights(X[b])
                hits += [getattr(mods[k], 'cond', None) == e for k in wq.argmax(1)]
            r.append(100.0 * np.mean(hits))
        raa[a] = (float(np.mean(r)), float(np.mean(r[:-1])))
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], 'recurrence')
    out = {}
    for a, arm in arms.items():
        r = dict(cl_metrics(A[a], pre[a], order), ECE=cal[a], labels=int(arm.labels), recurrence_labels=int(arm.labels - before[a]),
                 post_recurrence_ba=float(np.mean([score(arm, e) for e in order])), Amat=[[A[a][i][e] for e in order[:i + 1]] for i in range(len(order))])
        for ph in ('uncommissioned', 'commissioned', 'recurrence'):
            yy, pp = stream[a, ph]; r[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if a in raa: r['RAA'], r['RAA_old'] = raa[a]
        if getattr(arm, 'confirm_total', 0): r['confirm_rate'] = 100.0 * arm.confirm_hits / arm.confirm_total
        if hasattr(arm, 'namings'): r['namings'] = arm.namings
        out[a] = r
    return out

def run_newfault(x, y, B, order, shots, rng, n, F):
    arms = {a: make_nf(a, n, shots, F) for a in NF_ARMS}
    nrng = np.random.default_rng([shots, 4343]); kn = [k for k in range(n) if k != F]
    classes = lambda j: list(range(n)) if j >= 2 else kn
    rec = {a: ([], []) for a in NF_ARMS}; A = {a: [] for a in NF_ARMS}
    def run_stream(cond, lo, hi, cl, sink=None, phase='commissioned'):
        for arm in arms.values(): arm.phase = phase
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in cl]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b], nrng)
                if sink is not None: sink[a][0].append(y[b]); sink[a][1].append(p)
    q_ids = lambda e, cl: np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in cl])
    probs = lambda arm, ids, s: chunked(arm, x[ids], s)
    for j, cond in enumerate(order):
        cl = classes(j)
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, cl, phase='uncommissioned')
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in cl])
        ys = np.repeat(np.array(cl), shots); gs = np.tile(np.arange(shots) % 2, len(cl))
        for a, arm in arms.items():
            keep = np.ones(len(ys), bool) if a.startswith('oracle_new') else ys != F
            arm.commission(j, x[sup[keep]], ys[keep], gs[keep], rng=np.random.default_rng([j, shots, 98]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], cl)
        for a, arm in arms.items():
            A[a].append({e: ba(y[q_ids(e, kn)], probs(arm, q_ids(e, kn), [int(e), 6161]).argmax(1), n) for e in order[:j + 1]})
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], list(range(n)), rec, phase='recurrence')
    out = {}
    for a, arm in arms.items():
        fr_ = []; pa_, ya_ = [], []
        for e in order[2:]:
            ids = q_ids(e, list(range(n))); p = probs(arm, ids, [int(e), 7171]); pa_.append(p); ya_.append(y[ids])
        pa, ya = np.vstack(pa_), np.concatenate(ya_); fmask = ya == F
        yy, pp = rec[a]; Y_, P_ = np.concatenate(yy), np.concatenate(pp); fr = Y_ == F
        m = cl_metrics(A[a], {}, order); fd = 100.0 * arm.f_flag / max(arm.f_seen, 1)
        out[a] = dict(old_final_ba=m['A_last'], old_forget=m['FGT'], old_BWT=m['BWT'], old_A_avg=m['A_avg'],
                      f_recall=100.0 * float((pa[fmask].argmax(1) == F).mean()), all_ba_new_conditions=ba(ya, pa.argmax(1), n),
                      ECE_new_conditions=ece(pa, ya), f_recall_recurrence=100.0 * float((P_[fr] == F).mean()), labels=int(arm.labels),
                      fault_labels=int(arm.fault_labels), f_detect=fd, WAR=100.0 - fd, false_flag=100.0 * arm.k_flag / max(arm.k_seen, 1),
                      QP=(100.0 * getattr(arm, 'fq_hits', 0) / arm.fault_labels) if arm.fault_labels and hasattr(arm, 'fq_hits') else float('nan'),
                      f_windows_before_learned=int(arm.f_learned_after))
    return out

def task(dataset, features, outdir, tid):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    B = blocks(y, d, conds, n); shots, seed = SHOTS[tid // len(SEEDS8)], SEEDS8[tid % len(SEEDS8)]; res = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        r = run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items(): res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm=a, **v))
        F = int(np.random.default_rng([seed, o, 7703]).integers(1, n))
        r = run_newfault(x, y, B, order, shots, np.random.default_rng([seed, o, 7704]), n, F)
        for a, v in r.items(): res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm='NF:' + a, F=F, **v))
        print('done', dataset, shots, seed, order, 'new fault', F, flush=True)
    os.makedirs(outdir, exist_ok=True); json.dump(res, open(os.path.join(outdir, f'{dataset}-task-{tid}.json'), 'w'), indent=1)

def summary(outdir):
    rows = []
    for f in sorted(os.listdir(outdir)):
        if f.endswith('.json') and '-task-' in f: rows += json.load(open(os.path.join(outdir, f)))
    key = lambda r: (r['seed'], r['o']); P = lambda ok: 'PASS' if ok else 'FAIL'; NA = 'n/a (gap < 1 pp)'
    L = ['FX-PLUS: improved Condition-Module Bank (CMB+) on frozen UniFreq-tiny features; continual test-time domain adaptation.',
         'Fresh seeds 10-12 (new condition orders and new-fault classes). Primary: Objectives 1-2. Secondary: Objective 3.',
         'Balanced accuracy (BA, %) on held-out query windows scored in batches of 16; 18 runs per k; means over runs.', '', 'GLOSSARY'] + ['  ' + g for g in GLOSSARY] + [
         '  Metrics: A_last final mean BA | A_avg average incremental accuracy | BWT backward transfer | FGT forgetting | ZS BA on a new',
         '  condition before its labels | ECE calibration error | RAA(old) router assignment accuracy on old conditions | gap closed =',
         '  (arm - Source-only)/(Ref-LDA - Source-only) | WAR wrongful-adaptation rate | FAR false-alarm rate | QP fault-query precision']
    cols = ('A_last', 'A_avg', 'BWT', 'FGT', 'ZS', 'ECE', 'stream_recurrence')
    dss = [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and not r['arm'].startswith('NF:')]
        g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == a and k in r], float)
        m = lambda s, a, k: float(np.mean(g(s, a, k))) if len(g(s, a, k)) else float('nan')
        def pair(s, a, b, k):
            X = {key(r): r[k] for r in R if r['shots'] == s and r['arm'] == a}; Yd = {key(r): r[k] for r in R if r['shots'] == s and r['arm'] == b}
            return np.array([X[q] - Yd[q] for q in X if q in Yd])
        L += ['', f'===== {ds.upper()}: tasks {len({(r["shots"], r["seed"]) for r in R})}/9 =====',
              'k | arm | labels | rec.labels | A_last | A_avg | BWT | FGT | ZS | ECE | recurrence BA | gap closed | RAA(old) | namings']
        for s in SHOTS:
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last')
            for a in ARMS:
                if not len(g(s, a, 'A_last')): continue
                gc = f'{100*(m(s,a,"A_last")-lo)/(hi-lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                L.append(f'{s:2d} | {TECH[a]:20s} | {m(s,a,"labels"):6.0f} | {m(s,a,"recurrence_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in cols) +
                         f' | {gc} | {m(s,a,"RAA_old"):5.1f} | {m(s,a,"namings"):4.1f}')
        L += ['', 'PRIMARY CHECKS (Objectives 1 and 2): k | check | detail | verdict']
        for s in SHOTS:
            if not len(g(s, 'fs_plus', 'A_last')): continue
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last'); gap = hi - lo >= 1
            d1 = pair(s, 'fs_plus', 'lda_bank', 'A_last').mean(); fg, bw = m(s, 'fs_plus', 'FGT'), m(s, 'fs_plus', 'BWT')
            L.append(f'{s:2d} | Q1 Obj1 | CMB-FS+ - Ref-LDA {d1:+.2f} pp, FGT {fg:.2f}, BWT {bw:+.2f} | {P(d1 >= -0.5 and fg <= 1 and bw >= -1)}')
            f2a, f2b = m(s, 'op_plus', 'FGT'), m(s, 'drift_plus', 'FGT')
            L.append(f'{s:2d} | Q2 Obj1 | FGT CMB-AL-Op+ {f2a:.2f} (FX {m(s,"final","FGT"):.2f}), CMB-AL-Drift+ {f2b:.2f} (FX {m(s,"final_auto","FGT"):.2f}); '
                     f'RAA old {m(s,"op_plus","RAA_old"):.1f}% (FX {m(s,"final","RAA_old"):.1f}%) | {P(f2a <= 1 and f2b <= 1)}')
            fb = m(s, 'op_plus', 'A_last')
            L.append(f'{s:2d} | Q3 Obj2 | CMB-AL-Op+ {fb:.2f}% = ' + (f'{100*(fb-lo)/(hi-lo):.0f}% of gap' if gap else 'gap < 1 pp') +
                     f' with {m(s,"op_plus","labels"):.0f} labels (Ref-LDA {m(s,"lda_bank","labels"):.0f}) | ' + (P(100 * (fb - lo) / (hi - lo) >= 85) if gap else P(fb >= 99)))
            for h, a, b, crit in (('Q4', 'op_plus', 'final', 'gain'), ('Q5', 'op_plus', 'typiclust2', 'gain'), ('Q6', 'op1q_plus', 'lda_1shot', 'noninf')):
                d = pair(s, a, b, 'A_last')
                v = (P(d.mean() >= 1 and (d > 0).sum() >= 12) if crit == 'gain' else P(d.mean() >= -1)) if gap else NA
                L.append(f'{s:2d} | {h} Obj2 | {TECH[a]} - {TECH[b]} {d.mean():+.2f} pp, > 0 in {int((d > 0).sum())}/{len(d)} (labels {m(s,a,"labels"):.0f} vs {m(s,b,"labels"):.0f}) | {v}')
            rl = g(s, 'drift_plus', 'recurrence_labels'); da = pair(s, 'drift_plus', 'op_plus', 'A_last').mean()
            L.append(f'{s:2d} | Q7 Obj2 | CMB-AL-Drift+: 0 recurrence labels in {int((rl == 0).sum())}/{len(rl)}; A_last {da:+.2f} vs CMB-AL-Op+; '
                     f'{m(s,"drift_plus","namings"):.1f} namings/run | {P((rl == 0).sum() >= 16 and da >= -2)}')
            L.append(f'{s:2d} | components | CMB-AL-Op+ minus w/o PC {pair(s,"op_plus","op_noPC","A_last").mean():+.2f}, minus w/o AC {pair(s,"op_plus","op_noAC","A_last").mean():+.2f}; '
                     f'add-on +BR {pair(s,"op_addBR","op_plus","A_last").mean():+.2f}, +SSEM {pair(s,"op_addSSEM","op_plus","A_last").mean():+.2f} pp | report')
    L += ['', 'SECONDARY (Objective 3, novel fault F hidden until condition 3). k | arm | labels | fault queries | old A_last | old FGT | novel recall |',
          '   all-class BA (cond 3-4) | ECE (cond 3-4) | novel recall in recurrence | WAR % | FAR % | QP % | runs that learned F',
          '   (FX open-set arms keep the uncorrected class activation; compare their novel recall with care)']
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]
        if not R: continue
        L.append(f'--- {ds.upper()} ---'); g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == 'NF:' + a], float)
        m = lambda s, a, k: float(np.nanmean(g(s, a, k))) if len(g(s, a, k)) and not np.all(np.isnan(g(s, a, k))) else float('nan')
        for s in SHOTS:
            if not len(g(s, 'closed+', 'old_final_ba')): continue
            for a in NF_ARMS:
                fw = g(s, a, 'f_windows_before_learned')
                L.append(f'{s:2d} | {TECH[a]:13s} | {m(s,a,"labels"):5.0f} | {m(s,a,"fault_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in
                         ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'ECE_new_conditions', 'f_recall_recurrence', 'WAR', 'false_flag', 'QP')) +
                         f' | {int((fw >= 0).sum())}/{len(fw)}')
            a, ref = 'final_full_open+', 'closed+'
            ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= 1 and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
            L.append(f'{s:2d} | T1 Obj3 | OSR-FS+: recall {m(s,a,"f_recall"):.1f}%, {m(s,a,"fault_labels"):.1f} queries, old FGT {m(s,a,"old_forget"):.2f}, old A_last vs Closed-FS+ '
                     f'{m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
            a, ref = 'final_auto_open+', 'closed_auto+'
            ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= m(s, ref, 'old_forget') + 0.5
                  and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
            L.append(f'{s:2d} | T2 Obj3 | OSR-Drift+: recall {m(s,a,"f_recall"):.1f}%, {m(s,a,"fault_labels"):.1f} queries, old FGT {m(s,a,"old_forget"):.2f} (twin {m(s,ref,"old_forget"):.2f}), '
                     f'old A_last vs Closed-Drift+ {m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
    L += ['', 'Limits: expert answers assumed correct; one recording per class and condition (MCC5, CWRU); PU classes are bearing IDs;',
          'CWRU may be in UniFreq pretraining; the 18 paired runs share data (no t-intervals); metric names to be matched to DiagConTA.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        import shutil, time; scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; ndom = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        shutil.rmtree('/tmp/c8_out', ignore_errors=True)
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(ndom):
            shift = r.normal(size=D) * scale; rot = r.normal(size=(n, D)) * 0.4 * scale
            for k in range(n): X.append(cls[k] + shift + rot[k] + 2.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c8_pu.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda8 as M; M.ORDERS = 1; t0 = time.time(); M.task('pu', '/tmp/c8_pu.npz', '/tmp/c8_out', 0); print('seconds', time.time() - t0); M.summary('/tmp/c8_out')
