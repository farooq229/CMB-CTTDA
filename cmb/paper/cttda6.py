"""FINAL MODEL v2 (round 1b): fixes the two round-1 failure causes and reports the proposal / IEEE-TII metrics.

PREREGISTERED (2026-11-12, after round 1 (run finalmodel.EDYzI8) and before any run of this file). Every constant below is
fixed here and is not tuned on any target dataset. gcm_core.CONFIG unchanged. Protocol, seeds, orders, blocks, k values,
recurrence phase and new-fault scenario are identical to cttda5 (round 1), so the two rounds are directly comparable.

Round-1 diagnosis -> change (each traceable to a measured failure):
 C1 Robust novelty radius. Round 1 set each module's radius to the 99th percentile of the first 200 windows it owns with
    router weight >= 0.9; when a new fault was present those windows included it, the radius stretched and the fault was
    absorbed (final_full_open detected 9-42% of fault windows). v2: radius = median + 3 x 1.4826 x MAD (robust; a fault
    that is ~1/C of the stream barely moves median/MAD) of the first 200 windows the labelled module owns as majority router
    (weight >= 0.5; under mild shifts new modules rarely reach 0.9, found in the synthetic self-test). Before 50 such
    windows the module uses the radius of the calibrated module that best explains its support set (same distance scale;
    leave-group-out support distances are ~5x larger and were dropped as fallback). Named modules inherit their reference
    module's radius (as round 1).
 C2 Batch-level condition-shift detector (bulk vs tail). Round 1's autonomous trigger needed max(64, 8C) per-window novel
    windows; PU condition shifts are mild, few single windows leave the radius, so final_auto named only 1.1-1.5 of 3 new
    conditions (H17/H18 failed). Following statistics-distance shift detection in recent CTTA (DPCore, ICML 2025: a batch
    either matches a stored domain or opens a new one), v2 tests the MEDIAN distance of the last W = max(64, 4C) windows
    against each calibrated module's owned-window median: z = (median_W - med) / (1.253 x 1.4826 x MAD / sqrt(W)).
    Shift = min over calibrated modules z > 5 at two consecutive checks (one check per 16 windows); shift ends after W quiet
    windows. After a naming or commissioning the test pauses until the newest module has 50 calibration windows (timeout
    2 x max(64, 16C) windows). final_auto names a condition once max(64, 16C) windows have arrived since the detected onset
    (onset = detection time - W); the naming pool is ALL those windows (round 1: only per-window-novel windows, a biased
    subset under mild shifts; pool size matched to what final sees at a commissioning point). final uses the same pool when
    a shift was detected since the last naming, else round 1's rule.
 C4 Fault trigger (open arms). A median is robust to a 1/C minority, so the trigger works on the TAIL while the BULK fits:
    novel windows are collected only while the detector is calibrated and quiet (round 1 also collected them at condition
    onsets and asked about condition-change windows); candidates expire after 40 x C windows (round 1 never expired them,
    so rare false flags eventually triggered queries); trigger at >= 20 candidates (round 1: 30) plus round 1's '< 50% of
    recent windows novel' rule; one query per trigger on the most typical window of the largest candidate cluster.
 C5 Class transport. A class confirmed by the expert (or named during condition naming) is added to EVERY condition module,
    present and future, by the same mean-shift transport the model already uses for unnamed classes:
    mean_c(m) = mean_c(source) + centroid(m) - centroid(source), centroids over classes active in both; existing class
    means are never changed (round 1 added it to one module only, so the fault stayed unknown in other conditions).
 C3 Fair comparator: closed_auto (= final_auto without fault learning) is the reference for final_auto_open.
Arms. Main: final_full, final, final_auto (v2); final_auto_v1 (round-1 final_auto, unchanged code: ablation of C1+C2);
  baselines unchanged from round 1: lda_bank, first_only, lda_1shot, typiclust2, dota.
  New fault: closed, closed_auto, final_full_open, final_auto_open, oracle_new (v2); final_full_open_v1 (round-1 code:
  ablation of C1+C4+C5).
Metrics (per run). Accuracy matrix A[i][j] = query BA of condition j after stage i (j <= i); A_pre[j] = BA of condition j
  after its unlabelled stream, before its commissioning (j >= 2nd condition).
  A_last = mean_j A[T][j]; A_avg (A-bar, average incremental) = mean_i mean_{j<=i} A[i][j];
  BWT = mean_{j<T} (A[T][j] - A[j][j]); FGT = mean_{j<T} (max_{i<T} A[i][j] - A[T][j]); ZS = mean_j A_pre[j] (zero-label
  accuracy on a condition before it is commissioned or named). Names follow the CL literature; check against DiagConTA's
  exact definitions (their AAD) before quoting side by side.
  ECE (15 equal-width bins, %) on the final-stage queries of all visited conditions.
  Wrongful-adaptation rate WAR (new fault) = % of new-fault windows, seen while the fault is not yet learned, that the
  system accepted as a known class (not flagged novel). False flags = % of known-class windows flagged, on commissioned
  conditions (as round 1).
Hypotheses (per dataset and k; CWRU at ceiling may make gap-based checks n/a):
  H21 [Obj 1] final_full: A_last >= lda_bank - 0.5 pp, FGT <= 1 pp and BWT >= -1 pp.
  H22 [Obj 2] final closes >= 70% of the first_only -> lda_bank A_last gap (if gap >= 1 pp), else A_last >= 99%.
  H23 [Obj 2, autonomy] final_auto: 0 labels during recurrence in >= 16/18 runs, recurrence stream BA >= final's - 2 pp,
      and A_last >= final - 3 pp.
  H24 [ablation C1+C2] final_auto - final_auto_v1 A_last: mean >= +2 pp and > 0 in >= 12/18 runs (if lda_bank-first_only
      gap >= 1 pp, else n/a).
  H25 [Obj 3] final_full_open: new-fault recall >= 80%, <= 6 fault labels per run, old-class FGT <= 1 pp, old-class A_last
      >= closed - 1 pp, WAR <= 20%.
  H26 [Obj 3] final_auto_open: same criteria, against closed_auto.
  H27 [ablation C1+C4+C5] WAR(final_full_open) <= WAR(final_full_open_v1) - 20 pp.
  ECE is reported for every arm without a hypothesis (no prior expectation was available).
Reported as measured; no post-hoc promotion or retuning.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, STREAM, SUPPORT, QUERY
from cttda2 import LDAModule, SHOTS, SEEDS, ORDERS, LENGTH
from cttda4 import Runner
import cttda5 as V1

Z_SHIFT, PERSIST, MIN_OWN, MAD_K, POOL_C, FAULT_H, FAULT_MIN = 5.0, 2, 50, 3.0, 16, 40, 20

# ---- C1: radius rule per module (default 'p99' keeps round-1 / baseline behaviour bit-identical) ----
_radius_p99 = LDAModule.radius
def _robust(d):
    d = np.asarray(d, float); med = np.median(d); return float(med + MAD_K * 1.4826 * np.median(np.abs(d - med)))
def _radius(self):
    if getattr(self, 'rule', 'p99') == 'p99': return _radius_p99(self)
    own = getattr(self, 'own_r', [])
    if len(own) >= MIN_OWN: return _robust(own)
    return getattr(self, 'q_fb', self.q)
LDAModule.radius = _radius

def ece(p, y, bins=15):
    c, ok = p.max(1), (p.argmax(1) == y); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (c > lo) & (c <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - c[m].mean())
    return 100.0 * e

# ---- C2: batch-level (median) condition-shift detector ----
class ShiftDetector:
    def __init__(self, W, timeout):
        self.W, self.timeout = W, timeout; self.recent = []; self.hits = 0; self.shifting = False; self.onset = None
        self.wait = None; self.wait_t = 0; self.quiet = 0; self.events = 0; self.last_z = np.nan
    def reset(self, newest):
        self.hits = 0; self.shifting = False; self.onset = None; self.wait = newest; self.wait_t = 0; self.quiet = 0; self.last_z = np.nan
    def quiet_ok(self): return self.wait is None and not self.shifting and bool(self.last_z <= Z_SHIFT)
    def update(self, x, t, mods):
        self.recent = (self.recent + list(x))[-self.W:]
        if self.wait is not None:
            self.wait_t += len(x)
            if len(getattr(self.wait, 'own_r', [])) >= MIN_OWN or self.wait_t >= self.timeout: self.wait = None
            else: self.last_z = np.nan; return
        if len(self.recent) < self.W: return
        X = np.array(self.recent); z = []
        for m in mods:
            if len(getattr(m, 'own_r', [])) < MIN_OWN: continue
            d = np.asarray(m.own_r, float); med = np.median(d); mad = np.median(np.abs(d - med))
            z.append((np.median(m.dmin(X)) - med) / (1.253 * 1.4826 * mad / np.sqrt(self.W) + 1e-12))
        if not z: return
        self.last_z = min(z)
        if self.last_z > Z_SHIFT:
            self.hits += 1; self.quiet = 0
            if self.hits >= PERSIST and not self.shifting: self.shifting = True; self.onset = t - self.W; self.events += 1
        else:
            self.hits = 0
            if self.shifting:
                self.quiet += len(x)
                if self.quiet >= self.W: self.shifting = False; self.onset = None; self.quiet = 0

class FinalRunner6(V1.FinalRunner):
    """final_full / final / final_auto with C1 (robust radius) and C2 (shift detector)."""
    def __init__(self, name, n, shots):
        super().__init__(name, n, shots); self.rule = 'robust'; self.npool = max(64, POOL_C * n)
        self.det = ShiftDetector(max(64, 4 * n), 2 * self.npool); self.hist = []
    def _prop(self):
        for m in self.bank.mods: m.rule = self.rule
    def predict(self, x):
        self._prop(); return super().predict(x)
    def _since(self, t0):
        h = [(v, yy) for t, v, yy in self.hist if t > t0]; return np.array([v for v, _ in h]), np.array([yy for _, yy in h])
    def _after_commission(self, xs, ys, gs):
        m = self.anchored()[-1]; cal = [a for a in self.anchored()[:-1] if len(getattr(a, 'own_r', [])) >= MIN_OWN]
        if cal and not hasattr(m, 'q_fb'): m.q_fb = cal[int(np.argmax([a.loglik(xs).mean() for a in cal]))].radius()
        self.det.reset(m); self.hist = []
    def name_pool(self, X, Y, rng):
        before = self.namings; super().name_pool(X, Y, rng)
        if self.namings != before: self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []
    def commission(self, j, xs, ys, gs, rng=None):
        if j == 0 or self.name == 'final_full':
            self.bank.commission(j, xs, ys, gs); self.pool_x, self.pool_y, self.nov = [], [], []
            self._prop(); self._after_commission(xs, ys, gs); return
        if self.name == 'final':
            if self.det.onset is not None:
                X, Y = self._since(self.det.onset)
                if len(X) >= 4 * self.n: self.name_pool(X, Y, rng); self.pool_x, self.pool_y = [], []; return
            V1.FinalRunner.commission(self, j, xs, ys, gs, rng); self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []
    def step(self, x, ytrue, rng=None):
        self._prop(); p, w = self.predict(x); pred = p.argmax(1)
        self.bank.observe(x, w); self._prop(); owner = w.argmax(1)
        for j, m in enumerate(self.bank.mods):     # C1 calibration: first 200 windows the labelled module owns as majority router
            if m.anchored and j < w.shape[1]:
                if not hasattr(m, 'own_r'): m.own_r = []
                t = (owner == j) & (w[:, j] >= 0.5)
                if t.any() and len(m.own_r) < 200: m.own_r += list(m.dmin(x[t]))[:200 - len(m.own_r)]
        self.hist = (self.hist + [(self.t + i + 1, v, yy) for i, (v, yy) in enumerate(zip(x, ytrue))])[-2000:]
        self.pool_x = (self.pool_x + list(x))[-2000:]; self.pool_y = (self.pool_y + list(ytrue))[-2000:]
        self.t += len(x); self.det.update(x, self.t, self.anchored())
        if self.name == 'final_auto' and self.det.shifting and self.t - self.det.onset >= self.npool:
            X, Y = self._since(self.det.onset)
            if len(X) >= 2 * self.n: self.name_pool(X, Y, rng)
        return pred

class OpenRunner6(V1.OpenRunner, FinalRunner6):
    """Round-1 open-set logic (class masks, fault trigger, class addition) on the v2 base; fault trigger also gated by C2."""
    BASE = dict(closed='final_full', final_full_open='final_full', oracle_new='final_full', final_auto_open='final_auto',
                closed_auto='final_auto')
    def commission(self, j, xs, ys, gs, rng=None):
        V1.OpenRunner.commission(self, j, xs, ys, gs, rng)
        if j == 0 or self.name == 'final_full':
            keep = np.isin(ys, np.flatnonzero(self.anchored()[-1].act)); self._after_commission(xs[keep], ys[keep], gs[keep])
        if not hasattr(self, 'src'): self.src = {}
        self.mask(); self._sync()
    def _sync(self):
        """A class confirmed by the expert in one module is transported to every module that lacks it (same mean-shift
        transport the model uses for unnamed classes): mean_c(m) = mean_c(src) + centroid(m) - centroid(src), centroids over
        classes active in both. Known-class means are never changed."""
        if not self.learn: return
        mods = self.bank.mods
        for c in range(self.n):
            have = [m for m in mods if hasattr(m, 'act') and m.act[c]]
            if not have or len(have) == len(mods): continue
            src = self.src.setdefault(c, (have[0].g.means[c].copy(), have[0]))
            mu, sm = src
            if c == self.F and self.f_learned_after < 0: self.f_learned_after = self.f_seen
            for m in mods:
                if hasattr(m, 'act') and not m.act[c]:
                    common = m.act & sm.act; common[c] = False
                    m.g.means[c] = mu + m.g.means[common].mean(0) - sm.g.means[common].mean(0); m.act[c] = True
                    if hasattr(m, 'mu0'): m.mu0 = m.g.means.copy()
        self.mask()
    def name_pool(self, X, Y, rng):
        V1.OpenRunner.name_pool(self, X, Y, rng); self._sync()
    def step(self, x, ytrue, rng=None):
        if not hasattr(self, 'src'): self.src = {}
        self.mask(); pred = FinalRunner6.step(self, x, ytrue, rng); self.mask()
        anc = [m for m in self.bank.mods if m.anchored]
        novel = np.min(np.column_stack([m.dmin(x) / m.radius() for m in anc]), 1) > 1.0
        if not self.f_active():
            isf = ytrue == self.F; self.f_seen += int(isf.sum()); self.f_flag += int((novel & isf).sum())
            if getattr(self, 'phase', '') != 'uncommissioned':
                self.k_seen += int((~isf).sum()); self.k_flag += int((novel & ~isf).sum())
        self.recent = (self.recent + list(novel))[-2 * self.ntrig:]
        if not self.learn: return pred
        tt = self.t; self.fnov = [(t, v, yy) for t, v, yy in self.fnov if tt - t <= FAULT_H * self.n]
        if not self.det.quiet_ok(): return pred            # candidates are collected only while the bulk fits a module
        self.fnov += [(tt, v, yy) for v, yy in zip(x[novel], ytrue[novel])]
        if len(self.fnov) >= FAULT_MIN and np.mean(self.recent) < 0.5:
            X = np.array([v for _, v, _ in self.fnov]); Y = np.array([yy for _, _, yy in self.fnov])
            kf = int(min(3, max(1, len(X) // 15))); a = V1.kmeans(X, kf, rng) if kf > 1 else np.zeros(len(X), int)
            w = self.bank.weights(X); idx = np.flatnonzero(a == np.bincount(a).argmax()); Z = X[idx]
            D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(10, len(idx) - 1)
            q = idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())] if len(idx) > 1 else idx[0]
            lab = int(Y[q]); self.fault_labels += 1; self.extra_labels += 1
            own = self.bank.mods[int(w[idx].mean(0).argmax())]
            if not own.act[lab]:
                own.g.means[lab] = Z.mean(0); own.act[lab] = True; self.src[lab] = (own.g.means[lab].copy(), own)
                if hasattr(own, 'mu0'): own.mu0 = own.g.means.copy()
                self._sync()
            self.fnov = []; self.mask()
        return pred

V2 = ('final_full', 'final', 'final_auto')
ARMS = list(V2) + ['final_auto_v1', 'lda_bank', 'first_only', 'lda_1shot', 'typiclust2', 'dota']
NF_ARMS = ('closed', 'closed_auto', 'final_full_open', 'final_auto_open', 'oracle_new', 'final_full_open_v1')

def make(a, n, shots):
    if a in V2: return FinalRunner6(a, n, shots)
    if a == 'final_auto_v1': return V1.FinalRunner('final_auto', n, shots)
    return Runner(a, n, shots)

def cl_metrics(A, pre, order):
    T = len(order) - 1; last = order[-1]
    r = dict(A_last=float(np.mean([A[T][e] for e in order])),
             A_avg=float(np.mean([np.mean([A[i][e] for e in order[:i + 1]]) for i in range(T + 1)])),
             BWT=float(np.mean([A[T][e] - A[j][e] for j, e in enumerate(order[:-1])])),
             FGT=float(np.mean([max(A[i][e] for i in range(j, T)) - A[T][e] for j, e in enumerate(order[:-1])])))
    if pre: r['ZS'] = float(np.mean(list(pre.values())))
    return r

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: make(a, n, shots) for a in ARMS}; rng_arms = set(V2) | {'final_auto_v1'}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned', 'recurrence')}
    A = {a: [] for a in ARMS}; pre = {a: {} for a in ARMS}; nrng = np.random.default_rng([shots, 4242])
    def run_stream(cond, lo, hi, phase):
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in range(n)]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b], nrng) if a in rng_arms else arm.step(x[b], y[b])
                stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
    qid = lambda e: np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)])
    score = lambda arm, e: ba(y[qid(e)], arm.predict(x[qid(e)])[0].argmax(1), n)
    for j, cond in enumerate(order):
        if j > 0:
            run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
            for a, arm in arms.items(): pre[a][cond] = score(arm, cond)
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in range(n)])
        ys = np.repeat(np.arange(n), shots); gs = np.tile(np.arange(shots) % 2, n)
        for arm in arms.values(): arm.commission(j, x[sup], ys, gs, rng=np.random.default_rng([j, shots, 99]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a, arm in arms.items(): A[a].append({e: score(arm, e) for e in order[:j + 1]})
    qa = np.concatenate([qid(e) for e in order]); before = {a: arm.labels for a, arm in arms.items()}
    cal = {a: ece(arm.predict(x[qa])[0], y[qa]) for a, arm in arms.items()}
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], 'recurrence')
    out = {}
    for a, arm in arms.items():
        r = dict(cl_metrics(A[a], pre[a], order), ECE=cal[a], labels=int(arm.labels), recurrence_labels=int(arm.labels - before[a]),
                 post_recurrence_ba=float(np.mean([score(arm, e) for e in order])), Amat=[[A[a][i][e] for e in order[:i + 1]] for i in range(len(order))])
        r['final_seen_ba'] = r['A_last']; r['mean_forget'] = r['FGT']
        for ph in ('uncommissioned', 'commissioned', 'recurrence'):
            yy, pp = stream[a, ph]; r[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if getattr(arm, 'confirm_total', 0): r['confirm_rate'] = 100.0 * arm.confirm_hits / arm.confirm_total
        if hasattr(arm, 'namings'): r['namings'] = arm.namings
        if hasattr(arm, 'det'): r['shift_events'] = arm.det.events
        out[a] = r
    return out

def run_newfault(x, y, B, order, shots, rng, n, F):
    arms = {a: (V1.OpenRunner('final_full_open', n, shots, F) if a == 'final_full_open_v1' else OpenRunner6(a, n, shots, F)) for a in NF_ARMS}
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
    for j, cond in enumerate(order):
        cl = classes(j)
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, cl, phase='uncommissioned')
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in cl])
        ys = np.repeat(np.array(cl), shots); gs = np.tile(np.arange(shots) % 2, len(cl))
        for a, arm in arms.items():
            keep = np.ones(len(ys), bool) if a == 'oracle_new' else ys != F
            arm.commission(j, x[sup[keep]], ys[keep], gs[keep], rng=np.random.default_rng([j, shots, 98]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], cl)
        for a, arm in arms.items(): A[a].append({e: ba(y[q_ids(e, kn)], arm.predict(x[q_ids(e, kn)])[0].argmax(1), n) for e in order[:j + 1]})
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], list(range(n)), rec, phase='recurrence')
    out = {}
    for a, arm in arms.items():
        fq = np.concatenate([q_ids(e, [F]) for e in order[2:]]); aq = np.concatenate([q_ids(e, list(range(n))) for e in order[2:]])
        pa = arm.predict(x[aq])[0]; yy, pp = rec[a]; Y_, P_ = np.concatenate(yy), np.concatenate(pp); fr = Y_ == F
        m = cl_metrics(A[a], {}, order); fd = 100.0 * arm.f_flag / max(arm.f_seen, 1)
        out[a] = dict(old_final_ba=m['A_last'], old_forget=m['FGT'], old_BWT=m['BWT'], old_A_avg=m['A_avg'],
                      f_recall=100.0 * float((arm.predict(x[fq])[0].argmax(1) == F).mean()), all_ba_new_conditions=ba(y[aq], pa.argmax(1), n),
                      ECE_new_conditions=ece(pa, y[aq]), f_recall_recurrence=100.0 * float((P_[fr] == F).mean()), labels=int(arm.labels),
                      fault_labels=int(arm.fault_labels), f_detect=fd, WAR=100.0 - fd, false_flag=100.0 * arm.k_flag / max(arm.k_seen, 1),
                      f_windows_before_learned=int(arm.f_learned_after))
    return out

def task(dataset, features, outdir, tid):
    z = np.load(features); x = G.unit(z['features'].astype(np.float64)); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    B = blocks(y, d, conds, n); shots, seed = SHOTS[tid // len(SEEDS)], SEEDS[tid % len(SEEDS)]; res = []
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
    key = lambda r: (r['seed'], r['o']); P = lambda ok: 'PASS' if ok else 'FAIL'
    L = ['FINAL MODEL v2 (round 1b): frozen UniFreq + Gaussian condition-module bank, robust radius (C1) + batch shift detector (C2).',
         'A_last/A_avg/BWT/FGT/ZS from the accuracy matrix (%, balanced accuracy); ECE in %; labels per run; recurrence = 2 old conditions again, unlabelled.']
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
              'k | arm | labels | rec.labels | A_last | A_avg | BWT | FGT | ZS | ECE | recurrence BA | gap closed | namings | shift events']
        for s in SHOTS:
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last')
            for a in ARMS:
                if not len(g(s, a, 'A_last')): continue
                gc = f'{100*(m(s,a,"A_last")-lo)/(hi-lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                L.append(f'{s:2d} | {a:13s} | {m(s,a,"labels"):6.0f} | {m(s,a,"recurrence_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in cols) +
                         f' | {gc} | {m(s,a,"namings"):4.1f} | {m(s,a,"shift_events"):4.1f}')
        L += ['', 'CHECKS: k | hypothesis | detail | verdict']
        for s in SHOTS:
            if not len(g(s, 'final_full', 'A_last')): continue
            d21 = pair(s, 'final_full', 'lda_bank', 'A_last').mean(); fg, bw = m(s, 'final_full', 'FGT'), m(s, 'final_full', 'BWT')
            L.append(f'{s:2d} | H21 | final_full - lda_bank {d21:+.2f} pp, FGT {fg:.2f}, BWT {bw:+.2f} | {P(d21 >= -0.5 and fg <= 1 and bw >= -1)}')
            lo, hi, fb = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last'), m(s, 'final', 'A_last')
            ok = (100 * (fb - lo) / (hi - lo) >= 70) if hi - lo >= 1 else fb >= 99
            gc = f'{100*(fb-lo)/(hi-lo):.0f}% of gap' if hi - lo >= 1 else 'gap < 1 pp'
            L.append(f'{s:2d} | H22 | final {fb:.2f}% ({gc}; labels {m(s,"final","labels"):.0f} vs lda_bank {m(s,"lda_bank","labels"):.0f}) | {P(ok)}')
            rl = g(s, 'final_auto', 'recurrence_labels'); dr = pair(s, 'final_auto', 'final', 'stream_recurrence').mean(); da = pair(s, 'final_auto', 'final', 'A_last').mean()
            L.append(f'{s:2d} | H23 | final_auto: 0 recurrence labels in {int((rl == 0).sum())}/{len(rl)}; recurrence BA vs final {dr:+.2f}; A_last vs final {da:+.2f}; '
                     f'namings/run {m(s,"final_auto","namings"):.1f} (v1 {m(s,"final_auto_v1","namings"):.1f}) | {P((rl == 0).sum() >= 16 and dr >= -2 and da >= -3)}')
            d24 = pair(s, 'final_auto', 'final_auto_v1', 'A_last')
            L.append(f'{s:2d} | H24 | final_auto - final_auto_v1 {d24.mean():+.2f} pp, > 0 in {int((d24 > 0).sum())}/{len(d24)} | ' +
                     (P(d24.mean() >= 2 and (d24 > 0).sum() >= 12) if hi - lo >= 1 else 'n/a (gap < 1 pp)'))
    L += ['', 'NEW-FAULT SCENARIO (fault F hidden until condition 3). k | arm | labels | fault labels | old A_last | old FGT | F recall (cond 3-4) |',
          '   all-class BA (cond 3-4) | ECE (cond 3-4) | F recall in recurrence | WAR % | false flags % | runs that learned F']
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]
        if not R: continue
        L.append(f'--- {ds.upper()} ---'); g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == 'NF:' + a], float)
        m = lambda s, a, k: float(np.mean(g(s, a, k))) if len(g(s, a, k)) else float('nan')
        for s in SHOTS:
            if not len(g(s, 'closed', 'old_final_ba')): continue
            for a in NF_ARMS:
                fw = g(s, a, 'f_windows_before_learned')
                L.append(f'{s:2d} | {a:18s} | {m(s,a,"labels"):5.0f} | {m(s,a,"fault_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in
                         ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'ECE_new_conditions', 'f_recall_recurrence', 'WAR', 'false_flag')) +
                         f' | {int((fw >= 0).sum())}/{len(fw)}')
            for h, a, ref in (('H25', 'final_full_open', 'closed'), ('H26', 'final_auto_open', 'closed_auto')):
                ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= 1
                      and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
                L.append(f'{s:2d} | {h} | {a}: F recall {m(s,a,"f_recall"):.1f}%, fault labels {m(s,a,"fault_labels"):.1f}, old FGT {m(s,a,"old_forget"):.2f}, '
                         f'old A_last vs {ref} {m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
            w2, w1 = m(s, 'final_full_open', 'WAR'), m(s, 'final_full_open_v1', 'WAR')
            L.append(f'{s:2d} | H27 | WAR robust radius {w2:.1f}% vs round-1 radius {w1:.1f}% | {P(w2 <= w1 - 20)}')
    L += ['', 'Limits: expert answers assumed correct; one recording per class/condition (MCC5, CWRU); PU classes are bearing IDs;',
          'CWRU may be in UniFreq pretraining; the 18 paired runs share data, so no t-intervals; metric names to be matched to DiagConTA.']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        import shutil, time; scale = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
        shutil.rmtree('/tmp/c6_out', ignore_errors=True)
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(4):
            shift = r.normal(size=D) * scale; rot = r.normal(size=(n, D)) * 0.4 * scale
            for k in range(n): X.append(cls[k] + shift + rot[k] + 2.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c6_pu.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda6 as M; M.ORDERS = 1; t0 = time.time(); M.task('pu', '/tmp/c6_pu.npz', '/tmp/c6_out', 0); print('seconds', time.time() - t0); M.summary('/tmp/c6_out')
