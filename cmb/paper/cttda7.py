"""FINAL EXPERIMENT (FX): Condition-Module Bank (CMB) for continual test-time domain adaptation (CTTDA) on a frozen UniFreq
foundation model. PU, CWRU, MCC5 (vibration features) and MCC5-order (order-domain features), one submission.

PREREGISTERED (2026-11-13, after round 1b (run finalmodel2.yi2oiW), before any run of this file). Constants fixed here; not
tuned on target data. Protocol identical to rounds 1 and 1b (same seeds, condition orders, blocks, k in {5,10,20}, 18 runs
per k, recurrence phase, new-fault scenario), so all three rounds are directly comparable.

TARGETS. Primary endpoints = proposal Objective 1 (few-shot, forgetting-free continual adaptation with a frozen backbone and
compact modules) and Objective 2 (label-efficient online adaptation from the unlabelled stream). Secondary endpoint =
Objective 3 (open-set safety: a novel fault class is flagged and learned, not absorbed).

MODEL (unchanged from round 1b unless stated): frozen UniFreq-tiny encoder (256-D) -> Condition-Module Bank: one LDA module
(class means + shared Ledoit-Wolf covariance) per condition, likelihood router (softmax of log-likelihood / 16), router-
weighted posterior mixture. Provisional label-free modules (EM-refined) between labelled events. Robust novelty radius
(median + 3 x 1.4826 x MAD of majority-owned window distances). Median-statistic drift detector (z > 5 twice, W = max(64,4C)).
Active labelling ("naming"): k-means on the post-onset pool, one query (most typical window) per cluster, proposal shown for
confirmation. Novel-class transport across modules.
CHANGES IN FX (each from a measured round-1b result):
 X1 Fault-query selection (Obj 3). Round 1b: 6.4-7.8% false-alarm rate (FAR) on PU, so known-class outliers made up about
    half of the fault candidates; the trigger queried the LARGEST of <= 3 k-means clusters -> 7-11 fault queries per run,
    query precision low, contaminated novel-class prototype (31-34% recall vs 97-99% oracle). FX:
    (a) centroid-novelty ranking: min(6, max(2, n/6)) k-means clusters, size >= 4; query the cluster whose CENTROID is farthest
        (squared Mahalanobis, active classes) from the owning module. Per-window noise of scattered known-class outliers
        averages out in a centroid; a novel class's offset does not.
    (b) exponential query back-off: trigger at 12 eligible candidates (round 1b: 20 raw candidates, too many for one
        condition's supply once onset windows are excluded); after an answer naming an already-known class the threshold
        doubles (12 -> 24 -> ... -> 96); reset to 12 when a novel class is confirmed. Bounds wasted queries.
    (c) the novel-class prototype is the mean of the selected cluster only.
    (d) eligibility delay: a candidate counts only after a full detector window W has passed without a drift alarm; when
        an alarm fires, candidates from the preceding W windows are discarded (they belong to the condition change).
    (e) back-off decay: the threshold returns to 12 once 40 x C settled windows pass without a wasted query.
    (d) and (e) were added after the synthetic self-test showed one early wasted query (at a condition onset, before the
    drift alarm) permanently raising the threshold; they were fixed before any real-data run.
    (f) candidates are also collected while a freshly commissioned or named module calibrates (no drift can be in progress
        then); round 1b excluded that phase, which starved the trigger of novel-class windows in the self-test.
    (g) candidate ages (expiry 40 x C, eligibility delay W, back-off decay) are counted on a settled-time clock that only
        advances while no drift is in progress, so long drift phases at condition changes do not expire valid candidates.
 X2 Equal-budget arm (Obj 2): CMB-AL-Op-1q = operator-triggered active labelling with 1 query per class (C clusters), the
    same budget as Rand-1shot (one random labelled window per class per new condition).
 D1 Diagnostic (Obj 1): router assignment accuracy (RAA) = % of query windows of condition j whose highest router weight is
    on the module created for condition j (labelled or named); measured after the last condition. Tests whether label-light
    forgetting at k = 5 (round 1b: 2.5-3.1 pp on PU) is routing interference rather than parameter overwrite.
ARMS (technical name = code name): see GLOSSARY below. Round-1 and round-1b variants run in the same tasks as ablations.
METRICS from the accuracy matrix A[i][j] (balanced accuracy of condition j's queries after stage i):
  A_last = mean_j A[T][j]; A_avg (average incremental accuracy) = mean_i mean_{j<=i} A[i][j];
  BWT (backward transfer) = mean_{j<T} (A[T][j] - A[j][j]); FGT (forgetting) = mean_{j<T} (max_{i<T} A[i][j] - A[T][j]);
  ZS (pre-adaptation accuracy) = mean_j BA of condition j after its unlabelled stream, before commissioning;
  ECE (expected calibration error, 15 bins); RAA; labels (every expert answer, confirmations included).
  Open set: novel-class recall; WAR (wrongful-adaptation rate) = % of novel-class windows seen before the class is learned
  that were accepted as a known class; FAR (false-alarm rate) = % of known-class windows flagged novel (commissioned phases);
  QP (fault-query precision) = % of fault queries whose answer is a not-yet-known class.
HYPOTHESES (per dataset and k; "gap" = Ref-LDA - Source-only A_last; gap-based checks are n/a when gap < 1 pp):
 PRIMARY, Objective 1
  P1 CMB-FS: A_last >= Ref-LDA - 0.5 pp, FGT <= 1 pp, BWT >= -1 pp.
  P2 Label-light modes CMB-AL-Op and CMB-AL-Drift: FGT <= 1 pp each.
 PRIMARY, Objective 2
  P3 CMB-AL-Op closes >= 70% of the gap.
  P4 CMB-AL-Drift: 0 recurrence labels in >= 16/18 runs, recurrence-stream BA >= CMB-AL-Op - 2 pp, A_last >= CMB-AL-Op - 3 pp.
  P5 Equal budget vs TypiClust-2q: CMB-AL-Op - TypiClust-2q A_last mean >= +1 pp and > 0 in >= 12/18 runs.
  P6 Equal budget vs Rand-1shot: CMB-AL-Op-1q A_last >= Rand-1shot - 1 pp (non-inferiority).
 SECONDARY, Objective 3 (new-fault scenario)
  S1 OSR-FS: novel recall >= 80%, <= 6 fault queries, old-class FGT <= 1 pp, old-class A_last >= Closed-FS - 1 pp, WAR <= 20%.
  S2 OSR-Drift vs Closed-Drift: novel recall >= 80%, <= 6 fault queries, old-class FGT <= Closed-Drift FGT + 0.5 pp (label-light
     forgetting itself is tested by P2; S2 isolates the cost of fault handling), old-class A_last >= Closed-Drift - 1 pp,
     WAR <= 20%.
  S3 WAR(OSR-FS) <= WAR(OSR-FS R1) - 20 pp.
  S4 QP(OSR-FS) >= 50%.
  D1 (RAA) and ECE are reported without hypotheses.
Reported as measured; no post-hoc changes of thresholds, constants or arms.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, STREAM, SUPPORT, QUERY
from cttda2 import LDAModule, SHOTS, SEEDS, ORDERS, LENGTH
from cttda4 import Runner
import cttda5 as V1
import cttda6 as R1B
from cttda6 import ece, cl_metrics, FAULT_H, FAULT_MIN

BACKOFF_MAX, MIN_CLUSTER, FX_MIN = 8, 4, 12

class FinalRunner7(R1B.FinalRunner6):
    """CMB with active labelling; cpc = queries (clusters) per class at a naming event."""
    def __init__(self, name, n, shots, cpc=2):
        super().__init__(name, n, shots); self.cpc = cpc
    def name_pool(self, X, Y, rng):
        before = self.namings; n = self.n; nc = min(self.cpc * n, len(X) // 2)
        if nc >= 2:
            a = V1.kmeans(X, nc, rng); yp = np.empty(len(X), int)
            anc = self.anchored(); ref = anc[int(np.argmax([m.loglik(X).mean() for m in anc]))]
            shifted = G.Gaussian(ref.g.means + (X.mean(0) - ref.g.means.mean(0)), ref.g.cov); post = G.softmax(shifted.class_scores(X))
            for c in np.unique(a):
                idx = np.flatnonzero(a == c); Z = X[idx]
                if len(idx) > 1:
                    D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(20, len(idx) - 1)
                    q = idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())]
                else: q = idx[0]
                yp[idx] = Y[q]; self.extra_labels += 1
                self.confirm_total += 1; self.confirm_hits += int(post[idx].mean(0).argmax() == Y[q])
            resp = G.onehot(yp, n); named = resp.sum(0) > 0
            g, _ = G.fit_gaussian(X, resp)
            means = ref.g.means + (X.mean(0) - ref.g.means.mean(0)); means[named] = g.means[named]
            m = LDAModule(means, gauss_ref=g, q=ref.radius()); m.anchored = True; m.own_d = []
            self.bank.mods = anc + [m]; self.bank.buffer = []; self.namings += 1
        if self.namings != before: self._prop(); self.det.reset(self.anchored()[-1]); self.hist = []

class OpenRunner7(R1B.OpenRunner6, FinalRunner7):
    """Open-set CMB; X1 fault-query selection (centroid-novelty ranking + exponential back-off)."""
    def step(self, x, ytrue, rng=None):
        if not hasattr(self, 'src'): self.src = {}
        if not hasattr(self, 'backoff'): self.backoff = 1; self.fq_hits = 0; self.last_waste = -10 ** 9; self.st = 0
        self.mask(); pred = R1B.FinalRunner6.step(self, x, ytrue, rng); self.mask()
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

# ---- arms: technical name -> constructor ----
TECH = {'final_full': 'CMB-FS', 'final': 'CMB-AL-Op', 'final_1q': 'CMB-AL-Op-1q', 'final_auto': 'CMB-AL-Drift',
        'final_auto_v1': 'CMB-AL-Nov (R1)', 'lda_bank': 'Ref-LDA', 'first_only': 'Source-only', 'lda_1shot': 'Rand-1shot',
        'typiclust2': 'TypiClust-2q', 'dota': 'DOTA+Ref',
        'closed': 'Closed-FS', 'closed_auto': 'Closed-Drift', 'final_full_open': 'OSR-FS', 'final_auto_open': 'OSR-Drift',
        'oracle_new': 'Oracle-OSR', 'final_full_open_r1b': 'OSR-FS (R1b)', 'final_full_open_v1': 'OSR-FS (R1)'}
GLOSSARY = [
 'CMB-FS        Condition-Module Bank, few-shot supervised commissioning (k labels/class) of every condition',
 'CMB-AL-Op     CMB + active labelling of each new condition, operator-triggered, 2 queries/class (typicality sampling)',
 'CMB-AL-Op-1q  as CMB-AL-Op with 1 query/class (equal budget to Rand-1shot)',
 'CMB-AL-Drift  CMB + active labelling triggered by the median-statistic drift detector (no operator)',
 'CMB-AL-Nov(R1) round-1 autonomous variant: per-window novelty-density trigger, p99 radius (ablation)',
 'Ref-LDA       reference: LDA bank with k labels/class in every condition (upper bound of the protocol)',
 'Source-only   only the first condition labelled; no adaptation (lower bound)',
 'Rand-1shot    k labels/class first condition, then 1 random labelled window/class per new condition',
 'TypiClust-2q  TypiClust (ICML 2022) naming, 2 queries/class, round-1 pool (naming baseline)',
 'DOTA+Ref      Ref-LDA + DOTA (NeurIPS 2025) online distribution update with uncertainty feedback',
 'Closed-FS / Closed-Drift   closed-set twins of OSR-FS / OSR-Drift (same labels, cannot learn a novel class)',
 'OSR-FS / OSR-Drift         open-set recognition variants: novel-fault detection, query, class addition + transport',
 'Oracle-OSR    novel class labelled at commissioning of conditions 3-4 (upper bound for the open set)',
 'OSR-FS (R1b) / OSR-FS (R1) round-1b fault trigger / round-1 open-set model (ablations)']
V7 = {'final_full': ('final_full', 2), 'final': ('final', 2), 'final_1q': ('final', 1), 'final_auto': ('final_auto', 2)}
ARMS = list(V7) + ['final_auto_v1', 'lda_bank', 'first_only', 'lda_1shot', 'typiclust2', 'dota']
NF_ARMS = ('closed', 'closed_auto', 'final_full_open', 'final_auto_open', 'oracle_new', 'final_full_open_r1b', 'final_full_open_v1')

def make(a, n, shots):
    if a in V7: return FinalRunner7(V7[a][0], n, shots, cpc=V7[a][1])
    if a == 'final_auto_v1': return V1.FinalRunner('final_auto', n, shots)
    return Runner(a, n, shots)

def make_nf(a, n, shots, F):
    if a == 'final_full_open_v1': return V1.OpenRunner('final_full_open', n, shots, F)
    if a == 'final_full_open_r1b': return R1B.OpenRunner6('final_full_open', n, shots, F)
    return OpenRunner7(a, n, shots, F)

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: make(a, n, shots) for a in ARMS}; rng_arms = set(V7) | {'final_auto_v1'}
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
        for a in V7:                                   # D1: tag modules created during stage j with condition j
            for m in arms[a].anchored():
                if not hasattr(m, 'cond'): m.cond = cond
        for a, arm in arms.items(): A[a].append({e: score(arm, e) for e in order[:j + 1]})
    qa = np.concatenate([qid(e) for e in order]); before = {a: arm.labels for a, arm in arms.items()}
    cal = {a: ece(arm.predict(x[qa])[0], y[qa]) for a, arm in arms.items()}
    raa = {}
    for a in V7:
        mods = arms[a].bank.mods; r = []
        for e in order:
            wq = arms[a].bank.weights(x[qid(e)]); r.append(100.0 * np.mean([getattr(mods[i], 'cond', None) == e for i in wq.argmax(1)]))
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
        if hasattr(arm, 'det'): r['shift_events'] = arm.det.events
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
                      QP=(100.0 * getattr(arm, 'fq_hits', 0) / arm.fault_labels) if arm.fault_labels and hasattr(arm, 'fq_hits') else float('nan'),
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
    key = lambda r: (r['seed'], r['o']); P = lambda ok: 'PASS' if ok else 'FAIL'; NA = 'n/a (gap < 1 pp)'
    L = ['FINAL EXPERIMENT (FX): Condition-Module Bank (CMB) on frozen UniFreq-tiny features; continual test-time domain adaptation.',
         'Primary endpoints: Objective 1 (few-shot, forgetting-free) and Objective 2 (label-efficient online adaptation). Secondary: Objective 3 (open set).',
         'Balanced accuracy (BA, %) on held-out query windows; 3 seeds x 6 condition orders = 18 runs per k; values are means over runs.', '', 'GLOSSARY'] + ['  ' + g for g in GLOSSARY] + [
         '  Metrics: A_last final mean BA | A_avg average incremental accuracy | BWT backward transfer | FGT forgetting | ZS BA on a new condition',
         '  before its labels | ECE expected calibration error | RAA router assignment accuracy (old conditions) | rec.labels labels during',
         '  recurrence | gap closed = (arm - Source-only)/(Ref-LDA - Source-only) | WAR wrongful-adaptation rate | FAR false-alarm rate | QP query precision']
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
                L.append(f'{s:2d} | {TECH[a]:16s} | {m(s,a,"labels"):6.0f} | {m(s,a,"recurrence_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in cols) +
                         f' | {gc} | {m(s,a,"RAA_old"):5.1f} | {m(s,a,"namings"):4.1f}')
        L += ['', 'PRIMARY CHECKS (Objectives 1 and 2): k | check | detail | verdict']
        for s in SHOTS:
            if not len(g(s, 'final_full', 'A_last')): continue
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last'); gap = hi - lo >= 1
            d1 = pair(s, 'final_full', 'lda_bank', 'A_last').mean(); fg, bw = m(s, 'final_full', 'FGT'), m(s, 'final_full', 'BWT')
            L.append(f'{s:2d} | P1 Obj1 | CMB-FS - Ref-LDA {d1:+.2f} pp, FGT {fg:.2f}, BWT {bw:+.2f} | {P(d1 >= -0.5 and fg <= 1 and bw >= -1)}')
            f2a, f2b = m(s, 'final', 'FGT'), m(s, 'final_auto', 'FGT')
            L.append(f'{s:2d} | P2 Obj1 | FGT CMB-AL-Op {f2a:.2f}, CMB-AL-Drift {f2b:.2f} (RAA old conditions {m(s,"final","RAA_old"):.1f}% / {m(s,"final_auto","RAA_old"):.1f}%; '
                     f'CMB-FS {m(s,"final_full","RAA_old"):.1f}%) | {P(f2a <= 1 and f2b <= 1)}')
            fb = m(s, 'final', 'A_last')
            L.append(f'{s:2d} | P3 Obj2 | CMB-AL-Op {fb:.2f}% = ' + (f'{100*(fb-lo)/(hi-lo):.0f}% of gap' if gap else 'gap < 1 pp') +
                     f' with {m(s,"final","labels"):.0f} labels (Ref-LDA {m(s,"lda_bank","labels"):.0f}) | {P((100*(fb-lo)/(hi-lo) >= 70) if gap else fb >= 99)}')
            rl = g(s, 'final_auto', 'recurrence_labels'); dr = pair(s, 'final_auto', 'final', 'stream_recurrence').mean(); da = pair(s, 'final_auto', 'final', 'A_last').mean()
            L.append(f'{s:2d} | P4 Obj2 | CMB-AL-Drift: 0 recurrence labels in {int((rl == 0).sum())}/{len(rl)}; recurrence BA {dr:+.2f}; A_last {da:+.2f} vs CMB-AL-Op; '
                     f'{m(s,"final_auto","namings"):.1f} namings/run | {P((rl == 0).sum() >= 16 and dr >= -2 and da >= -3)}')
            d5 = pair(s, 'final', 'typiclust2', 'A_last')
            L.append(f'{s:2d} | P5 Obj2 | CMB-AL-Op - TypiClust-2q {d5.mean():+.2f} pp, > 0 in {int((d5 > 0).sum())}/{len(d5)} (labels {m(s,"final","labels"):.0f} vs '
                     f'{m(s,"typiclust2","labels"):.0f}) | ' + (P(d5.mean() >= 1 and (d5 > 0).sum() >= 12) if gap else NA))
            d6 = pair(s, 'final_1q', 'lda_1shot', 'A_last')
            L.append(f'{s:2d} | P6 Obj2 | CMB-AL-Op-1q - Rand-1shot {d6.mean():+.2f} pp, > 0 in {int((d6 > 0).sum())}/{len(d6)} (labels {m(s,"final_1q","labels"):.0f} vs '
                     f'{m(s,"lda_1shot","labels"):.0f}) | ' + (P(d6.mean() >= -1) if gap else NA))
            da1 = pair(s, 'final_auto', 'final_auto_v1', 'A_last').mean()
            L.append(f'{s:2d} | ablation | CMB-AL-Drift - CMB-AL-Nov(R1) {da1:+.2f} pp (drift detector vs novelty-density trigger) | report')
    L += ['', 'SECONDARY (Objective 3, novel fault F hidden until condition 3). k | arm | labels | fault queries | old A_last | old FGT | novel recall |',
          '   all-class BA (cond 3-4) | ECE (cond 3-4) | novel recall in recurrence | WAR % | FAR % | QP % | runs that learned F']
    for ds in dss:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]
        if not R: continue
        L.append(f'--- {ds.upper()} ---'); g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == 'NF:' + a], float)
        m = lambda s, a, k: float(np.nanmean(g(s, a, k))) if len(g(s, a, k)) and not np.all(np.isnan(g(s, a, k))) else float('nan')
        for s in SHOTS:
            if not len(g(s, 'closed', 'old_final_ba')): continue
            for a in NF_ARMS:
                fw = g(s, a, 'f_windows_before_learned')
                L.append(f'{s:2d} | {TECH[a]:13s} | {m(s,a,"labels"):5.0f} | {m(s,a,"fault_labels"):4.1f} | ' + ' | '.join(f'{m(s,a,k):6.2f}' for k in
                         ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'ECE_new_conditions', 'f_recall_recurrence', 'WAR', 'false_flag', 'QP')) +
                         f' | {int((fw >= 0).sum())}/{len(fw)}')
            a, ref = 'final_full_open', 'closed'
            ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= 1 and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
            L.append(f'{s:2d} | S1 Obj3 | OSR-FS: recall {m(s,a,"f_recall"):.1f}%, {m(s,a,"fault_labels"):.1f} queries, old FGT {m(s,a,"old_forget"):.2f}, old A_last vs Closed-FS '
                     f'{m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
            a, ref = 'final_auto_open', 'closed_auto'
            ok = (m(s, a, 'f_recall') >= 80 and m(s, a, 'fault_labels') <= 6 and m(s, a, 'old_forget') <= m(s, ref, 'old_forget') + 0.5
                  and m(s, a, 'old_final_ba') >= m(s, ref, 'old_final_ba') - 1 and m(s, a, 'WAR') <= 20)
            L.append(f'{s:2d} | S2 Obj3 | OSR-Drift: recall {m(s,a,"f_recall"):.1f}%, {m(s,a,"fault_labels"):.1f} queries, old FGT {m(s,a,"old_forget"):.2f} (twin {m(s,ref,"old_forget"):.2f}), '
                     f'old A_last vs Closed-Drift {m(s,a,"old_final_ba")-m(s,ref,"old_final_ba"):+.2f}, WAR {m(s,a,"WAR"):.1f}% | {P(ok)}')
            w2, w1 = m(s, 'final_full_open', 'WAR'), m(s, 'final_full_open_v1', 'WAR')
            L.append(f'{s:2d} | S3 Obj3 | WAR OSR-FS {w2:.1f}% vs OSR-FS (R1) {w1:.1f}% | {P(w2 <= w1 - 20)}')
            qp = m(s, 'final_full_open', 'QP')
            L.append(f'{s:2d} | S4 Obj3 | QP OSR-FS {qp:.1f}% (R1b trigger: {m(s,"final_full_open_r1b","fault_labels"):.1f} queries, recall {m(s,"final_full_open_r1b","f_recall"):.1f}%) | {P(qp >= 50)}')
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
        import shutil, time; scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; heavy = len(sys.argv) > 3 and sys.argv[3] == 'heavy'
        shutil.rmtree('/tmp/c7_out', ignore_errors=True)
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(4):
            shift = r.normal(size=D) * scale; rot = r.normal(size=(n, D)) * 0.4 * scale
            for k in range(n):
                noise = (r.standard_t(3, size=(100, D)) / np.sqrt(3)) if heavy else r.normal(size=(100, D))
                X.append(cls[k] + shift + rot[k] + 2.0 * noise); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c7_pu.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda7 as M; M.ORDERS = 1; t0 = time.time(); M.task('pu', '/tmp/c7_pu.npz', '/tmp/c7_out', 0); print('seconds', time.time() - t0); M.summary('/tmp/c7_out')
