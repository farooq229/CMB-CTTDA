"""FINAL MODEL study: frozen UniFreq + Gaussian condition-module bank, covering both objectives.

PREREGISTERED (2026-11-12, before any run of this file). gcm_core.CONFIG unchanged. Protocol as cttda4 (4 conditions per
run; per condition: unlabelled stream windows 0-19, commissioning point, stream windows 20-39, queries 70-99 of every
visited condition; k in {5,10,20} x seeds {0,1,2} x 6 orders), PLUS a recurrence phase after the 4th condition: windows
0-39 of the 1st and 2nd conditions are streamed again, unlabelled, with no commissioning.
FINAL MODEL (three operating modes of one system):
  final_full : labelled conditions -> Gaussian/LDA module (k labels/class); between labels, label-free provisional modules
               (em_new: novelty radius calibrated label-free, EM per-class means, online MAP updates).        [Objective 1]
  final      : condition 1 commissioned with k labels/class; each later condition is NAMED at its commissioning point:
               windows since the last naming that no labelled module explains are clustered (2 clusters per class),
               the most typical window per cluster is shown to the expert WITH a proposed name (confirm or correct),
               a module is fitted from the pseudo-labelled windows; provisional modules are then dropped.      [Objective 2]
  final_auto : as final, but no external commissioning after condition 1: the system itself triggers naming when
               max(64, 8C) novel windows accumulate within 2x that many recent windows; it never asks on known conditions.
Baselines: lda_bank (k labels/class each condition), first_only, lda_1shot (1 label/class, class-balanced oracle sampling),
  typiclust2 (naming without provisional modules), dota (NeurIPS 2025, with k labels/class).
Hypotheses (per dataset, every k):
  H15 final_full final seen BA >= lda_bank - 0.5 pp and mean forgetting <= 1 pp.
  H16 final closes >= 70% of the first_only -> lda_bank gap (if gap >= 1 pp), else final seen BA >= 99%.
  H17 final_auto asks for 0 labels during recurrence in >= 16/18 runs and its recurrence stream BA >= lda_bank's - 2 pp.
  H18 final_auto final seen BA >= final - 3 pp.
NEW-FAULT SCENARIO (same seeds/orders/k): one non-healthy fault class F (seeded per run) is absent from conditions 1-2 and
  appears from condition 3 on (streams, queries and the recurrence phase). Nobody knows F in advance: commissioning labels
  cover known classes only, except oracle_new. Classes are masked per module (a module only scores classes it has seen).
  closed          : final_full, never learns F (current closed-set behaviour).
  final_full_open : final_full + fault trigger: >= 30 windows outside every labelled module's radius (distances to the
                    module's ACTIVE classes), while < 50% of recent windows are novel (otherwise it is a condition change),
                    are clustered (1 cluster per 15 windows, max 3); the most typical window of the LARGEST cluster goes to
                    the expert (1 label per trigger); an unknown answer adds the class to the owning module only (existing
                    class means untouched). False-flag rate is counted only where the condition already has a module.
  final_auto_open : final_auto + the same fault trigger (new conditions are named autonomously; F can also be named there).
  oracle_new      : final_full whose commissioning of conditions 3-4 includes F with k labels (upper bound).
  H19 final_auto_open: F recall on queries of conditions 3-4 >= 80% with <= 6 extra fault-labels per run, old-class mean
      forgetting <= 1 pp, and old-class final BA >= closed - 1 pp.
  H20 final_full_open: same criteria as H19.
Reported as measured; no post-hoc promotion.
"""
import os, sys, json, socket, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gcm_core as G
from mcc5_study import ba, blocks, STREAM, SUPPORT, QUERY
from cttda2 import Bank, LDAModule, SHOTS, SEEDS, ORDERS, LENGTH
from cttda4 import Runner, kmeans

FINAL = ('final_full', 'final', 'final_auto')
ARMS = list(FINAL) + ['lda_bank', 'first_only', 'lda_1shot', 'typiclust2', 'dota']

class FinalRunner:
    def __init__(self, name, n, shots):
        self.name, self.n = name, n; self.bank = Bank('em_new', n, shots)
        self.extra_labels = 0; self.confirm_hits = 0; self.confirm_total = 0; self.namings = 0
        self.pool_x, self.pool_y = [], []; self.nov = []; self.t = 0
        self.ntrig = max(64, 8 * n)
    @property
    def labels(self): return self.bank.labels + self.extra_labels
    def anchored(self): return [m for m in self.bank.mods if m.anchored]
    def predict(self, x):
        w = self.bank.weights(x); p = sum(w[:, [j]] * G.softmax(m.scores(x)) for j, m in enumerate(self.bank.mods)); return p, w
    def name_pool(self, X, Y, rng):
        n = self.n; nc = min(2 * n, len(X) // 2)
        if nc < 2: return
        a = kmeans(X, nc, rng); yp = np.empty(len(X), int)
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
    def commission(self, j, xs, ys, gs, rng=None):
        if j == 0 or self.name == 'final_full':
            self.bank.commission(j, xs, ys, gs); self.pool_x, self.pool_y, self.nov = [], [], []; return
        if self.name == 'final':
            X, Y = np.array(self.pool_x), np.array(self.pool_y)
            un = np.min(np.column_stack([m.dmin(X) / m.radius() for m in self.anchored()]), 1) > 1.0
            if un.sum() >= 2 * self.n: X, Y = X[un], Y[un]
            self.name_pool(X, Y, rng); self.pool_x, self.pool_y = [], []
    def step(self, x, ytrue, rng=None):
        p, w = self.predict(x); pred = p.argmax(1)
        self.bank.observe(x, w)                     # em_new: memory, label-free radius calibration, provisional modules
        self.pool_x = (self.pool_x + list(x))[-2000:]; self.pool_y = (self.pool_y + list(ytrue))[-2000:]
        if self.name == 'final_auto':
            self.t += len(x)
            novel = np.min(np.column_stack([m.dmin(x) / m.radius() for m in self.anchored()]), 1) > 1.0
            self.nov = [(t, v, yy) for t, v, yy in self.nov if self.t - t <= 2 * self.ntrig] + [(self.t, v, yy) for v, yy in zip(x[novel], ytrue[novel])]
            if len(self.nov) >= self.ntrig:
                self.name_pool(np.array([v for _, v, _ in self.nov]), np.array([yy for _, _, yy in self.nov]), rng); self.nov = []
        return pred

class OpenRunner(FinalRunner):
    BASE = dict(closed='final_full', final_full_open='final_full', oracle_new='final_full', final_auto_open='final_auto')
    def __init__(self, name, n, shots, F):
        super().__init__(self.BASE[name], n, shots); self.open_name = name; self.F = F
        self.learn = name.endswith('_open'); self.fnov = []; self.recent = []; self.fault_labels = 0
        self.f_seen = 0; self.f_flag = 0; self.k_seen = 0; self.k_flag = 0; self.f_learned_after = -1
    def f_active(self): return any(getattr(m, 'act', np.zeros(self.n, bool))[self.F] for m in self.bank.mods)
    def mask(self):
        anc = [m for m in self.bank.mods if hasattr(m, 'act')]
        for m in self.bank.mods:
            if not hasattr(m, 'act'):
                m.act = (anc[int(np.argmin([np.linalg.norm(a.g.means.mean(0) - m.g.means.mean(0)) for a in anc]))].act.copy()
                         if anc else np.ones(self.n, bool))
            m.g.log_prior = np.where(m.act, -np.log(max(m.act.sum(), 1)), -np.inf)
            m.dmin = (lambda xx, mm=m: mm.g.mahalanobis(xx)[:, mm.act].min(1))   # distances to ACTIVE classes only
    def predict(self, x):
        self.mask(); return super().predict(x)
    def commission(self, j, xs, ys, gs, rng=None):
        if j == 0 or self.name == 'final_full':             # labelled module over the classes present (others masked)
            present = np.unique(ys); ymap = np.searchsorted(present, ys)
            d = G.logo_distances(xs, ymap, gs, len(present))
            g, _ = G.fit_gaussian(xs, G.onehot(ys, self.n))
            m = LDAModule(g.means, gauss_ref=g, q=float(np.quantile(d, G.CONFIG['novelty_quantile']))); m.anchored = True; m.own_d = []
            m.act = np.bincount(ys, minlength=self.n) > 0
            b = self.bank; b.mods = [mm for mm in b.mods if mm.anchored] + [m]; b.labels += len(ys); b.memory = []
            self.pool_x, self.pool_y, self.nov = [], [], []
        else:
            super().commission(j, xs, ys, gs, rng)
        self.mask()
    def name_pool(self, X, Y, rng):
        n_before = len(self.bank.mods); super().name_pool(X, Y, rng)
        if len(self.bank.mods) != n_before or (self.bank.mods and not hasattr(self.bank.mods[-1], 'act')):
            m = self.bank.mods[-1]; anc = [a for a in self.bank.mods[:-1] if hasattr(a, 'act')]
            m.act = (anc[0].act.copy() if anc else np.ones(self.n, bool)) | (np.bincount(Y, minlength=self.n) > 0)
            if not self.learn: m.act[self.F] = False
        self.mask()
    def step(self, x, ytrue, rng=None):
        self.mask(); pred = super().step(x, ytrue, rng); self.mask()
        anc = [m for m in self.bank.mods if m.anchored]
        dn = np.min(np.column_stack([m.dmin(x) / m.radius() for m in anc]), 1); novel = dn > 1.0
        if not self.f_active():
            isf = ytrue == self.F; self.f_seen += int(isf.sum()); self.f_flag += int((novel & isf).sum())
            if getattr(self, 'phase', '') != 'uncommissioned':   # false flags only where the condition already has a module
                self.k_seen += int((~isf).sum()); self.k_flag += int((novel & ~isf).sum())
        self.recent = (self.recent + list(novel))[-2 * self.ntrig:]
        if not self.learn: return pred
        self.fnov = (self.fnov + [(v, yy) for v, yy in zip(x[novel], ytrue[novel])])[-200:]
        if len(self.fnov) >= 30 and np.mean(self.recent) < 0.5:
            X = np.array([v for v, _ in self.fnov]); Y = np.array([yy for _, yy in self.fnov])
            kf = int(min(3, max(1, len(X) // 15))); a = kmeans(X, kf, rng) if kf > 1 else np.zeros(len(X), int)
            w = self.bank.weights(X); big = np.bincount(a).argmax()     # one query per trigger: largest novel cluster
            for c in [big]:
                idx = np.flatnonzero(a == c); Z = X[idx]
                D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(10, len(idx) - 1)
                q = idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())] if len(idx) > 1 else idx[0]
                lab = int(Y[q]); self.fault_labels += 1; self.extra_labels += 1
                own = self.bank.mods[int(w[idx].mean(0).argmax())]
                if not own.act[lab]:                       # expert names a class this module has not seen: add it
                    if lab == self.F and self.f_learned_after < 0: self.f_learned_after = self.f_seen
                    own.g.means[lab] = Z.mean(0); own.act[lab] = True
                    if hasattr(own, 'mu0'): own.mu0 = own.g.means.copy()
            self.fnov = []; self.mask()
        return pred

def run_newfault(x, y, B, order, shots, rng, n, F):
    names = ('closed', 'final_full_open', 'final_auto_open', 'oracle_new')
    arms = {a: OpenRunner(a, n, shots, F) for a in names}; nrng = np.random.default_rng([shots, 4343])
    kn = [k for k in range(n) if k != F]
    def classes(j): return list(range(n)) if j >= 2 else kn
    rec = {a: ([], []) for a in names}; best, fin = {a: {} for a in names}, {a: {} for a in names}
    def run_stream(cond, lo, hi, cl, sink=None, phase='commissioned'):
        for arm in arms.values(): arm.phase = phase
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in cl]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b], nrng)
                if sink is not None: sink[a][0].append(y[b]); sink[a][1].append(p)
    def q_ids(e, cl): return np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in cl])
    for j, cond in enumerate(order):
        cl = classes(j)
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, cl, phase='uncommissioned')
        sup_cl = cl if True else kn
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in sup_cl])
        ys = np.repeat(np.array(sup_cl), shots); gs = np.tile(np.arange(shots) % 2, len(sup_cl))
        for a, arm in arms.items():
            keep = np.ones(len(ys), bool) if a == 'oracle_new' else ys != F
            arm.commission(j, x[sup[keep]], ys[keep], gs[keep], rng=np.random.default_rng([j, shots, 98]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], cl)
        for a, arm in arms.items():
            for e in order[:j + 1]:
                q = q_ids(e, kn); s = ba(y[q], arm.predict(x[q])[0].argmax(1), n)
                best[a][e] = max(best[a].get(e, -1), s); fin[a][e] = s
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], list(range(n)), rec, phase='recurrence')
    out = {}
    for a, arm in arms.items():
        fq = np.concatenate([q_ids(e, [F]) for e in order[2:]]); f_rec = 100.0 * float((arm.predict(x[fq])[0].argmax(1) == F).mean())
        aq = np.concatenate([q_ids(e, list(range(n))) for e in order[2:]])
        yy, pp = rec[a]; Y_, P_ = np.concatenate(yy), np.concatenate(pp); fr = Y_ == F
        out[a] = dict(old_final_ba=float(np.mean([fin[a][e] for e in order])), old_forget=float(np.mean([best[a][e] - fin[a][e] for e in order])),
                      f_recall=f_rec, all_ba_new_conditions=ba(y[aq], arm.predict(x[aq])[0].argmax(1), n),
                      f_recall_recurrence=100.0 * float((P_[fr] == F).mean()), labels=int(arm.labels), fault_labels=int(arm.fault_labels),
                      f_detect=100.0 * arm.f_flag / max(arm.f_seen, 1), false_flag=100.0 * arm.k_flag / max(arm.k_seen, 1),
                      f_windows_before_learned=int(arm.f_learned_after))
    return out

def run_order(x, y, B, order, shots, rng, n):
    arms = {a: (FinalRunner(a, n, shots) if a in FINAL else Runner(a, n, shots)) for a in ARMS}
    stream = {(a, ph): ([], []) for a in ARMS for ph in ('uncommissioned', 'commissioned', 'recurrence')}
    best, final = {a: {} for a in ARMS}, {a: {} for a in ARMS}; rec_labels = {}
    nrng = np.random.default_rng([shots, 4242])
    def run_stream(cond, lo, hi, phase):
        ids = rng.permutation(np.concatenate([B[cond, k][lo:hi] for k in range(n)]))
        for i in range(0, len(ids), 16):
            b = ids[i:i + 16]
            for a, arm in arms.items():
                p = arm.step(x[b], y[b], nrng) if a in FINAL else arm.step(x[b], y[b])
                stream[a, phase][0].append(y[b]); stream[a, phase][1].append(p)
    def score(a, arm, e):
        q = np.concatenate([B[e, k][QUERY[0]:QUERY[1]] for k in range(n)]); return ba(y[q], arm.predict(x[q])[0].argmax(1), n)
    for j, cond in enumerate(order):
        if j > 0: run_stream(cond, STREAM[0], STREAM[0] + 20, 'uncommissioned')
        sup = np.concatenate([np.sort(rng.choice(B[cond, k][SUPPORT[0]:SUPPORT[1]], shots, replace=False)) for k in range(n)])
        ys = np.repeat(np.arange(n), shots); gs = np.tile(np.arange(shots) % 2, n)
        for arm in arms.values(): arm.commission(j, x[sup], ys, gs, rng=np.random.default_rng([j, shots, 99]))
        run_stream(cond, STREAM[0] + 20, STREAM[1], 'commissioned')
        for a, arm in arms.items():
            for e in order[:j + 1]:
                s = score(a, arm, e); best[a][e] = max(best[a].get(e, -1), s); final[a][e] = s
    before = {a: arm.labels for a, arm in arms.items()}
    for cond in order[:2]: run_stream(cond, STREAM[0], STREAM[1], 'recurrence')
    out = {}
    for a, arm in arms.items():
        f = [final[a][e] for e in order]; fg = [best[a][e] - final[a][e] for e in order]
        r = dict(final_seen_ba=float(np.mean(f)), mean_forget=float(np.mean(fg)), worst_forget=float(np.max(fg)), labels=int(arm.labels),
                 recurrence_labels=int(arm.labels - before[a]), post_recurrence_ba=float(np.mean([score(a, arm, e) for e in order])))
        for ph in ('uncommissioned', 'commissioned', 'recurrence'):
            yy, pp = stream[a, ph]; r[f'stream_{ph}'] = ba(np.concatenate(yy), np.concatenate(pp), n)
        if getattr(arm, 'confirm_total', 0): r['confirm_rate'] = 100.0 * arm.confirm_hits / arm.confirm_total
        if a in FINAL: r['namings'] = arm.namings
        out[a] = r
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
    key = lambda r: (r['seed'], r['o'])
    L = ['FINAL MODEL: frozen UniFreq + Gaussian condition-module bank (final_full = Objective 1; final / final_auto = Objective 2).',
         'labels = all labels per run. recurrence = 2 earlier conditions streamed again, unlabelled. effort = labels x (1 - confirm rate).']
    cols = ('final_seen_ba', 'mean_forget', 'worst_forget', 'stream_uncommissioned', 'stream_commissioned', 'stream_recurrence', 'post_recurrence_ba')
    for ds in [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds and not r['arm'].startswith('NF:')]
        g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == a and k in r], float)
        L += ['', f'===== {ds.upper()}: tasks {len({(r["shots"], r["seed"]) for r in R})}/9 =====',
              'shots | arm | labels | rec.labels | final seen | mean fgt | worst fgt | uncomm. | comm. | recurrence | after rec. | gap closed | confirm %']
        for s in SHOTS:
            lo, hi = np.mean(g(s, 'first_only', 'final_seen_ba')), np.mean(g(s, 'lda_bank', 'final_seen_ba')); gap = hi - lo
            for a in ARMS:
                if not len(g(s, a, 'final_seen_ba')): continue
                gc = f'{100*(np.mean(g(s,a,"final_seen_ba"))-lo)/gap:5.0f}%' if gap >= 1 else '  n/a'
                cr = f'{np.mean(g(s,a,"confirm_rate")):5.1f}' if len(g(s, a, 'confirm_rate')) else '   - '
                L.append(f'{s:2d} | {a:10s} | {np.mean(g(s,a,"labels")):6.0f} | {np.mean(g(s,a,"recurrence_labels")):5.1f} | ' +
                         ' | '.join(f'{np.mean(g(s,a,k)):6.2f}' for k in cols) + f' | {gc} | {cr}')
        L += ['', 'CHECKS: shots | hypothesis | detail | verdict']
        def pair(s, a, b, m):
            A = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == a}; Bd = {key(r): r[m] for r in R if r['shots'] == s and r['arm'] == b}
            return np.array([A[k] - Bd[k] for k in A if k in Bd])
        for s in SHOTS:
            if not len(g(s, 'final', 'final_seen_ba')): continue
            d15 = pair(s, 'final_full', 'lda_bank', 'final_seen_ba'); fg = np.mean(g(s, 'final_full', 'mean_forget'))
            L.append(f'{s:2d} | H15 | final_full - lda_bank {d15.mean():+.2f} pp, forgetting {fg:.2f} | {"PASS" if d15.mean() >= -0.5 and fg <= 1 else "FAIL"}')
            lo, hi = np.mean(g(s, 'first_only', 'final_seen_ba')), np.mean(g(s, 'lda_bank', 'final_seen_ba')); fb = np.mean(g(s, 'final', 'final_seen_ba'))
            ok16 = (100 * (fb - lo) / (hi - lo) >= 70) if hi - lo >= 1 else fb >= 99
            L.append(f'{s:2d} | H16 | final {fb:.2f}% (first_only {lo:.2f}, lda_bank {hi:.2f}) | {"PASS" if ok16 else "FAIL"}')
            rl = g(s, 'final_auto', 'recurrence_labels'); dr = pair(s, 'final_auto', 'lda_bank', 'stream_recurrence')
            L.append(f'{s:2d} | H17 | final_auto: 0 recurrence labels in {int((rl == 0).sum())}/{len(rl)} runs; recurrence BA vs lda_bank {dr.mean():+.2f} pp | {"PASS" if (rl == 0).sum() >= 16 and dr.mean() >= -2 else "FAIL"}')
            d18 = pair(s, 'final_auto', 'final', 'final_seen_ba')
            L.append(f'{s:2d} | H18 | final_auto - final {d18.mean():+.2f} pp; namings per run {np.mean(g(s,"final_auto","namings")):.1f} | {"PASS" if d18.mean() >= -3 else "FAIL"}')
    L += ['', 'NEW-FAULT SCENARIO (fault F hidden until condition 3): shots | arm | labels | fault labels | old-class final BA | old forget |',
          '   F recall (cond. 3-4 queries) | all-class BA (cond. 3-4) | F recall in recurrence | F detected before learned % | false flags % | F windows before learned']
    for ds in [d for d in ('cwru', 'pu', 'mcc5', 'mcc5order') if any(r['dataset'] == d and r['arm'].startswith('NF:') for r in rows)]:
        R = [r for r in rows if r['dataset'] == ds and r['arm'].startswith('NF:')]; L.append(f'--- {ds.upper()} ---')
        g = lambda s, a, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == 'NF:' + a], float)
        for s in SHOTS:
            if not len(g(s, 'closed', 'old_final_ba')): continue
            for a in ('closed', 'final_full_open', 'final_auto_open', 'oracle_new'):
                fw = g(s, a, 'f_windows_before_learned'); fw = fw[fw >= 0]
                L.append(f'{s:2d} | {a:15s} | {np.mean(g(s,a,"labels")):5.0f} | {np.mean(g(s,a,"fault_labels")):4.1f} | ' + ' | '.join(f'{np.mean(g(s,a,k)):6.2f}' for k in
                         ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'f_recall_recurrence', 'f_detect', 'false_flag')) +
                         f' | {np.mean(fw) if len(fw) else float("nan"):5.0f} ({len(fw)}/{len(g(s,a,"labels"))} runs learned F)')
            for h, a in (('H19', 'final_auto_open'), ('H20', 'final_full_open')):
                ok = (np.mean(g(s, a, 'f_recall')) >= 80 and np.mean(g(s, a, 'fault_labels')) <= 6 and np.mean(g(s, a, 'old_forget')) <= 1
                      and np.mean(g(s, a, 'old_final_ba')) >= np.mean(g(s, 'closed', 'old_final_ba')) - 1)
                L.append(f'{s:2d} | {h} | {a}: F recall {np.mean(g(s,a,"f_recall")):.1f}%, fault labels {np.mean(g(s,a,"fault_labels")):.1f}, old forgetting {np.mean(g(s,a,"old_forget")):.2f}, old BA vs closed {np.mean(g(s,a,"old_final_ba"))-np.mean(g(s,"closed","old_final_ba")):+.2f} | {"PASS" if ok else "FAIL"}')
    L += ['', 'Limits: expert answers assumed correct; one recording per class/condition (MCC5, CWRU); PU classes are bearing IDs;',
          'CWRU (and possibly others) may be in UniFreq pretraining; t-intervals not used here (18 paired runs share data).']
    text = '\n'.join(L); open(os.path.join(outdir, 'READOUT.txt'), 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif mode == 'summary': summary(sys.argv[2])
    elif mode == 'selftest':
        import shutil; shutil.rmtree('/tmp/c5_out', ignore_errors=True)
        r = np.random.default_rng(0); n, D = 14, 256; cls = r.normal(size=(n, D)); X, Y, Dm = [], [], []
        for c in range(4):
            shift = r.normal(size=D) * 2.0; rot = r.normal(size=(n, D)) * 0.8
            for k in range(n): X.append(cls[k] + shift + rot[k] + 2.0 * r.normal(size=(100, D))); Y += [k] * 100; Dm += [c] * 100
        np.savez('/tmp/c5_pu.npz', features=np.vstack(X), labels=np.array(Y), domains=np.array(Dm))
        import cttda5 as M; M.ORDERS = 2; M.task('pu', '/tmp/c5_pu.npz', '/tmp/c5_out', 0); M.summary('/tmp/c5_out')
