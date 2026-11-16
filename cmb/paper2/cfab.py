"""CFA-Bank: Condition-Fault disentangled Adapter Bank (paper 2, working name).

Continual test-time domain adaptation of a frozen UniFreq / FreqFault encoder that addresses the three project objectives
together. CFA-Bank keeps the Condition-Module Bank of paper 1 (CMB-PC, unchanged code in ``cmb/paper``) as a frozen,
closed-form statistical TEACHER (router, drift detector, active naming) and adds a STUDENT: a bank of low-rank adapters
(LoRA) inside the encoder, one per condition, that compensates each condition back to the commissioning (source) feature
space. Every component is adopted from recent work and adapted to fault diagnosis:

  O1  Adapter bank on a frozen backbone, one entry per condition, reuse / update / create by distance
      (DPCore, ICML 2025; BECoTTA, ICML 2024). The source entry is the identity and is never trained, and an entry is
      trained only on batches that the conformal test assigns to its condition, so stored entries cannot be overwritten
      by another condition. Batches of a condition that is not yet named train a scratch entry that becomes the new
      condition's entry when the teacher names it.
  O2  Label-free adaptation of the entry on in-distribution windows only (DOCO, CVPR 2026): batch-statistics alignment to
      the source features + preservation of the pairwise feature geometry, plus distillation from the frozen statistical
      teacher instead of self-training (test-time distillation with an external teacher, CVPR 2026 Findings), confident
      windows only. A class-balanced memory of confident windows stabilises the batch statistics (STAMP, ECCV 2024).
      Expert labels are spent only by the teacher (2 per class per new condition, as in paper 1) and by the fault rule.
  O3  Condition vs fault. A window is a fault candidate only if it is novel for the frozen teacher AND it stays novel after
      the condition has been compensated (DOCO: the prompt learned on in-distribution windows is applied to the outlier
      candidates). Thresholds are conformal quantiles of calibration scores (split: router-weighted over modules, after
      Wang et al. 2025, conformal prediction under unknown subpopulation shift; fault test: compensated scores of
      confident windows of the routed condition), so the false-alarm rate is set by alpha.

Prediction = geometric mean of the teacher posterior and the student posterior (source LDA module applied to compensated
features); classes the student cannot score (e.g. a newly learned fault) keep the teacher posterior.

Constants are fixed here, before any real-data run, and are not tuned on target data.
"""
import os, sys, copy, math, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'paper'))
import gcm_core as G                                     # noqa: E402
import cttda5 as V1                                      # noqa: E402
import cttda6 as R1B                                     # noqa: E402
import cttda8 as C8                                      # noqa: E402
import cttda11 as S                                      # noqa: E402
from cttda6 import FAULT_H                               # noqa: E402
from cttda7 import FX_MIN, BACKOFF_MAX, MIN_CLUSTER      # noqa: E402

# ---------------- constants (preregistered) ----------------
RANK, LR, STEPS = 4, 1e-3, 1          # LoRA rank, Adam learning rate, gradient steps per stream batch (DOCO: one step)
LAM_STAT, LAM_GEO = 1.0, 0.5          # weights of statistics alignment and geometry preservation (DOCO beta = 0.5)
COS_SCALE = 16.0                      # temperature of the cosine-prototype training head (= router temperature of CMB)
CONF = 0.9                            # teacher confidence for distillation and memory (= CMB confident-window threshold)
ALPHA_SPLIT, ALPHA_FAULT = 0.10, 0.01 # conformal levels: in-distribution split / compensated fault test
MEM_PER_CLASS, MEM_REPLAY = 4, 32     # class-balanced memory per entry; memory windows replayed per step
MIN_CAL = 50                          # minimum calibration scores before a conformal threshold is used
CAL_CAP = 400                         # calibration scores kept per entry
FUSE = 0.5                            # weight of the student in the geometric posterior fusion

ENV = {}                              # set by the driver: torch, dev, base (frozen model), X (raw windows), F (unit features)


def conformal_q(scores, alpha, weights=None):
    """(1 - alpha) conformal quantile with the finite-sample correction; weighted version for router mixtures."""
    s = np.asarray(scores, float)
    if len(s) < MIN_CAL: return None
    if weights is None:
        k = int(math.ceil((len(s) + 1) * (1 - alpha)))
        return float(np.sort(s)[k - 1]) if k <= len(s) else float('inf')
    w = np.asarray(weights, float); o = np.argsort(s); s, w = s[o], w[o]
    c = np.cumsum(w) / (w.sum() + w.mean())               # + one test point of average weight
    i = np.searchsorted(c, 1 - alpha)
    return float(s[i]) if i < len(s) else float('inf')


# ---------------- LoRA on the frozen encoder ----------------
def inject_lora(model, rank=RANK):
    """Wrap every plain nn.Linear of the encoder (q/k/v/out and feed-forward projections) with a zero-initialised LoRA
    branch. Returns the LoRA parameters. The packed MultiheadAttention projections of the time branch are not nn.Linear
    calls and stay frozen (same scope as the FMCTTA ViDA injection)."""
    torch = ENV['torch']; nn = torch.nn

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__(); self.base = base
            self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        @property
        def weight(self): return self.base.weight
        @property
        def bias(self): return self.base.bias
        @property
        def in_features(self): return self.base.in_features
        @property
        def out_features(self): return self.base.out_features
        def forward(self, x): return self.base(x) + (x @ self.A.t()) @ self.B.t()

    # PyTorch's fused fast path of nn.TransformerEncoderLayer reads linear1/linear2 weights directly and would bypass the
    # LoRA branch at inference; switch it off (checked by the self-test: LoRA output with and without autograd).
    try: torch.backends.mha.set_fastpath_enabled(False)
    except AttributeError: pass
    params = []

    def visit(parent, prefix):
        for name, child in list(parent.named_children()):
            q = f'{prefix}.{name}' if prefix else name
            if type(child) is nn.Linear and 'head' not in q:
                w = LoRALinear(child); parent._modules[name] = w; params.extend([w.A, w.B])
            else: visit(child, q)
    visit(model.encoder, 'encoder')
    for p in model.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    if not params: raise RuntimeError('no nn.Linear found for LoRA')
    return params


class Student:
    """Shared encoder with LoRA; per-condition LoRA states and Adam states are swapped in and out (one entry active)."""
    def __init__(self, model, seed):
        torch = ENV['torch']; torch.manual_seed(seed)
        self.model = model; self.params = inject_lora(model); self.A0 = [p.detach().clone() for p in self.params]
        self.opt = torch.optim.Adam(self.params, lr=LR); self.active = None
        self.zero = self.state()                                   # identity state (B = 0), shared random A
    def state(self):
        return dict(p=[p.detach().clone() for p in self.params], o=copy.deepcopy(self.opt.state_dict()))
    def load(self, st):
        torch = ENV['torch']
        with torch.no_grad():
            for p, v in zip(self.params, st['p']): p.copy_(v)
        self.opt.load_state_dict(copy.deepcopy(st['o']))
    def activate(self, entry):
        if self.active is entry: return
        if self.active is not None and not self.active.get('frozen'): self.active['st'] = self.state()
        self.load(entry['st']); self.active = entry
    def features(self, rows, grad=False):
        torch = ENV['torch']; x = torch.from_numpy(ENV['X'][rows]).to(ENV['dev'])
        with torch.set_grad_enabled(grad):
            z = self.model.forward_features(x).float()
            return torch.nn.functional.normalize(z, dim=1)


# ---------------- arm: CFA-Bank (closed set) ----------------
class _Forward:
    """Attributes read by the harness (labels, namings, phase, fault counters, ...) are forwarded to the teacher."""
    def __getattr__(self, k):
        if k.startswith('__') or k in ('teacher',): raise AttributeError(k)
        return getattr(self.teacher, k)
    def __setattr__(self, k, v):
        if k == 'phase' and 'teacher' in self.__dict__: setattr(self.teacher, k, v)
        object.__setattr__(self, k, v)


class FeatArm(_Forward):
    """Runs an unchanged paper-1 runner on cached frozen features (the harness passes row indices)."""
    def __init__(self, teacher, shots=0): self.teacher = teacher; self.rng = np.random.default_rng([shots, 4242])
    def _f(self, x): return ENV['F'][x[:, 0].astype(int)]
    def commission(self, j, xs, ys, gs, rng=None): self.teacher.commission(j, self._f(xs), ys, gs, rng=rng)
    def step(self, x, ytrue, rng=None):
        import inspect
        if 'rng' in inspect.signature(self.teacher.step).parameters:
            return self.teacher.step(self._f(x), ytrue, self.rng if rng is None else rng)
        return self.teacher.step(self._f(x), ytrue)
    def predict(self, x): return self.teacher.predict(self._f(x))


class CFABank(_Forward):
    def __init__(self, teacher, n, shots, seed):
        self.teacher, self.n, self.shots = teacher, n, shots
        self.student = Student(copy.deepcopy(ENV['base']), seed); self.entries = {}; self.scratch = None
        self.rng = np.random.default_rng([shots, 4242]); self.ver = 0; self.cache = {}; self.last = None
        self.src_mean = self.src_std = self.src_cls = None; self.known_ids = set(); self.ext_novel = None
        self.diag = dict(id_frac=[], train_steps=0, scratch_steps=0, entries_created=0, comp_veto=0, comp_checked=0)

    # ---- helpers ----
    def _rows(self, x): return x[:, 0].astype(int)
    def _f(self, rows): return ENV['F'][rows]
    def _anchored(self): return [m for m in self.teacher.bank.mods if m.anchored]
    def _new_entry(self, init=None, frozen=False):
        st = copy.deepcopy(init['st'] if init is not None and 'st' in init else self.student.zero)
        st['o'] = copy.deepcopy(self.student.zero['o'])          # fresh optimiser state for a new entry
        self.diag['entries_created'] += 1
        return dict(st=st, frozen=frozen, mem={}, cal=[], sup=None)
    def _novelty(self, f):
        """Frozen novelty ratio u = min over anchored modules of dmin / radius (paper-1 radius), per window."""
        anc = self._anchored(); return np.min(np.column_stack([m.dmin(f) / m.radius() for m in anc]), 1)
    def _split_threshold(self, w):
        """Router-weighted conformal threshold on the novelty ratio (calibration: windows owned by each module)."""
        mods = self.teacher.bank.mods; sc, wt = [], []
        for j, m in enumerate(mods):
            own = getattr(m, 'own_r', [])
            if m.anchored and len(own):
                r = m.radius(); wj = float(w[:, j].mean()) / len(own); sc += [d / r for d in own]; wt += [wj] * len(own)
        q = conformal_q(sc, ALPHA_SPLIT, wt) if sc and sum(wt) > 0 else None
        return 1.0 if q is None or not np.isfinite(q) else max(q, 1.0)
    def _sync_entries(self):
        """Give every new anchored teacher module an adapter entry (the scratch entry trained on its condition, or a copy of
        the nearest entry); forget entries of modules the teacher dropped."""
        anc = self._anchored()
        for m in anc:
            if id(m) not in self.entries:
                if self.scratch is not None: e = self.scratch; self.scratch = None
                else: e = self._new_entry(self.entries.get(self.last_owner) if getattr(self, 'last_owner', None) else None)
                self.entries[id(m)] = e
        alive = {id(m) for m in anc}
        for k in [k for k in self.entries if k not in alive]: self.entries.pop(k)
    def _route(self, f):
        p, w = self.teacher.predict(f); mods = self.teacher.bank.mods
        j = int(w.mean(0).argmax()); return p, w, mods[j]
    def _src_gauss(self):
        cov = self._anchored()[0].g.cov; K = self.src_cls
        if getattr(self, '_g_cov_id', None) != id(cov):
            self._g = G.Gaussian(self.src_means, cov); self._g_cov_id = id(cov)
        return self._g, K

    # ---- student posterior on compensated features ----
    def _student(self, z):
        g, K = self._src_gauss(); s = g.class_scores(z); pk = G.softmax(s)
        d = g.mahalanobis(z).min(1); return pk, K, d
    def _fuse(self, pt, pk, K):
        mK = pt[:, K].sum(1, keepdims=True); q = pt.copy(); q[:, K] = pk * mK
        r = np.exp((1 - FUSE) * np.log(pt + 1e-12) + FUSE * np.log(q + 1e-12)); return r / r.sum(1, keepdims=True)

    # ---- harness interface ----
    def commission(self, j, xs, ys, gs, rng=None):
        rows = self._rows(xs); f = self._f(rows); self.teacher.commission(j, f, ys, gs, rng=rng); self.ver += 1
        if j == 0:
            K = np.unique(ys); self.src_cls = K
            self.src_means = np.stack([f[ys == c].mean(0) for c in K])
            self.src_mean, self.src_std = f.mean(0), f.std(0) + 1e-6
            self.src_proto = G.unit(self.src_means)
            e0 = self._new_entry(frozen=True); self.entries[id(self._anchored()[0])] = e0; self.e0 = e0
            self._sync_entries()
        else:
            self._sync_entries()
            if self.teacher.name == 'final_full':               # few-shot mode: the support labels also supervise the entry
                e = self.entries[id(self._anchored()[-1])]; e['sup'] = (rows, np.asarray(ys))

    def _train(self, e, rows, f0, pt):
        """One label-free update of entry e on in-distribution rows (+ memory replay)."""
        torch = ENV['torch']; S_ = self.student; S_.activate(e); dev = ENV['dev']
        conf = pt.max(1); lab = pt.argmax(1); Kset = set(self.src_cls.tolist())
        for r, c, l in zip(rows, conf, lab):                     # class-balanced memory of confident windows
            if c >= CONF and l in Kset:
                q = e['mem'].setdefault(int(l), []); q.append(int(r)); del q[:-MEM_PER_CLASS]
        mem = [r for q in e['mem'].values() for r in q if r not in set(rows.tolist())]
        if len(mem) > MEM_REPLAY: mem = list(self.rng.choice(mem, MEM_REPLAY, replace=False))
        R = np.concatenate([rows, np.array(mem, int)]).astype(int)
        if len(R) < 4: return
        tgt = np.full(len(R), -1); w_ok = np.zeros(len(R), bool)
        pos = {int(k): i for i, k in enumerate(self.src_cls)}
        for i, (c, l) in enumerate(zip(conf, lab)):
            if c >= CONF and int(l) in pos: tgt[i] = pos[int(l)]; w_ok[i] = True
        if len(mem):                                              # memory windows: teacher label stored at insertion
            pm, _ = self.teacher.predict(self._f(np.array(mem, int)))
            for i, l in enumerate(pm.argmax(1)): tgt[len(rows) + i] = pos.get(int(l), -1); w_ok[len(rows) + i] = int(l) in pos
        if e.get('sup') is not None:                              # few-shot mode: labelled support of this condition
            sr, sy = e['sup']; k = min(16, len(sr)); pick = self.rng.choice(len(sr), k, replace=False)
            R = np.concatenate([R, sr[pick]]); tgt = np.concatenate([tgt, [pos.get(int(v), -1) for v in sy[pick]]])
            w_ok = np.concatenate([w_ok, [int(v) in pos for v in sy[pick]]])
        F0 = torch.from_numpy(self._f(R).astype(np.float32)).to(dev)
        mu = torch.from_numpy(self.src_mean.astype(np.float32)).to(dev); sd = torch.from_numpy(self.src_std.astype(np.float32)).to(dev)
        P = torch.from_numpy(self.src_proto.astype(np.float32)).to(dev)
        for _ in range(STEPS):
            z = S_.features(R, grad=True)
            l_stat = (((z.mean(0) - mu) / sd) ** 2).mean() + (((z.std(0) - sd) / sd) ** 2).mean()
            l_geo = ((z @ z.t() - F0 @ F0.t()) ** 2).mean()
            loss = LAM_STAT * l_stat + LAM_GEO * l_geo
            if w_ok.any():
                ok = torch.from_numpy(w_ok).to(dev); t = torch.from_numpy(np.maximum(tgt, 0)).to(dev)
                loss = loss + torch.nn.functional.cross_entropy(COS_SCALE * z[ok] @ P.t(), t[ok])
            S_.opt.zero_grad(); loss.backward(); S_.opt.step()
        e['st'] = S_.state()

    def _calibrate(self, e, rows, pt):
        """Compensated distances of confident in-distribution windows: calibration of the fault test of entry e."""
        ok = pt.max(1) >= CONF
        if not ok.any(): return
        self.student.activate(e); z = self.student.features(rows[ok]).cpu().numpy().astype(np.float64)
        _, _, d = self._student(z); e['cal'] = (e['cal'] + list(d))[-CAL_CAP:]

    def step(self, x, ytrue, rng=None):
        rng = self.rng if rng is None else rng; rows = self._rows(x); f = self._f(rows); self.ver += 1; self.cache = {}
        self._sync_entries()
        pt, w, m = self._route(f); u = self._novelty(f); tau = self._split_threshold(w); idm = u <= tau
        e = self.entries.get(id(m)); fits = bool(np.median(u) <= tau)
        if not fits or e is None:                                 # unknown condition: scratch entry (DPCore: new prompt)
            if self.scratch is None: self.scratch = self._new_entry(e)
            e = self.scratch; self.diag['scratch_steps'] += 1
        self.last_owner = id(m)
        self.diag['id_frac'].append(float(idm.mean()))
        # fault test on the compensated features (O3); consumed by the open-set teacher
        if self.ext_novel is not None or getattr(self, 'open_set', False):
            self.student.activate(e); z = self.student.features(rows).cpu().numpy().astype(np.float64)
            _, _, d = self._student(z); qf = conformal_q(e['cal'], ALPHA_FAULT)
            comp = d > qf if qf is not None else np.ones(len(d), bool)
            self.teacher.ext_novel = comp; self.diag['comp_checked'] += int((u > 1).sum()); self.diag['comp_veto'] += int(((u > 1) & ~comp).sum())
        pred_t = self.teacher.step(f, ytrue, rng)                 # teacher: routing, drift, naming, fault queries (unchanged)
        self._sync_entries()
        if idm.any() and not e.get('frozen'):
            self._train(e, rows[idm], f[idm], pt[idm]); self.diag['train_steps'] += 1
        if idm.any(): self._calibrate(e, rows[idm], pt[idm])
        P_ = self.predict_all(x); self.last = P_
        return P_['fused'].argmax(1)

    def predict_all(self, x):
        rows = self._rows(x); key = (self.ver, rows.tobytes())
        if key in self.cache: return self.cache[key]
        f = self._f(rows); pt, w, m = self._route(f)
        e = self.entries.get(id(m)) or self.scratch or self.e0
        self.student.activate(e); z = self.student.features(rows).cpu().numpy().astype(np.float64)
        pk, K, _ = self._student(z); ps = np.full_like(pt, 1e-12); ps[:, K] = pk; ps /= ps.sum(1, keepdims=True)
        out = dict(fused=self._fuse(pt, pk, K), teacher=pt, student=ps, w=w); self.cache[key] = out; return out

    def predict(self, x):
        P_ = self.predict_all(x); return P_['fused'], P_['w']


class View(_Forward):
    """Teacher-only or student-only predictions of a CFA-Bank arm (same state; no extra adaptation, no extra labels)."""
    def __init__(self, master, kind): self.master, self.kind, self.teacher = master, kind, master.teacher
    def commission(self, j, xs, ys, gs, rng=None): pass
    def step(self, x, ytrue, rng=None): return self.master.last[self.kind].argmax(1)
    def predict(self, x): P_ = self.master.predict_all(x); return P_[self.kind], P_['w']


# ---------------- open set: paper-1 open-set teacher with the compensated fault test ----------------
class OpenCFATeacher(S.OpenSTL):
    """OpenSTL (CMB-PC open set, unchanged rule) whose novelty flag is AND-ed with the compensated fault test of CFA-Bank:
    a window counts as a fault candidate only if it stays novel after the condition has been compensated."""
    ext_novel = None
    def step(self, x, ytrue, rng=None):                       # = cttda8.OpenRunner8.step with one changed line (marked)
        if not hasattr(self, 'src'): self.src = {}
        if not hasattr(self, 'backoff'): self.backoff = 1; self.fq_hits = 0; self.last_waste = -10 ** 9; self.st = 0
        self.mask(); pred = C8.FinalRunner8.step(self, x, ytrue, rng); self.mask()
        anc = [m for m in self.bank.mods if m.anchored]
        novel = np.min(np.column_stack([m.dmin(x) / m.radius() for m in anc]), 1) > 1.0
        if self.ext_novel is not None: novel = novel & self.ext_novel        # <-- CFA-Bank compensated fault test
        if not self.f_active():
            isf = ytrue == self.F; self.f_seen += int(isf.sum()); self.f_flag += int((novel & isf).sum())
            if getattr(self, 'phase', '') != 'uncommissioned':
                self.k_seen += int((~isf).sum()); self.k_flag += int((novel & ~isf).sum())
        self.recent = (self.recent + list(novel))[-2 * self.ntrig:]
        if not self.learn: return pred
        Wd = self.det.W
        settled = not self.det.shifting and (self.det.wait is not None or bool(self.det.last_z <= R1B.Z_SHIFT))
        if not settled:
            self.fnov = [c for c in self.fnov if self.st - c[0] > Wd]; return pred
        self.st += len(x); tt = self.st
        self.fnov = [c for c in self.fnov if tt - c[0] <= FAULT_H * self.n]
        if self.backoff > 1 and tt - self.last_waste > FAULT_H * self.n: self.backoff = 1
        self.fnov += [(tt, v, yy) for v, yy in zip(x[novel], ytrue[novel])]
        elig = [c for c in self.fnov if tt - c[0] >= Wd]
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


class OpenCFABank(CFABank):
    open_set = True
