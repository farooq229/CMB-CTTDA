"""Gaussian Condition Modules (GCM) for fixed-category condition-incremental CTTDA.

Everything operates on cached, frozen, L2-normalised UniFreq features. No backbone
or gradient updates. Two feature spaces per module:

  router space  R : the common frozen feature x (comparable across modules)
  class space   Z : z_k(x) = unit(x - c_k), the same centred input the parent
                    private modules use before their residual adapter

Each module keeps IMMUTABLE anchor statistics fitted at commissioning and
SEPARATE bounded drift statistics updated from unlabeled windows. Prediction uses
anchor + drift; zeroing drift restores the commissioned module exactly.

Public update methods never accept labels or condition identities. The only
labelled input is the commissioning support set, exactly as in the parent study.
"""
import numpy as np

# Preregistered constants. Chosen before any target run; never tuned on targets.
CONFIG = dict(
    min_shrinkage=0.10,          # Ledoit-Wolf shrinkage floor (few-shot stability)
    router_temperature=16.0,     # log-likelihood temperature = sqrt(256)
    sticky_epsilon=0.10,         # router transition mass leaving the current state
    novelty_quantile=0.99,       # leave-group-out support distance quantile
    novelty_margin=1.00,         # no extra margin: in 256-D a multiplicative margin hides real shifts
    trust_fraction=0.25,         # drift radius = fraction of the smallest Mahalanobis
                                 # distance between two class means: no class can drift
                                 # into another
    drift_rate=0.02,             # EMA rate of class-mean drift
    prior_rate=0.01,             # EMA rate of class-prior re-estimation
    prior_floor=0.10,            # minimum class prior (never suppress a category)
    gate_route=0.80,             # module posterior needed before updating
    gate_class=0.90,             # class posterior needed before updating
    buffer_min=64,               # novel windows needed to open a provisional module ...
    buffer_horizon=256,          # ... within this many most recent stream windows (25% density)
    memory_cap=1024,             # rolling memory of recent unlabeled windows (features only)
    max_provisional=3,
    em_iterations=5,
    unlabeled_weight=0.50,       # weight of unlabeled windows in semi-supervised EM
    logit_scale=20.0,            # parent temperature for cosine-prototype heads
)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def logsumexp(s, axis=-1):
    m = s.max(axis, keepdims=True)
    return (m + np.log(np.exp(s - m).sum(axis, keepdims=True))).squeeze(axis)


def ledoit_wolf(residuals, weights=None, floor=CONFIG['min_shrinkage']):
    """Ledoit-Wolf (2004) shrinkage of a pooled within-class covariance toward mu*I.

    residuals: rows already centred on their class means. Optional row weights
    (responsibilities) are applied as sqrt-scaling with n = sum(weights).
    Returns covariance and the shrinkage actually used.
    """
    r = np.asarray(residuals, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(r))
    w = np.asarray(weights, dtype=np.float64)
    n = float(w.sum())
    rw = r * np.sqrt(w)[:, None]
    p = r.shape[1]
    s = rw.T @ rw / n
    mu = np.trace(s) / p
    d2 = np.sum((s - mu * np.eye(p)) ** 2)
    norms4 = (w * np.sum(r ** 2, axis=1) ** 2).sum()
    b2_bar = max((norms4 - n * np.sum(s ** 2)) / n ** 2, 0.0)
    alpha = 1.0 if d2 <= 0 else min(b2_bar, d2) / d2
    alpha = float(max(alpha, floor))
    return alpha * mu * np.eye(p) + (1 - alpha) * s, alpha


class Gaussian:
    """Class-conditional Gaussians sharing one covariance (LDA form)."""

    def __init__(self, means, cov, log_prior=None):
        self.means = np.array(means, dtype=np.float64)
        self.cov = np.array(cov, dtype=np.float64)
        self.precision = np.linalg.inv(self.cov)
        self.precision = 0.5 * (self.precision + self.precision.T)
        sign, logdet = np.linalg.slogdet(self.cov)
        if sign <= 0:
            raise RuntimeError('Covariance not positive definite')
        self.logdet = logdet
        # Whitening W with W W^T = precision, so (v-m)^T P (v-m) = ||(v-m) W||^2.
        self.whiten = np.linalg.cholesky(self.precision)
        c = len(self.means)
        self.log_prior = np.full(c, -np.log(c)) if log_prior is None else np.array(log_prior, float)

    def mahalanobis(self, v, means=None):
        means = self.means if means is None else means
        vw = np.atleast_2d(v) @ self.whiten
        mw = means @ self.whiten
        d = (vw ** 2).sum(1)[:, None] - 2 * vw @ mw.T + (mw ** 2).sum(1)[None, :]
        return np.maximum(d, 0.0)

    def class_scores(self, v, means=None, log_prior=None):
        lp = self.log_prior if log_prior is None else log_prior
        return lp[None, :] - 0.5 * self.mahalanobis(v, means)

    def log_likelihood(self, v, means=None, log_prior=None):
        """Mixture log-density log sum_c pi_c N(v; m_c, S)."""
        d = v.shape[1]
        const = -0.5 * (self.logdet + d * np.log(2 * np.pi))
        return logsumexp(self.class_scores(v, means, log_prior), axis=1) + const


def fit_gaussian(v, resp, prior_means=None, kappa=0.0):
    """Weighted means (optionally MAP toward prior_means with kappa pseudo-counts)
    and a Ledoit-Wolf pooled covariance from responsibility-weighted residuals."""
    v = np.asarray(v, float)
    resp = np.asarray(resp, float)
    counts = resp.sum(0)
    means = resp.T @ v
    if prior_means is not None and kappa > 0:
        means = (means + kappa * prior_means) / (counts + kappa)[:, None]
    else:
        means = means / np.maximum(counts, 1e-12)[:, None]
    rows, wts = [], []
    for c in range(resp.shape[1]):
        keep = resp[:, c] > 1e-6
        rows.append(v[keep] - means[c])
        wts.append(resp[keep, c])
    cov, alpha = ledoit_wolf(np.vstack(rows), np.concatenate(wts))
    return Gaussian(means, cov), alpha


def logo_distances(v, y, groups, n_classes):
    """Leave-recording-group-out squared Mahalanobis distance of each support
    window to its own class mean. Means AND covariance are refitted without the
    held-out group, so the statistic matches what an unseen recording produces.
    Support data only."""
    out = np.empty(len(v))
    for group in np.unique(groups):
        held = groups == group
        train = ~held
        if any(not np.any(train & (y == c)) for c in range(n_classes)):
            raise RuntimeError('Leave-group-out calibration needs two groups per class')
        gauss, _ = fit_gaussian(v[train], onehot(y[train], n_classes))
        out[held] = gauss.mahalanobis(v[held])[np.arange(held.sum()), y[held]]
    return out


def separation_radius(gaussian):
    """Smallest Mahalanobis distance between two anchor class means."""
    d = gaussian.mahalanobis(gaussian.means)
    d[np.diag_indices_from(d)] = np.inf
    return float(np.sqrt(d.min()))


def clip_mahalanobis(delta, precision, radius):
    for c in range(len(delta)):
        norm = np.sqrt(max(delta[c] @ precision @ delta[c], 0.0))
        if norm > radius:
            delta[c] *= radius / norm
    return delta


class Module:
    """One operating-condition module (anchored or provisional)."""

    def __init__(self, name, center, cls, rte, novelty_q, trust, n_classes, anchored, n_support):
        self.name = name                       # condition id, or 'p0','p1',...
        self.anchored = anchored
        self.center = np.array(center, float)  # immutable for anchored modules
        self.cls = cls                         # Gaussian in class space (anchor)
        self.rte = rte                         # Gaussian in router space (anchor)
        self.novelty_q = float(novelty_q)
        self.trust_cls = float(trust[0])
        self.trust_rte = float(trust[1])
        self.n_support = n_support
        self.drift_cls = np.zeros_like(cls.means)
        self.drift_rte = np.zeros_like(rte.means)
        self.log_prior = np.full(n_classes, -np.log(n_classes))
        self.updates = 0

    # ---------- views ----------
    def z(self, x):
        return unit(x - self.center)

    def cls_means(self):
        return self.cls.means + self.drift_cls

    def rte_means(self):
        return self.rte.means + self.drift_rte

    def class_probability(self, x):
        return softmax(self.cls.class_scores(self.z(x), self.cls_means(), self.log_prior))

    def router_loglik(self, x):
        return self.rte.log_likelihood(x, self.rte_means(), self.log_prior)

    def novelty_ratio(self, x):
        # Measured against the IMMUTABLE anchor so drift can never erode novelty.
        return self.rte.mahalanobis(x).min(1) / self.novelty_q

    def anchor_signature(self):
        return (self.center.tobytes() + self.cls.means.tobytes() + self.cls.cov.tobytes()
                + self.rte.means.tobytes() + self.rte.cov.tobytes())

    # ---------- label-free drift update ----------
    def update(self, x, class_prob):
        """x: windows owned by this module; class_prob: this module's own
        posteriors. No labels. Bounded EMA drift + floored prior re-estimation."""
        if not len(x):
            return 0
        eta = CONFIG['drift_rate']
        z = self.z(x)
        hard = class_prob.argmax(1)
        for c in np.unique(hard):
            take = hard == c
            target_cls = z[take].mean(0) - self.cls.means[c]
            target_rte = x[take].mean(0) - self.rte.means[c]
            rate = 1 - (1 - eta) ** int(take.sum())
            self.drift_cls[c] += rate * (target_cls - self.drift_cls[c])
            self.drift_rte[c] += rate * (target_rte - self.drift_rte[c])
        clip_mahalanobis(self.drift_cls, self.cls.precision, self.trust_cls)
        clip_mahalanobis(self.drift_rte, self.rte.precision, self.trust_rte)
        prior = np.exp(self.log_prior)
        rate = 1 - (1 - CONFIG['prior_rate']) ** len(x)
        prior = (1 - rate) * prior + rate * class_prob.mean(0)
        prior = np.maximum(prior, CONFIG['prior_floor'])
        self.log_prior = np.log(prior / prior.sum())
        self.updates += len(x)
        return len(x)


def build_module(name, center, z, x, resp_z, groups_lab, y_lab, n_classes, anchored,
                 unlabeled_z=None, unlabeled_x=None, unlabeled_resp=None):
    """Fit class-space and router-space Gaussians. Labelled supports always define
    the module; unlabeled windows (semi-supervised commissioning) only refine it."""
    resp = resp_z
    zz, xx = z, x
    if unlabeled_z is not None and len(unlabeled_z):
        w = CONFIG['unlabeled_weight']
        resp = np.vstack([resp_z, w * unlabeled_resp])
        zz = np.vstack([z, unlabeled_z])
        xx = np.vstack([x, unlabeled_x])
    cls, a_cls = fit_gaussian(zz, resp)
    rte, a_rte = fit_gaussian(xx, resp)
    # Novelty threshold and trust radius from labelled supports only.
    d_rte = logo_distances(x, y_lab, groups_lab, n_classes)
    q = np.quantile(d_rte, CONFIG['novelty_quantile']) * CONFIG['novelty_margin']
    trust = (CONFIG['trust_fraction'] * separation_radius(cls),
             CONFIG['trust_fraction'] * separation_radius(rte))
    module = Module(name, center, cls, rte, q, trust, n_classes, anchored, len(y_lab))
    module.shrinkage = dict(cls=a_cls, rte=a_rte)
    return module


def onehot(y, n):
    out = np.zeros((len(y), n))
    out[np.arange(len(y)), y] = 1
    return out


class GCMSystem:
    """Bank of Gaussian condition modules with optional sticky routing, drift,
    novelty buffering, provisional modules and semi-supervised commissioning."""

    def __init__(self, n_classes, sticky=True, drift=True, provisional=True, semisup=True):
        self.n = n_classes
        self.sticky, self.drift, self.provisional, self.semisup = sticky, drift, provisional, semisup
        self.modules = []
        self.state = None            # router belief over modules
        self.buffer = []             # (time, window) of recently flagged novel windows
        self.memory = []             # rolling memory of recent unlabeled windows
        self.t = 0
        self.log = dict(novel=0, provisional_created=0, provisional_absorbed=0,
                        semisup_unlabeled_used=[], updates=0)

    # ---------- commissioning (the only labelled step) ----------
    def commission(self, condition, x_sup, y_sup, g_sup):
        center = x_sup.mean(0)
        z_sup = unit(x_sup - center)
        resp = onehot(y_sup, self.n)
        supervised = build_module(condition, center, z_sup, x_sup, resp, g_sup, y_sup, self.n, True)
        used = 0
        if self.semisup:
            pool = self._unlabeled_pool()
            if len(pool):
                own = supervised.router_loglik(pool)
                others = [m.router_loglik(pool) for m in self.modules if m.anchored]
                wins = own > (np.max(others, axis=0) if others else -np.inf)
                inside = supervised.novelty_ratio(pool) <= 1.0
                cand = pool[wins & inside]
                if len(cand):
                    module = supervised
                    for _ in range(CONFIG['em_iterations']):
                        r = module.class_probability(cand)
                        module = build_module(condition, center, z_sup, x_sup, resp, g_sup, y_sup, self.n, True,
                                              unit(cand - center), cand, r)
                    supervised = module
                    used = len(cand)
        self.log['semisup_unlabeled_used'].append(used)
        # Absorb provisional modules that describe the newly commissioned condition.
        keep = []
        for m in self.modules:
            if not m.anchored and np.median(supervised.novelty_ratio(m.rte_means())) <= 1.0:
                self.log['provisional_absorbed'] += 1
                continue
            keep.append(m)
        self.modules = keep + [supervised]
        self.buffer = [(t, v) for t, v in self.buffer if supervised.novelty_ratio(v[None])[0] > 1.0]
        self.state = None
        return supervised

    def _unlabeled_pool(self):
        return np.array(self.memory) if self.memory else np.zeros((0, 1))

    # ---------- routing ----------
    def router_weights(self, x, use_state=True):
        ll = np.column_stack([m.router_loglik(x) for m in self.modules]) / CONFIG['router_temperature']
        k = len(self.modules)
        if self.sticky and use_state and self.state is not None and len(self.state) == k:
            prior = (1 - CONFIG['sticky_epsilon']) * self.state + CONFIG['sticky_epsilon'] / k
        else:
            prior = np.full(k, 1.0 / k)
        return softmax(ll + np.log(prior)[None, :])

    # ---------- prediction (no state change) ----------
    def predict(self, x, use_state=True):
        w = self.router_weights(x, use_state)
        probs = np.stack([m.class_probability(x) for m in self.modules], 1)
        out = (probs * w[:, :, None]).sum(1)
        return out / out.sum(1, keepdims=True), w, probs

    # ---------- label-free update after prediction ----------
    def observe(self, x, w, probs):
        """Called AFTER predictions for the batch were recorded. No labels."""
        info = dict(novel=0, updated=0)
        novel = np.zeros(len(x), bool)
        if self.provisional:
            ratios = np.column_stack([m.novelty_ratio(x) for m in self.modules])
            novel = ratios.min(1) > 1.0
            for v in x[novel]:
                self.buffer.append((self.t, v))
            info['novel'] = int(novel.sum())
            self.log['novel'] += int(novel.sum())
        self.t += len(x)
        self.buffer = [(t, v) for t, v in self.buffer if self.t - t <= CONFIG['buffer_horizon']]
        if self.semisup:
            self.memory.extend(list(x))
            self.memory = self.memory[-CONFIG['memory_cap']:]
        if self.sticky:
            self.state = w.mean(0)
        owner = w.argmax(1)
        for j, m in enumerate(self.modules):
            take = (owner == j) & ~novel
            if not self.drift or not take.any():
                continue
            take &= (w[:, j] >= CONFIG['gate_route']) & (probs[:, j].max(1) >= CONFIG['gate_class'])
            take &= m.novelty_ratio(x) <= 1.0   # only windows inside this module's own region
            info['updated'] += m.update(x[take], probs[take, j])
        self.log['updates'] += info['updated']
        if self.provisional and len(self.buffer) >= CONFIG['buffer_min'] \
                and sum(not m.anchored for m in self.modules) < CONFIG['max_provisional']:
            self._open_provisional()
            info['opened'] = 1
        return info, novel

    def _open_provisional(self):
        buf = np.array([v for _, v in self.buffer])
        anchored = [m for m in self.modules if m.anchored]
        centroids = np.array([m.rte.means.mean(0) for m in anchored])
        j = int(np.argmin(np.linalg.norm(centroids - buf.mean(0), axis=1)))
        base = anchored[j]
        shift = buf.mean(0) - centroids[j]
        cls = Gaussian(base.cls.means, base.cls.cov)
        rte = Gaussian(base.rte.means + shift, base.rte.cov)
        m = Module(f'p{self.log["provisional_created"]}', base.center + shift, cls, rte,
                   base.novelty_q, (base.trust_cls, base.trust_rte), self.n, False, base.n_support)
        # Unlabeled EM refinement, MAP-tied to the transported means.
        kappa = base.n_support / self.n
        z = m.z(buf)
        for _ in range(CONFIG['em_iterations']):
            r = m.class_probability(buf)
            counts = r.sum(0)
            m.cls.means = (r.T @ z + kappa * cls.means) / (counts + kappa)[:, None]
            m.rte.means = (r.T @ buf + kappa * rte.means) / (counts + kappa)[:, None]
        self.modules.append(m)
        self.buffer = []
        self.state = None
        self.log['provisional_created'] += 1


# ---------- non-adaptive references on the same frozen features ----------
class NCMBank:
    """Parent private module WITHOUT its residual adapter: centred, normalised
    cosine prototypes (same scale-20 probability as the parent bank)."""

    def __init__(self, n_classes):
        self.n = n_classes
        self.centers, self.protos = {}, {}

    def commission(self, condition, x_sup, y_sup):
        c = x_sup.mean(0)
        z = unit(x_sup - c)
        self.centers[condition] = c
        self.protos[condition] = np.stack([unit(z[y_sup == k].mean(0)) for k in range(self.n)])

    def module_probability(self, x, condition):
        z = unit(x - self.centers[condition])
        return softmax(CONFIG['logit_scale'] * z @ self.protos[condition].T)


class GaussianBank:
    """Anchor-only Gaussian heads, no online state (head-swap control)."""

    def __init__(self, n_classes):
        self.n = n_classes
        self.modules = {}

    def commission(self, condition, x_sup, y_sup, g_sup):
        center = x_sup.mean(0)
        self.modules[condition] = build_module(condition, center, unit(x_sup - center), x_sup,
                                               onehot(y_sup, self.n), g_sup, y_sup, self.n, True)

    def module_probability(self, x, condition):
        return self.modules[condition].class_probability(x)


def mix(bank, x, active, weights):
    probs = np.stack([bank.module_probability(x, e) for e in active], 1)
    out = (probs * weights[:, :, None]).sum(1)
    return out / out.sum(1, keepdims=True)
