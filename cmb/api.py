"""Thin, documented interface to the experiment code in ``cmb/paper`` (which is kept unchanged).

Nothing in this file re-implements the method: every call is forwarded to the classes and functions that
produced the results of the paper, so that the public interface and the reported numbers cannot drift apart.
"""
import os, sys, json
import numpy as np

_PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper')
if _PAPER not in sys.path: sys.path.insert(0, _PAPER)
import gcm_core as _G            # noqa: E402
import cttda8 as _C8             # noqa: E402
import cttda11 as _S             # noqa: E402


class paper:
    """Namespace giving direct access to the unchanged experiment modules."""
    core, protocol, heldout = _G, _C8, _S


#: operating modes of the paper -> internal runner names
MODES = {'few-shot': 'final_full',     # CMB-FS-PC      : k labelled windows per class for every new condition
         'operator': 'final',          # CMB-AL-Op-PC   : operator flags the change, 2 expert labels per class
         'autonomous': 'final_auto'}   # CMB-AL-Drift-PC: drift detector flags the change, 2 expert labels per class


class CMB:
    """Condition-Module Bank on frozen features.

    Parameters
    ----------
    n_classes : number of health classes C
    shots     : labelled windows per class at commissioning (k)
    mode      : 'few-shot', 'operator' or 'autonomous'

    The features passed to every method must be L2-normalised (use :func:`CMB.normalise`).

    Expert answers are *simulated*: ``step`` receives the true labels of the batch and reads them only for the
    windows the method decides to query (and for diagnostics). For deployment, replace them by the answers of
    an annotator for the queried windows.
    """

    def __init__(self, n_classes, shots, mode='operator'):
        if mode not in MODES: raise ValueError(f'mode must be one of {sorted(MODES)}')
        self.mode, self.n_classes, self.shots = mode, n_classes, shots
        self._r = _S.STLRunner(MODES[mode], n_classes, shots, 'base')
        self._r.arm_name = mode; self._j = 0

    @staticmethod
    def normalise(x):
        """L2-normalise raw encoder features (rows)."""
        return _G.unit(np.asarray(x, np.float64))

    def commission(self, x_support, y_support, seed=0):
        """Announce a condition and hand over its labelled support windows (k per class, sorted by class).

        The first call builds the first module. Later calls are what the operator does when a condition
        changes: the few-shot mode uses the labels; the operator mode only takes the signal and names the
        condition from the stream; the autonomous mode ignores the call.
        """
        ys = np.asarray(y_support, int); gs = np.concatenate([np.arange((ys == c).sum()) % 2 for c in range(self.n_classes)])
        self._r.commission(self._j, x_support, ys, gs, rng=np.random.default_rng([self._j, self.shots, 99])); self._j += 1

    def step(self, x_batch, y_expert, rng):
        """Process one unlabelled batch online (routing, drift test, naming, calibration); returns predictions."""
        return self._r.step(x_batch, y_expert, rng)

    def predict_proba(self, x):
        """Mixed class posterior of the bank for windows ``x`` (no state change)."""
        return self._r.predict(x)[0]

    def predict(self, x):
        return self.predict_proba(x).argmax(1)

    @property
    def expert_labels(self):
        """Number of expert labels used so far (support labels included)."""
        return int(self._r.labels)

    @property
    def n_modules(self):
        return len(self._r.bank.mods)


def synthetic_features(path, n_classes=14, n_conditions=6, dim=256, per_block=100, seed=3, noise=3.0):
    """Write a synthetic feature cache (same layout as the real caches: features, labels, domains)."""
    r = np.random.default_rng(seed); cls = r.normal(size=(n_classes, dim)) * 0.9; X, Y, D = [], [], []
    for c in range(n_conditions):
        shift = r.normal(size=dim) * 1.2; rot = r.normal(size=(n_classes, dim)) * 0.5
        for k in range(n_classes):
            X.append(cls[k] + shift + rot[k] + noise * r.normal(size=(per_block, dim))); Y += [k] * per_block; D += [c] * per_block
    np.savez(path, features=np.vstack(X).astype(np.float32), labels=np.array(Y), domains=np.array(D)); return path


_FINAL = ('pc_fs', 'op_base', 'dr_base')


def run_protocol(features, dataset, shots=10, seed=40, split='test', orders=None, new_fault=True, arms='paper'):
    """Run the evaluation protocol of the paper on a feature cache and return one result row per run and method.

    features : ``.npz`` with ``features`` (N x D), ``labels`` (0..C-1) and ``domains`` (condition ids); every
               (class, condition) pair needs at least 100 windows in time order
    dataset  : 'pu', 'cwru', 'mcc5' or 'mcc5order' (for the MCC5 caches every third condition id is skipped)
    split    : 'test' (query windows 85-99; the paper uses seeds 40-42) or 'dev' (70-84; seeds 30-32)
    arms     : 'paper' reproduces the held-out test exactly (it also runs the rejected label-refinement variants,
               because all active methods share one random stream); 'final' runs only the three CMB modes and
               the reference methods, which is faster and statistically equivalent but not bit-identical
    """
    if arms not in ('paper', 'final'): raise ValueError("arms must be 'paper' or 'final'")
    main, nf = _S.test_arms('stl_l0')
    if arms == 'final':
        for a in [a for a in _S.SPEC if a not in _FINAL]: del _S.SPEC[a]
        main = list(_S.SPEC) + ['lda_bank', 'first_only', 'lda_1shot', 'typiclust2']; nf = nf[:5]
    _C8.QUERY = _S.Q_TEST if split == 'test' else _S.Q_DEV
    _C8.ARMS, _C8.NF_ARMS, _C8.RNG_ARMS, _C8.make, _C8.make_nf = main, nf, set(_S.SPEC), _S.make, _S.make_nf
    x, y, n, conds, B = _S._load(features, dataset); res = []
    for o in range(orders or _S.ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, _S.LENGTH, replace=False)]
        _S.LIVE.clear(); r = _C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        _S._collect(res, r, dataset, shots, seed, o)
        if new_fault:
            F = int(np.random.default_rng([seed, o, 7703]).integers(1, n))
            _S.LIVE.clear(); r = _C8.run_newfault(x, y, B, order, shots, np.random.default_rng([seed, o, 7704]), n, F)
            _S._collect(res, r, dataset, shots, seed, o, prefix='NF:', F=F)
    return res


def summarise(rows, keys=('A_last', 'A_avg', 'FGT', 'BWT', 'ECE', 'labels')):
    """Mean of the main metrics per method; returns {paper name: {metric: mean}} for the closed-set runs."""
    out = {}
    for a in dict.fromkeys(r['arm'] for r in rows if not r['arm'].startswith('NF:')):
        R = [r for r in rows if r['arm'] == a]
        out[_S.TECH.get(a, a)] = {k: float(np.mean([r[k] for r in R if k in r])) for k in keys if any(k in r for r in R)}
    return out
