"""LITERATURE BASELINE ROUND (BL): continual test-time adaptation methods on the same frozen UniFreq-tiny, under OUR protocol.

Methods (FMCTTA implementations, Madar copy; hyper-parameters = FMCTTA method YAML defaults, stream batch 16):
  Source-only (MLP head), TENT (ICLR'21), EATA (ICML'22, Fisher from the source shots), SAR (ICLR'23), NOTE (NeurIPS'22),
  RoTTA (CVPR'23), CoTTA (CVPR'22), ViDA (ICLR'24), GOLD (FMCTTA port).
Protocol (identical to the held-out test of the STL run, so rows are directly comparable with our arms):
  seeds 40-42, 6 condition orders per seed (order rng [seed, o, 7701], stream rng [seed, o, 7702]), 4 conditions per run,
  k in {5, 10, 20} labelled shots per class of condition 1 (the same support windows our Source-only/Ref-LDA receive),
  stream windows 0-39 per class and condition in batches of 16 (+ recurrence of conditions 1-2), query windows 85-99.
  The source head is trained on the condition-1 shots on frozen UniFreq features (300 full-batch Adam steps, lr 1e-3,
  wd 1e-4); every method then adapts label-free, online, without resets. Labels per run = k x classes (condition 1 only).
  Same metrics code (cttda8.run_order: A_last, A_avg, BWT, FGT, ECE, stream BA).
Raw windows come from the MAT that produced the feature cache; row alignment is verified on every task by recomputing
UniFreq features for 256 rows and requiring cosine >= 0.999 with the cached features (else the task stops).
"""
import os, sys, json, glob, socket, copy, inspect, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cttda8 as C8
from cttda2 import SHOTS, ORDERS, LENGTH
from mcc5_study import blocks

SEEDS_TEST, Q_TEST = (40, 41, 42), (85, 100)
METHODS = ('source', 'tent', 'eata', 'sar', 'note', 'rotta', 'cotta', 'vida', 'gold')
TECH = dict(source='Source-only (UniFreq + MLP head)', tent='TENT', eata='EATA', sar='SAR', note='NOTE', rotta='RoTTA',
            cotta='CoTTA', vida='ViDA', gold='GOLD')
LR = dict(source=0.0, tent=0.0025, eata=0.0025, sar=0.0025, note=1e-4, rotta=1e-3, cotta=0.0025, vida=0.0025, gold=1e-3)
SCOPE = dict(source='default', tent='layernorm', eata='layernorm', sar='layernorm', note='layernorm', rotta='layernorm',
             cotta='all', vida='all', gold='all')
EXTRA = dict(eata=dict(eata_fisher_alpha=1.0, eata_diversity_margin=0.95), vida=dict(vida_learning_rate=1e-5))
ENV = {}

def load_mat(path):
    try:
        import h5py
        if h5py.is_hdf5(path):
            with h5py.File(path, 'r') as h: a = {k: np.asarray(h[k]) for k in ('data', 'label', 'domain') if k in h}
            return a
    except ImportError: pass
    from scipy.io import loadmat
    return loadmat(path, variable_names=['data', 'label', 'domain'])

def find_mat(cands, y, d):
    for p in cands:
        try: a = load_mat(p)
        except Exception as e: print('skip', p, e); continue
        if 'label' not in a or 'domain' not in a: continue
        yy, dd = (np.asarray(a[k]).reshape(-1).astype(int) for k in ('label', 'domain'))
        if len(yy) == len(y) and (yy == y).all() and (dd == d).all():
            x = np.asarray(a['data'], np.float32); x = x[:, None, :] if x.ndim == 2 else x
            print('MAT matched', p, x.shape); return p, x
        print('MAT label/domain mismatch', p, len(yy), len(y))
    return None, None

class TTAArm:
    """Arm interface for cttda8.run_order; x holds row indices into the raw-window array."""
    def __init__(self, method, n, shots):
        self.method, self.n, self.shots, self.labels, self.ad, self.error = method, n, shots, 0, None, ''
    def _raw(self, x): import torch; return torch.from_numpy(ENV['X'][x[:, 0].astype(int)])
    def commission(self, j, xs, ys, gs, rng=None, **kw):
        if j > 0: return                                   # label-free adaptation after condition 1
        import torch; T = ENV['torch']; dev = ENV['dev']; self.labels = len(ys)
        key = (ENV['order_key'], 'head')
        if key not in ENV:                                  # one source model per order, shared by all methods
            m = copy.deepcopy(ENV['base']).to(dev).eval(); m.requires_grad_(False)
            with torch.no_grad(): f = torch.cat([m.forward_features(self._raw(xs[i:i + 64]).to(dev)).float() for i in range(0, len(xs), 64)])
            yt = torch.as_tensor(ys, device=dev); m.head.requires_grad_(True); m.head.train()
            opt = torch.optim.Adam(m.head.parameters(), lr=1e-3, weight_decay=1e-4); torch.manual_seed(ENV['seed'])
            for _ in range(300):
                opt.zero_grad(); torch.nn.functional.cross_entropy(m.head(f), yt).backward(); opt.step()
            m.head.eval(); m.requires_grad_(False)
            protos = torch.stack([f[yt == c].mean(0) for c in range(self.n)])
            ENV[key] = (m, protos, xs.copy(), np.asarray(ys).copy())
        m, protos, sx, sy = ENV[key]; model = copy.deepcopy(m)
        try:
            kw = dict(method=self.method, model=model, device=dev, learning_rate=LR[self.method], num_classes=self.n, steps=1,
                      weight_decay=0.0, parameter_scope=SCOPE[self.method], **EXTRA.get(self.method, {}))
            if self.method == 'gold': kw['gold_source_prototypes'] = protos
            if self.method == 'eata':
                names = T['names'](model, T['scope']('eata', 'layernorm'))
                loader = [(self._raw(sx[i:i + 16]), torch.as_tensor(sy[i:i + 16]), None) for i in range(0, len(sx), 16)]
                kw['fisher'] = T['fisher'](model, loader, dev, names, max_batches=16)
            ok = set(inspect.signature(T['build']).parameters); kw = {k: v for k, v in kw.items() if k in ok}
            self.ad = T['build'](**kw)
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'[:300]; print('ADAPTER FAILED', self.method, self.error, flush=True)
            self.ad = T['build'](method='source', model=model, device=dev, learning_rate=0.0, num_classes=self.n)
    def step(self, x, ytrue, rng=None):
        out = self.ad(self._raw(x).to(ENV['dev']))
        return out.detach().argmax(1).cpu().numpy()
    def predict(self, x):
        import torch
        with torch.no_grad(): p = torch.softmax(self.ad.predict(self._raw(x).to(ENV['dev'])).float(), 1).cpu().numpy()
        return p, None

def setup(fmctta, ck):
    sys.path.insert(0, fmctta); import torch
    from fmctta.model import build_model
    from fmctta.adapters import build_adapter, adaptation_parameter_names, resolve_adaptation_parameter_scope
    from fmctta.source import compute_fisher
    ENV.update(torch=dict(build=build_adapter, names=adaptation_parameter_names, scope=resolve_adaptation_parameter_scope,
                          fisher=compute_fisher), dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), bm=build_model, ck=ck)
    head = os.path.join(fmctta, '.git', 'HEAD'); commit = ''
    try:
        h = open(head).read().strip(); commit = open(os.path.join(fmctta, '.git', h[5:])).read().strip() if h.startswith('ref:') else h
    except Exception: pass
    return commit

def task(dataset, features, mats, outdir, tid, fmctta, ck):
    import torch
    commit = setup(fmctta, ck); method = METHODS[tid % len(METHODS)]; cell = tid // len(METHODS)
    shots, seed = SHOTS[cell // 3], SEEDS_TEST[cell % 3]
    z = np.load(features); feats = z['features'].astype(np.float32); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    cands = [p for pat in mats.split(':') for p in sorted(glob.glob(pat))]
    path, X = find_mat(cands, y, d)
    os.makedirs(outdir, exist_ok=True); out = os.path.join(outdir, f'bl-{dataset}-{method}-task-{tid}.json')
    if X is None: json.dump(dict(error='no MAT with identical labels/domains', candidates=cands), open(out, 'w')); sys.exit('No matching MAT')
    base, _ = ENV['bm'](ck, n, classifier='mlp', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
    base = base.to(ENV['dev']).eval(); base.requires_grad_(False); ENV['base'] = base; ENV['X'] = X
    idx = np.random.default_rng(0).choice(len(X), min(256, len(X)), replace=False)
    with torch.no_grad(): g = torch.cat([base.forward_features(torch.from_numpy(X[idx[i:i + 64]]).to(ENV['dev'])).float().cpu() for i in range(0, len(idx), 64)]).numpy()
    cos = (g * feats[idx]).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(feats[idx], axis=1) + 1e-12)
    print('alignment cosine min', cos.min(), flush=True)
    if cos.min() < 0.999:
        json.dump(dict(error=f'feature alignment failed (min cosine {cos.min():.4f})', mat=path), open(out, 'w')); sys.exit('Alignment failed')
    B = blocks(y, d, conds, n); xi = np.arange(len(y), dtype=np.float64)[:, None]
    C8.QUERY = Q_TEST; C8.ARMS = [method]; C8.RNG_ARMS = set()
    res = []; t0 = time.time()
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        ENV['order_key'] = (seed, o, shots); ENV['seed'] = seed * 100 + o; arms_seen = []
        orig = C8.make; C8.make = lambda a, n_, s: arms_seen.append(TTAArm(a, n_, s)) or arms_seen[-1]
        r = C8.run_order(xi, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n); C8.make = orig
        for k in [k for k in ENV if isinstance(k, tuple)]: ENV.pop(k)
        v = dict(r[method]); v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
        res.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm='bl_' + method, error=arms_seen[0].error, **v))
        print('done', dataset, method, shots, seed, order, f"A_last {v['A_last']:.2f}", f'{time.time() - t0:.0f}s', flush=True)
    json.dump(dict(mat=path, fmctta_commit=commit, device=str(ENV['dev']), rows=res), open(out, 'w'), indent=1)

def summary(blout, stlout, curveout, outfile):
    rows = []; meta = {}
    for f in sorted(glob.glob(os.path.join(blout, 'bl-*.json'))):
        J = json.load(open(f))
        if 'rows' in J: rows += J['rows']; meta.setdefault(J['rows'][0]['dataset'] if J['rows'] else '', J.get('fmctta_commit'))
        else: meta[os.path.basename(f)] = J.get('error')
    for f in sorted(glob.glob(os.path.join(stlout, 'test-*.json'))):
        rows += [r for r in json.load(open(f)) if r['arm'] in ('pc_fs', 'op_base', 'dr_base', 'lda_bank', 'first_only', 'typiclust2', 'lda_1shot')]
    crow = []
    for f in sorted(glob.glob(os.path.join(curveout, 'curve-*.json'))): crow += json.load(open(f))
    OURS = dict(pc_fs='CMB-FS-PC (ours, k-shot every condition)', op_base='CMB-AL-Op-PC (ours, 2 queries/class)',
                dr_base='CMB-AL-Drift-PC (ours, drift-triggered)', lda_bank='Ref-LDA (k-shot every condition)',
                first_only='Source-only LDA (condition-1 shots)', typiclust2='TypiClust-2q (active, same budget as ours)',
                lda_1shot='Rand-1shot (active, 1 label/class)')
    order_ = list(OURS) + ['bl_' + m for m in METHODS]; name = lambda a: OURS.get(a) or TECH[a[3:]] + ' (label-free CTTA)'
    L = ['LITERATURE BASELINE ROUND - held-out test protocol (seeds 40-42, 6 orders, query windows 85-99), frozen UniFreq-tiny.',
         'Label-free CTTA methods use only the condition-1 shots (k x classes labels); our arms numbers are from the STL run (same',
         'orders, streams, support and query windows). BA (%); 18 runs per k; gap closed = (arm - Source-only LDA)/(Ref-LDA - Source-only LDA).',
         f'FMCTTA commit: {sorted(set(v for v in meta.values() if v))}']
    errs = {k: v for k, v in meta.items() if k.startswith('bl-')}
    if errs: L += ['TASK ERRORS:'] + [f'  {k}: {v}' for k, v in errs.items()]
    fails = sorted({(r['arm'], r['error']) for r in rows if r.get('error')})
    if fails: L += ['ADAPTER BUILD FAILURES (arm ran as Source-only, excluded below):'] + [f'  {a}: {e}' for a, e in fails]
    cols = ('A_last', 'A_avg', 'BWT', 'FGT', 'ECE', 'stream_commissioned', 'stream_recurrence')
    for ds in ('cwru', 'pu', 'mcc5', 'mcc5order'):
        R = [r for r in rows if r['dataset'] == ds and not r.get('error')]
        if not R: continue
        m = lambda s, a, k: float(np.mean([r[k] for r in R if r['shots'] == s and r['arm'] == a])) if any(r['shots'] == s and r['arm'] == a for r in R) else float('nan')
        cnt = lambda s, a: sum(1 for r in R if r['shots'] == s and r['arm'] == a)
        L += ['', f'===== {ds.upper()} =====', 'k | method | runs | labels | A_last | A_avg | BWT | FGT | ECE | stream BA | recurrence stream BA | gap closed']
        for s in SHOTS:
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last')
            for a in order_:
                if not cnt(s, a): continue
                gc = f'{100 * (m(s, a, "A_last") - lo) / (hi - lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                L.append(f'{s:2d} | {name(a):44s} | {cnt(s, a):2d} | {m(s, a, "labels"):5.0f} | ' + ' | '.join(f'{m(s, a, k):6.2f}' for k in cols) + f' | {gc}')
            bl = [a for a in order_ if a.startswith('bl_') and cnt(s, a)]
            if bl and cnt(s, 'op_base'):
                best = max(bl, key=lambda a: m(s, a, 'A_last'))
                L.append(f'{s:2d} | >> best label-free CTTA: {name(best)} {m(s, best, "A_last"):.2f}; CMB-AL-Op-PC {m(s, "op_base", "A_last"):.2f} '
                         f'({m(s, "op_base", "A_last") - m(s, best, "A_last"):+.2f} pp), CMB-AL-Drift-PC {m(s, "dr_base", "A_last") - m(s, best, "A_last"):+.2f} pp')
    if crow:
        L += ['', 'LABEL-EFFICIENCY CURVE (held-out protocol): queries per class q in {1,2,3,4} for our operator-mode naming (CMB-AL-Op-PC)',
              'and TypiClust (same budget); bounds: Source-only LDA and Ref-LDA. k | method | q | labels | A_last | A_new | FGT']
        for ds in ('cwru', 'pu', 'mcc5', 'mcc5order'):
            R = [r for r in crow if r['dataset'] == ds]
            if not R: continue
            L.append(f'--- {ds.upper()} ---')
            m = lambda s, a, k: float(np.mean([r[k] for r in R if r['shots'] == s and r['arm'] == a]))
            for s in SHOTS:
                for a in ('first_only',) + tuple(f'cmb_q{q}' for q in (1, 2, 3, 4)) + tuple(f'typi_q{q}' for q in (1, 2, 3, 4)) + ('lda_bank',):
                    if not any(r['shots'] == s and r['arm'] == a for r in R): continue
                    L.append(f'{s:2d} | {a:10s} | {a[-1] if "_q" in a else "-"} | {m(s, a, "labels"):5.0f} | {m(s, a, "A_last"):6.2f} | {m(s, a, "A_new"):6.2f} | {m(s, a, "FGT"):5.2f}')
    L += ['', 'Notes: label-free CTTA methods receive fewer labels than our active arms by design (they never query); the',
          'comparison shows what few targeted expert labels buy. SimATTA (active TTA) has no FMCTTA implementation and is not run.']
    text = '\n'.join(L); open(outfile, 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    if mode == 'task': task(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7], sys.argv[8])
    elif mode == 'summary': summary(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    elif mode == 'selftest':
        import shutil; from scipy.io import savemat
        fm, ck = sys.argv[2], sys.argv[3]; setup(fm, ck); import torch
        r = np.random.default_rng(0); n, NC = 4, 6; X, Y, D = [], [], []
        for c in range(NC):
            for k in range(n):
                t = np.arange(1024) / 1024; f0 = 20 + 15 * k + 3 * c
                X.append(np.sin(2 * np.pi * f0 * t)[None, None] * (1 + 0.2 * c) + 0.3 * r.normal(size=(100, 1, 1024))); Y += [k] * 100; D += [c] * 100
        X = np.concatenate(X).astype(np.float32); Y = np.array(Y); D = np.array(D)
        savemat('/tmp/bl.mat', dict(data=X[:, 0], label=Y, domain=D))
        base, _ = ENV['bm'](ck, n, classifier='mlp', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
        with torch.no_grad(): F = torch.cat([base.forward_features(torch.from_numpy(X[i:i + 32])) for i in range(0, len(X), 32)]).numpy()
        np.savez('/tmp/bl.npz', features=F, labels=Y, domains=D); shutil.rmtree('/tmp/blout', ignore_errors=True)
        import tta_bench as M; M.ORDERS = 1; M.SHOTS = (5,)
        for i, meth in enumerate(M.METHODS):
            M.ENV.clear(); M.task('pu', '/tmp/bl.npz', '/tmp/nomatch*.mat:/tmp/bl.mat', '/tmp/blout', i, fm, ck)
        M.summary('/tmp/blout', '/tmp/c11_test', '/tmp/none', '/tmp/blout/READOUT.txt')
