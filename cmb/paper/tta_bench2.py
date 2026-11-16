"""FAIR-BASELINE ROUND (FB): (1) learning-rate tuning of the label-free CTTA baselines on the DEV split, (2) a budget-matched
supervised active fine-tuning baseline (AL-FT, SimATTA-style), (3) held-out TEST with the tuned settings, (4) combined summary.

PROTOCOL (fixed before running, 2026-11-14).
 DEV   seeds 30-32, query windows 70-84, k = 10, 6 orders; PU, MCC5, MCC5-order. Methods TENT, EATA, SAR, CoTTA, ViDA, AL-FT;
       learning rate = FMCTTA default (AL-FT: 1e-4 for LayerNorm) x {0.1, 0.3, 1, 3}.
 SELECT per method: multiplier with the highest mean A_last over the 3 datasets (dev); ties (< 0.05 pp) -> closer to 1.
 TEST  seeds 40-42, query windows 85-99, k in {5,10,20}; same 3 datasets (CWRU saturates at 100% for every arm).
       A method whose selected multiplier is 1 reuses its default-LR test result from the baseline round (identical setting).
 AL-FT (active fine-tuning; SimATTA-style: active sample selection + supervised fine-tuning with source anchoring):
       source model = the same condition-1 head as every baseline; at each new condition's commissioning moment it clusters
       the condition's unlabelled stream windows seen so far (2C k-means on current UniFreq features), queries the most
       typical window per cluster (TypiClust rule) = 2 labels/class/condition (same budget as CMB-AL-Op-PC), then fine-tunes
       the MLP head (lr 1e-3) + all LayerNorm affine parameters (tuned lr) for 50 Adam steps of batch 32 on ALL labelled
       windows so far (source shots + every query: replay against forgetting). No unsupervised updates.
 REPORT per dataset and k: A_last, FGT, ECE, labels; paired difference CMB-AL-Op-PC - AL-FT (> 0 in how many of 18 runs);
       tuned vs default label-free baselines. Corrected label-efficiency curve (original TypiClust arm with q*C clusters).
"""
import os, sys, json, glob, socket, copy, shutil, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tta_bench as TB
import cttda8 as C8
import cttda4 as C4
from cttda2 import SHOTS, ORDERS, LENGTH
from mcc5_study import blocks

SEEDS_DEV, Q_DEV, SEEDS_TEST, Q_TEST = (30, 31, 32), (70, 85), (40, 41, 42), (85, 100)
SWEEP = ('tent', 'eata', 'sar', 'cotta', 'vida', 'ftal'); MULTS = (0.1, 0.3, 1.0, 3.0)
BASE_LR = dict(TB.LR, ftal=1e-4); DEV_DS = ('pu', 'mcc5', 'mcc5order')
TECH = dict(TB.TECH, ftal='AL-FT (active fine-tuning, same budget)')
ENV = TB.ENV

class FTALArm(TB.TTAArm):
    def __init__(self, n, shots, lr):
        super().__init__('source', n, shots); self.lr, self.buf_i, self.buf_y, self.lab_i, self.lab_y = lr, [], [], [], []
    def commission(self, j, xs, ys, gs, rng=None, **kw):
        import torch
        if j == 0:
            TB.TTAArm.commission(self, 0, xs, ys, gs, rng)
            self.model = copy.deepcopy(ENV[(ENV['order_key'], 'head')][0]); self.model.eval().requires_grad_(False)
            self.lab_i = list(xs[:, 0].astype(int)); self.lab_y = list(np.asarray(ys)); self.buf_i, self.buf_y = [], []; return
        if len(self.buf_i) < 4: return
        I = np.array(self.buf_i); Yb = np.array(self.buf_y); dev = ENV['dev']
        with torch.no_grad(): F = torch.cat([self.model.forward_features(torch.from_numpy(ENV['X'][I[a:a + 64]]).to(dev)).float().cpu() for a in range(0, len(I), 64)]).numpy()
        F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
        a = C4.kmeans(F, min(2 * self.n, len(F) // 2), rng if rng is not None else np.random.default_rng(j))
        for c in np.unique(a):
            idx = np.flatnonzero(a == c); Z = F[idx]
            if len(idx) > 1:
                D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); kk = min(20, len(idx) - 1)
                q = idx[int((1.0 / (np.sort(D, 1)[:, 1:kk + 1].mean(1) + 1e-12)).argmax())]
            else: q = idx[0]
            self.lab_i.append(int(I[q])); self.lab_y.append(int(Yb[q])); self.labels += 1
        self.buf_i, self.buf_y = [], []; self._finetune()
    def _finetune(self):
        import torch
        m = self.model; dev = ENV['dev']; T = ENV['torch']
        names = set(T['names'](m, T['scope']('tent', 'layernorm'))); P = dict(m.named_parameters())
        head = list(m.head.parameters()); hid = {id(p) for p in head}
        ln = [P[k] for k in names if k in P and id(P[k]) not in hid]
        for p in head + ln: p.requires_grad_(True)
        opt = torch.optim.Adam([dict(params=head, lr=1e-3), dict(params=ln, lr=self.lr)])
        LI, LY = np.array(self.lab_i), np.array(self.lab_y); g = np.random.default_rng(len(LI))
        for _ in range(50):
            b = g.choice(len(LI), min(32, len(LI)), replace=False)
            x = torch.from_numpy(ENV['X'][LI[b]]).to(dev); y = torch.as_tensor(LY[b], device=dev)
            opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
        m.eval().requires_grad_(False)
    def step(self, x, ytrue, rng=None):
        import torch
        self.buf_i += list(x[:, 0].astype(int)); self.buf_y += list(np.asarray(ytrue))
        with torch.no_grad(): return self.model(self._raw(x).to(ENV['dev'])).argmax(1).cpu().numpy()
    def predict(self, x):
        import torch
        with torch.no_grad(): return torch.softmax(self.model(self._raw(x).to(ENV['dev'])).float(), 1).cpu().numpy(), None

def prep(dataset, features, mats, fmctta, ck):
    import torch
    commit = TB.setup(fmctta, ck)
    z = np.load(features); feats = z['features'].astype(np.float32); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    path, X = TB.find_mat([p for pat in mats.split(':') for p in sorted(glob.glob(pat))], y, d)
    if X is None: raise SystemExit('No matching MAT')
    base, _ = ENV['bm'](ck, n, classifier='mlp', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
    base = base.to(ENV['dev']).eval(); base.requires_grad_(False); ENV['base'] = base; ENV['X'] = X
    idx = np.random.default_rng(0).choice(len(X), min(256, len(X)), replace=False)
    with torch.no_grad(): g = torch.cat([base.forward_features(torch.from_numpy(X[idx[i:i + 64]]).to(ENV['dev'])).float().cpu() for i in range(0, len(idx), 64)]).numpy()
    cos = (g * feats[idx]).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(feats[idx], axis=1) + 1e-12)
    print('alignment cosine min', cos.min(), flush=True)
    if cos.min() < 0.999: raise SystemExit(f'Alignment failed {cos.min():.4f}')
    return y, n, conds, blocks(y, d, conds, n), np.arange(len(y), dtype=np.float64)[:, None], commit

def run(dataset, method, mult, shots, seed, query, data):
    y, n, conds, B, xi, _ = data; lr = BASE_LR[method] * mult; C8.QUERY = query
    C8.ARMS = [method]; C8.RNG_ARMS = set(); TB.LR[method] = lr; rows = []
    for o in range(ORDERS):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        ENV['order_key'] = (seed, o, shots); ENV['seed'] = seed * 100 + o; seen = []
        C8.make = lambda a, n_, s: seen.append(FTALArm(n_, s, lr) if a == 'ftal' else TB.TTAArm(a, n_, s)) or seen[-1]
        r = C8.run_order(xi, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for k in [k for k in ENV if isinstance(k, tuple)]: ENV.pop(k)
        v = dict(r[method]); v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
        rows.append(dict(dataset=dataset, shots=shots, seed=seed, o=o, arm='fb_' + method, mult=mult, lr=lr, error=seen[0].error, **v))
        print('done', dataset, method, mult, shots, seed, order, f"A_last {v['A_last']:.2f}", flush=True)
    return rows

def dev_task(dataset, features, mats, outdir, tid, fmctta, ck):
    method, mult, seed = SWEEP[tid // 12], MULTS[(tid % 12) // 3], SEEDS_DEV[tid % 3]
    rows = run(dataset, method, mult, 10, seed, Q_DEV, prep(dataset, features, mats, fmctta, ck))
    os.makedirs(outdir, exist_ok=True); json.dump(rows, open(os.path.join(outdir, f'dev-{dataset}-{method}-x{mult:g}-s{seed}.json'), 'w'))

def select(devdir, outfile):
    rows = [r for f in sorted(glob.glob(os.path.join(devdir, 'dev-*.json'))) for r in json.load(open(f))]
    L = ['DEV LR SWEEP (seeds 30-32, query windows 70-84, k = 10): mean A_last (%) per dataset; selection = best mean over datasets.',
         'method | multiplier | lr | ' + ' | '.join(DEV_DS) + ' | mean | FGT mean | runs']; sel = {}
    for m in SWEEP:
        sc = {}
        for x in MULTS:
            R = [r for r in rows if r['arm'] == 'fb_' + m and abs(r['mult'] - x) < 1e-9]
            per = [np.mean([r['A_last'] for r in R if r['dataset'] == d]) if any(r['dataset'] == d for r in R) else np.nan for d in DEV_DS]
            sc[x] = float(np.mean(per)) if not np.any(np.isnan(per)) else -np.inf
            L.append(f'{TECH[m]:40s} | x{x:<4g} | {BASE_LR[m] * x:.2e} | ' + ' | '.join(f'{p:6.2f}' for p in per) +
                     f' | {sc[x]:6.2f} | {np.mean([r["FGT"] for r in R]) if R else np.nan:5.2f} | {len(R)}')
        best = max(sc.values()); sel[m] = min([x for x in MULTS if sc[x] >= best - 0.05], key=lambda x: abs(np.log(x)))
        L.append(f'  -> selected x{sel[m]:g}')
    json.dump(sel, open(outfile, 'w')); text = '\n'.join(L); open(os.path.join(devdir, 'DEV_SWEEP.txt'), 'w').write(text); print(text)

def test_task(dataset, features, mats, outdir, tid, fmctta, ck, selfile, prevbl):
    method, cell = SWEEP[tid // 9], tid % 9; shots, seed = SHOTS[cell // 3], SEEDS_TEST[cell % 3]
    mult = json.load(open(selfile))[method]; out = os.path.join(outdir, f'test-{dataset}-{method}-c{cell}.json'); os.makedirs(outdir, exist_ok=True)
    if method != 'ftal' and mult == 1.0:
        f = os.path.join(prevbl, f'bl-{dataset}-{method}-task-{cell * 9 + TB.METHODS.index(method)}.json')
        rows = [dict(r, arm='fb_' + method, mult=1.0, reused=True) for r in json.load(open(f))['rows']]
        json.dump(rows, open(out, 'w')); print('reused default-LR result', f); return
    json.dump(run(dataset, method, mult, shots, seed, Q_TEST, prep(dataset, features, mats, fmctta, ck)), open(out, 'w'))

def summary(testdir, selfile, devdir, prevbl, stlout, curvedir, outfile):
    sel = json.load(open(selfile)); rows = [r for f in sorted(glob.glob(os.path.join(testdir, 'test-*.json'))) for r in json.load(open(f))]
    for f in sorted(glob.glob(os.path.join(prevbl, 'bl-*.json'))):
        J = json.load(open(f)); rows += [dict(r, arm='def_' + r['arm'][3:]) for r in J.get('rows', [])]
    for f in sorted(glob.glob(os.path.join(stlout, 'test-*.json'))):
        rows += [r for r in json.load(open(f)) if r['arm'] in ('pc_fs', 'op_base', 'dr_base', 'lda_bank', 'first_only', 'typiclust2', 'lda_1shot')]
    NM = dict(pc_fs='CMB-FS-PC (ours, k-shot every condition)', op_base='CMB-AL-Op-PC (ours, 2 queries/class)',
              dr_base='CMB-AL-Drift-PC (ours, drift-triggered)', lda_bank='Ref-LDA (k-shot every condition)',
              first_only='Source-only LDA', typiclust2='TypiClust-2q (same budget)', lda_1shot='Rand-1shot', fb_ftal=TECH['ftal'])
    for m in SWEEP[:-1]: NM['fb_' + m] = f'{TECH[m]} tuned (x{sel[m]:g})'; NM['def_' + m] = f'{TECH[m]} default LR'
    for m in ('source', 'note', 'rotta', 'gold'): NM['def_' + m] = f'{TB.TECH[m]} default LR'
    order_ = ['pc_fs', 'op_base', 'dr_base', 'lda_bank', 'typiclust2', 'lda_1shot', 'fb_ftal'] + [f'fb_{m}' for m in SWEEP[:-1]] + \
             [f'def_{m}' for m in ('source', 'note', 'rotta', 'gold') + SWEEP[:-1]] + ['first_only']
    key = lambda r: (r['seed'], r['o'])
    L = ['FAIR-BASELINE ROUND - held-out test (seeds 40-42, 6 orders, query windows 85-99), frozen UniFreq-tiny. BA (%); 18 runs per k.',
         'Tuned = learning rate selected on the dev split (seeds 30-32, windows 70-84); default = FMCTTA default (baseline round).',
         f'Selected multipliers: {sel}']
    if os.path.exists(os.path.join(devdir, 'DEV_SWEEP.txt')): L += ['', open(os.path.join(devdir, 'DEV_SWEEP.txt')).read()]
    fails = sorted({(r['arm'], r['error']) for r in rows if r.get('error')})
    if fails: L += ['ADAPTER FAILURES (excluded):'] + [f'  {a}: {e}' for a, e in fails]
    for ds in DEV_DS:
        R = [r for r in rows if r['dataset'] == ds and not r.get('error')]
        g = lambda s, a, k: [r[k] for r in R if r['shots'] == s and r['arm'] == a]
        m = lambda s, a, k: float(np.mean(g(s, a, k))) if g(s, a, k) else float('nan')
        L += ['', f'===== {ds.upper()} =====', 'k | method | runs | labels | A_last | A_avg | FGT | ECE | gap closed']
        for s in SHOTS:
            lo, hi = m(s, 'first_only', 'A_last'), m(s, 'lda_bank', 'A_last')
            for a in order_:
                if not g(s, a, 'A_last'): continue
                gc = f'{100 * (m(s, a, "A_last") - lo) / (hi - lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                L.append(f'{s:2d} | {NM[a]:44s} | {len(g(s, a, "A_last")):2d} | {m(s, a, "labels"):5.0f} | ' +
                         ' | '.join(f'{m(s, a, k):6.2f}' for k in ('A_last', 'A_avg', 'FGT', 'ECE')) + f' | {gc}')
            X = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == 'op_base'}
            for b in ('fb_ftal', 'typiclust2'):
                Yd = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == b}; d = np.array([X[q] - Yd[q] for q in X if q in Yd])
                if len(d): L.append(f'{s:2d} | >> CMB-AL-Op-PC - {NM[b]}: {d.mean():+.2f} pp, > 0 in {int((d > 0).sum())}/{len(d)}')
            lf = [a for a in order_ if a.startswith(('fb_', 'def_')) and a != 'fb_ftal' and g(s, a, 'A_last')]
            if lf:
                b = max(lf, key=lambda a: m(s, a, 'A_last'))
                L.append(f'{s:2d} | >> best label-free CTTA (tuned or default): {NM[b]} {m(s, b, "A_last"):.2f}; CMB-AL-Op-PC {m(s, "op_base", "A_last") - m(s, b, "A_last"):+.2f} pp')
    crow = [r for f in sorted(glob.glob(os.path.join(curvedir, 'curve-*.json'))) for r in json.load(open(f))]
    if crow:
        L += ['', 'LABEL-EFFICIENCY CURVE (corrected: TypiClust = original typiclust2 arm with q*C clusters; typiclust2 rerun as check)',
              'k | q | ours labels | ours A_last | TypiClust labels | TypiClust A_last | ours - TypiClust (> 0 in n/18) | check typi_q2 = typiclust2']
        for ds in ('cwru',) + DEV_DS:
            R = [r for r in crow if r['dataset'] == ds]
            if not R: continue
            L.append(f'--- {ds.upper()} (Source-only / Ref-LDA at each k shown as q = 0 / ref) ---')
            mm = lambda s, a, k: float(np.mean([r[k] for r in R if r['shots'] == s and r['arm'] == a]))
            for s in SHOTS:
                L.append(f'{s:2d} | 0 | {mm(s, "first_only", "labels"):5.0f} | {mm(s, "first_only", "A_last"):6.2f} | ref-LDA {mm(s, "lda_bank", "labels"):5.0f} | {mm(s, "lda_bank", "A_last"):6.2f}')
                for q in (1, 2, 3, 4):
                    X = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == f'cmb_q{q}'}
                    Yd = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == f'typi_q{q}'}; d = np.array([X[k] - Yd[k] for k in X if k in Yd])
                    chk = f'{mm(s, "typi_q2", "A_last") - mm(s, "typiclust2", "A_last"):+.3f}' if q == 2 else ''
                    L.append(f'{s:2d} | {q} | {mm(s, f"cmb_q{q}", "labels"):5.0f} | {mm(s, f"cmb_q{q}", "A_last"):6.2f} | {mm(s, f"typi_q{q}", "labels"):5.0f} | '
                             f'{mm(s, f"typi_q{q}", "A_last"):6.2f} | {d.mean():+.2f} ({int((d > 0).sum())}/{len(d)}) | {chk}')
    text = '\n'.join(L); open(outfile, 'w').write(text); print(text)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode != 'selftest':
        h = socket.gethostname().split('.')[0]
        if h.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')
    a = sys.argv
    if mode == 'dev': dev_task(a[2], a[3], a[4], a[5], int(a[6]), a[7], a[8])
    elif mode == 'select': select(a[2], a[3])
    elif mode == 'test': test_task(a[2], a[3], a[4], a[5], int(a[6]), a[7], a[8], a[9], a[10])
    elif mode == 'summary': summary(a[2], a[3], a[4], a[5], a[6], a[7], a[8])
    elif mode == 'selftest':
        import tta_bench2 as M; M.ORDERS = 1; fm, ck = a[2], a[3]
        for p in ('/tmp/fbdev', '/tmp/fbtest'): shutil.rmtree(p, ignore_errors=True)
        data = M.prep('pu', '/tmp/bl.npz', '/tmp/bl.mat', fm, ck)
        rows = M.run('pu', 'ftal', 1.0, 5, 40, M.Q_TEST, data)
        print('FTAL', rows[0]['labels'], round(rows[0]['A_last'], 2), round(rows[0]['FGT'], 2), rows[0]['error'])
        rows = M.run('pu', 'tent', 0.1, 5, 40, M.Q_TEST, data); print('TENT x0.1', round(rows[0]['A_last'], 2), rows[0]['lr'])
