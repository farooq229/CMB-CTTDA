"""Held-out test of CFA-Bank (paper 2) under the protocol of paper 1, for one UniFreq variant (base / small / tiny).

Protocol = paper 1 held-out test, unchanged: seeds 40-42, 6 condition orders per seed (order rng [seed, o, 7701], stream rng
[seed, o, 7702]), 4 conditions + recurrence of the first 2, k in {5, 10, 20} labelled windows per class at commissioning,
stream windows 0-39 in batches of 16, support pool 45-64, query windows 85-99 (cmb/paper/cttda8.run_order); new-fault
scenario with fault class F from rng [seed, o, 7703] and stream rng [seed, o, 7704] (cttda8.run_newfault). Metrics code of
paper 1 (A_last, A_avg, BWT, FGT, ECE, labels; novel recall, WAR, FAR, fault queries).

Arms (main scenario)
  ref_lda, source_only          reference (k labels in every condition) and lower bound (paper 1)
  cmb_fs, cmb_op, cmb_dr        paper 1 CMB-FS-PC / CMB-AL-Op-PC / CMB-AL-Drift-PC, unchanged, on the cached features
  cfab_fs, cfab_op, cfab_dr     CFA-Bank with the matching CMB teacher (same label budget as the teacher)
  cfab_*:teacher, :student      views of the same CFA-Bank state: teacher posterior only / student posterior only
Arms (new-fault scenario)
  closed_fs, closed_dr          closed-set twins (paper 1)
  osr_fs, osr_dr                paper 1 open-set CMB (OSR-FS-PC, OSR-Drift-PC)
  cfab_osr_fs, cfab_osr_dr      CFA-Bank with the compensated fault test

Usage (compute node only; the script refuses to run on a login node or outside a SLURM job):
  python cmb/paper2/run_cfab.py task --dataset pu --variant base --features feats/base/pu.npz --mats 'data/PU*.mat'
         --checkpoint ckpt/UniFreq-base --fmctta /path/FMCTTA --tid 0 --out results/paper2
  python cmb/paper2/run_cfab.py summary --out results/paper2
  python cmb/paper2/run_cfab.py selftest            # synthetic signals + random tiny UniFreq, CPU, under 1 min
On Madar every mode goes through sbatch: slurm/cfab.sbatch, slurm/cfab_summary.sbatch, slurm/cfab_selftest.sbatch.
"""
import os, sys, json, glob, time, socket, argparse, copy, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'paper'))
import cfab as CF                                       # noqa: E402
import gcm_core as G                                    # noqa: E402
import cttda8 as C8                                     # noqa: E402
import cttda11 as S                                     # noqa: E402
from cttda4 import Runner                               # noqa: E402
from cttda2 import SHOTS, ORDERS, LENGTH                # noqa: E402
from mcc5_study import blocks                           # noqa: E402

SEEDS_TEST, Q_TEST = (40, 41, 42), (85, 100)
MODES = dict(fs='final_full', op='final', dr='final_auto')
MAIN = ['ref_lda', 'source_only'] + [f'cmb_{m}' for m in MODES] + [a for m in MODES for a in (f'cfab_{m}', f'cfab_{m}:teacher', f'cfab_{m}:student')]
NF = ['closed_fs', 'closed_dr', 'osr_fs', 'osr_dr', 'cfab_osr_fs', 'cfab_osr_dr']
NF_TEACHER = dict(closed_fs='closed', closed_dr='closed_auto', osr_fs='final_full_open', osr_dr='final_auto_open',
                  cfab_osr_fs='final_full_open', cfab_osr_dr='final_auto_open')
TECH = dict(ref_lda='Ref-LDA', source_only='Source-only', cmb_fs='CMB-FS-PC', cmb_op='CMB-AL-Op-PC', cmb_dr='CMB-AL-Drift-PC',
            cfab_fs='CFA-FS', cfab_op='CFA-AL-Op', cfab_dr='CFA-AL-Drift', closed_fs='Closed-FS-PC', closed_dr='Closed-Drift-PC',
            osr_fs='OSR-FS-PC', osr_dr='OSR-Drift-PC', cfab_osr_fs='CFA-OSR-FS', cfab_osr_dr='CFA-OSR-Drift')
for m in MODES: TECH[f'cfab_{m}:teacher'] = TECH[f'cfab_{m}'] + ' (teacher only)'; TECH[f'cfab_{m}:student'] = TECH[f'cfab_{m}'] + ' (student only)'
CUR = {}

def make(a, n, shots):
    if a == 'ref_lda': return CF.FeatArm(Runner('lda_bank', n, shots), shots)
    if a == 'source_only': return CF.FeatArm(Runner('first_only', n, shots), shots)
    if a.startswith('cmb_'): return CF.FeatArm(S.STLRunner(MODES[a[4:]], n, shots, 'base'), shots)
    if ':' in a: m, kind = a.split(':'); return CF.View(CUR[m], kind)
    r = CF.CFABank(S.STLRunner(MODES[a[5:]], n, shots, 'base'), n, shots, CF.ENV['seed']); CUR[a] = r; return r

def make_nf(a, n, shots, F):
    nm = NF_TEACHER[a]
    if a.startswith('cfab_'):
        r = CF.OpenCFABank(CF.OpenCFATeacher(nm, n, shots, F, 'base'), n, shots, CF.ENV['seed']); CUR['NF:' + a] = r; return r
    return CF.FeatArm(S.OpenSTL(nm, n, shots, F, 'base'), shots)

def _diag(r):
    d = dict(r.diag); d['id_frac'] = float(np.mean(d['id_frac'])) if d['id_frac'] else float('nan'); return d

def run(x, y, B, conds, n, shots, seed, dataset, variant, orders=ORDERS, log=print):
    C8.QUERY = Q_TEST; C8.ARMS, C8.NF_ARMS, C8.RNG_ARMS, C8.make, C8.make_nf = MAIN, NF, set(), make, make_nf
    res = []; t0 = time.time()
    for o in range(orders):
        order = [int(c) for c in np.random.default_rng([seed, o, 7701]).choice(conds, LENGTH, replace=False)]
        CF.ENV['seed'] = seed * 100 + o; CUR.clear()
        r = C8.run_order(x, y, B, order, shots, np.random.default_rng([seed, o, 7702]), n)
        for a, v in r.items():
            v = dict(v); v['A_new'] = float(np.mean(v['Amat'][-1][1:]))
            if a in CUR: v['diag'] = _diag(CUR[a])
            res.append(dict(dataset=dataset, variant=variant, shots=shots, seed=seed, o=o, arm=a, **v))
        F = int(np.random.default_rng([seed, o, 7703]).integers(1, n)); CUR.clear()
        r = C8.run_newfault(x, y, B, order, shots, np.random.default_rng([seed, o, 7704]), n, F)
        for a, v in r.items():
            v = dict(v)
            if 'NF:' + a in CUR: v['diag'] = _diag(CUR['NF:' + a])
            res.append(dict(dataset=dataset, variant=variant, shots=shots, seed=seed, o=o, arm='NF:' + a, F=F, **v))
        ok = {a: v['A_last'] for a, v in ((rr['arm'], rr) for rr in res if rr['o'] == o and 'A_last' in rr)}
        log(f'done {dataset} {variant} k={shots} seed={seed} order={order} F={F} | ' +
            ' '.join(f'{a}={ok[a]:.1f}' for a in ('cmb_op', 'cfab_op', 'cmb_dr', 'cfab_dr') if a in ok) + f' | {time.time() - t0:.0f}s')
    return res

# ---------------- real data ----------------
def setup_model(fmctta, ck, n):
    sys.path.insert(0, fmctta); import torch
    from fmctta.model import build_model
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base, _ = build_model(ck, n, classifier='cosine', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
    base = base.to(dev).eval(); base.requires_grad_(False)
    CF.ENV.update(torch=torch, dev=dev, base=base); return base, dev

def task(a):
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'paper')); import tta_bench as TB
    z = np.load(a.features); feats = z['features'].astype(np.float32); y = z['labels'].astype(int); d = z['domains'].astype(int)
    n = int(y.max()) + 1
    conds = sorted(c for c in np.unique(d) if c % 3 != 2) if a.dataset.startswith('mcc5') else sorted(np.unique(d).tolist())
    shots, seed = SHOTS[a.tid // 3], SEEDS_TEST[a.tid % 3]
    out = os.path.join(a.out, a.variant); os.makedirs(out, exist_ok=True); fn = os.path.join(out, f'{a.dataset}-k{shots}-s{seed}.json')
    path, X = TB.find_mat([p for pat in a.mats.split(':') for p in sorted(glob.glob(pat))], y, d)
    if X is None: json.dump(dict(error='no MAT with identical labels/domains'), open(fn, 'w')); sys.exit('No matching MAT')
    base, dev = setup_model(a.fmctta, a.checkpoint, n)
    idx = np.random.default_rng(0).choice(len(X), min(256, len(X)), replace=False)
    with torch.no_grad(): g = torch.cat([base.forward_features(torch.from_numpy(X[idx[i:i + 64]]).to(dev)).float().cpu() for i in range(0, len(idx), 64)]).numpy()
    cos = (g * feats[idx]).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(feats[idx], axis=1) + 1e-12)
    print('feature alignment: min cosine', float(cos.min()), flush=True)
    if cos.min() < 0.999:
        json.dump(dict(error=f'feature cache does not match checkpoint (min cosine {cos.min():.4f})'), open(fn, 'w')); sys.exit('Alignment failed')
    CF.ENV.update(X=X, F=G.unit(feats.astype(np.float64)))
    xi = np.arange(len(y), dtype=np.float64)[:, None]; B = blocks(y, d, conds, n)
    res = run(xi, y, B, conds, n, shots, seed, a.dataset, a.variant, log=lambda s: print(s, flush=True))
    json.dump(dict(mat=path, checkpoint=a.checkpoint, device=str(dev), rows=res), open(fn, 'w'), indent=1); print('saved', fn)

# ---------------- summary ----------------
def summary(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out, '*', '*.json'))):
        J = json.load(open(f)); rows += J.get('rows', [])
        if 'error' in J: print('ERROR', f, J['error'])
    key = lambda r: (r['seed'], r['o']); L = ['CFA-Bank (paper 2) held-out test, protocol of paper 1. A_last etc. in %, mean over runs.',
        'gap closed = (arm - Source-only) / (Ref-LDA - Source-only). Paired = arm minus the CMB arm of the same mode, same runs.']
    for v in ('base', 'small', 'tiny'):
        for ds in ('pu', 'mcc5', 'mcc5order', 'hust', 'cwru'):
            R = [r for r in rows if r['variant'] == v and r['dataset'] == ds]
            if not R: continue
            L += ['', f'===== UniFreq-{v} | {ds.upper()} | runs per k: ' + ', '.join(f'k={s}: {len({key(r) for r in R if r["shots"] == s})}' for s in SHOTS) + ' =====',
                  'k | arm | labels | A_last | A_avg | BWT | FGT | ECE | gap closed | paired vs CMB (mean, wins)']
            g = lambda s, arm, k: np.array([r[k] for r in R if r['shots'] == s and r['arm'] == arm and k in r], float)
            m = lambda s, arm, k: float(np.nanmean(g(s, arm, k))) if len(g(s, arm, k)) else float('nan')
            for s in SHOTS:
                lo, hi = m(s, 'source_only', 'A_last'), m(s, 'ref_lda', 'A_last')
                for arm in MAIN:
                    if not len(g(s, arm, 'A_last')): continue
                    gc = f'{100 * (m(s, arm, "A_last") - lo) / (hi - lo):5.0f}%' if hi - lo >= 1 else '  n/a'
                    pr = ''
                    if arm.startswith('cfab_'):
                        ref = 'cmb_' + arm.split(':')[0][5:]
                        X = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == arm}
                        Y = {key(r): r['A_last'] for r in R if r['shots'] == s and r['arm'] == ref}
                        dd = np.array([X[q] - Y[q] for q in X if q in Y])
                        if len(dd): pr = f'{dd.mean():+.2f} pp, {int((dd > 0).sum())}/{len(dd)}'
                    L.append(f'{s:2d} | {TECH[arm]:30s} | {m(s, arm, "labels"):5.0f} | ' + ' | '.join(f'{m(s, arm, k):6.2f}' for k in ('A_last', 'A_avg', 'BWT', 'FGT', 'ECE')) + f' | {gc} | {pr}')
            L += ['', 'New fault (O3): k | arm | labels | fault queries | old A_last | old FGT | novel recall | BA cond 3-4 | WAR % | FAR %']
            for s in SHOTS:
                for arm in NF:
                    if not len(g(s, 'NF:' + arm, 'old_final_ba')): continue
                    L.append(f'{s:2d} | {TECH[arm]:30s} | {m(s, "NF:" + arm, "labels"):5.0f} | {m(s, "NF:" + arm, "fault_labels"):4.1f} | ' +
                             ' | '.join(f'{m(s, "NF:" + arm, k):6.2f}' for k in ('old_final_ba', 'old_forget', 'f_recall', 'all_ba_new_conditions', 'WAR', 'false_flag')))
            dg = [r['diag'] for r in R if 'diag' in r and not r['arm'].startswith('NF:')]
            if dg: L.append('diagnostics (CFA arms): in-distribution fraction %.2f, adapter updates/run %.0f, scratch steps/run %.0f, entries/run %.1f' % (
                np.nanmean([q['id_frac'] for q in dg]), np.mean([q['train_steps'] for q in dg]), np.mean([q['scratch_steps'] for q in dg]), np.mean([q['entries_created'] for q in dg])))
            dn = [r['diag'] for r in R if 'diag' in r and r['arm'].startswith('NF:')]
            if dn: L.append('fault test: novel windows vetoed by compensation %.1f%% of %d' % (100 * sum(q['comp_veto'] for q in dn) / max(1, sum(q['comp_checked'] for q in dn)), sum(q['comp_checked'] for q in dn)))
    text = '\n'.join(L); open(os.path.join(a.out, 'READOUT.txt'), 'w').write(text); print(text)

# ---------------- self-test (synthetic, CPU) ----------------
def selftest(a):
    import torch
    sys.path.insert(0, a.fmctta)
    from fmctta.model import UniFreqFaultModel
    from fmctta.unifreq.config import UniFreqConfig
    from fmctta.unifreq.unifreq import UniFreqModel
    from fmctta.unifreq import UniFreqProcessor
    torch.manual_seed(0)
    cfg = UniFreqConfig(num_classes=0, num_channels=1, embed_dim=16, heads=2, depth=1, dropout=0.0, window_seconds=0.1,
                        time_patch_seconds=0.0125, time_transformer_layers=1, freq_transformer_layers=1, freq_max_bins=64)
    base = UniFreqFaultModel(UniFreqModel(cfg), cfg, UniFreqProcessor(cfg), torch.nn.Identity(), 'selftest').eval()
    base.requires_grad_(False); dev = torch.device('cpu'); CF.ENV.update(torch=torch, dev=dev, base=base)
    # 4 health classes (harmonic patterns) x 5 conditions (speed scale, gain); 100 windows each, 256 samples
    r = np.random.default_rng(0); n, L_ = 4, 256; t = np.arange(L_) / L_; X, Y, D = [], [], []
    for c, (spd, gain) in enumerate([(1.0, 1.0), (1.3, 0.8), (0.8, 1.4), (1.5, 1.2), (1.15, 0.9)]):
        for k in range(n):
            for _ in range(100):
                f0 = (6 + 5 * k) * spd; s = gain * (np.sin(2 * np.pi * f0 * t + r.uniform(0, 6.3)) + 0.5 * (k % 2) * np.sin(2 * np.pi * 3 * f0 * t))
                X.append(s + 0.6 * r.normal(size=L_)); Y.append(k); D.append(c)
    X = np.array(X, np.float32)[:, None, :]; Y = np.array(Y); D = np.array(D)
    with torch.no_grad(): feats = torch.cat([base.forward_features(torch.from_numpy(X[i:i + 256])) for i in range(0, len(X), 256)]).numpy()
    CF.ENV.update(X=X, F=G.unit(feats.astype(np.float64)))
    # check 1: LoRA with B != 0 changes the features identically with and without autograd (no fused fast path)
    st = CF.Student(copy.deepcopy(base), 0)
    with torch.no_grad():
        for p in st.params[1::2]: p.normal_(0, 0.05)
    z1 = st.features(np.arange(8)).detach(); z2 = st.features(np.arange(8), grad=True).detach(); z0 = torch.from_numpy(CF.ENV['F'][:8]).float()
    print('LoRA check: |grad - nograd| =', float((z1 - z2).abs().max()), ' change vs frozen =', float((z1 - z0).abs().max()))
    assert float((z1 - z2).abs().max()) < 1e-5 and float((z1 - z0).abs().max()) > 1e-4
    st.load(st.zero); assert float((st.features(np.arange(8)) - z0).abs().max()) < 1e-4, 'zero LoRA state must equal the frozen encoder'
    conds = sorted(np.unique(D).tolist()); B = blocks(Y, D, conds, n); xi = np.arange(len(Y), dtype=np.float64)[:, None]
    res = run(xi, Y, B, conds, n, 5, 40, 'synthetic', 'selftest', orders=1)
    for rr in res: print(f"{rr['arm']:22s}", ' '.join(f'{k}={rr[k]:.2f}' for k in ('A_last', 'FGT', 'labels', 'f_recall', 'false_flag', 'fault_labels') if k in rr))
    assert all(np.isfinite(rr.get('A_last', rr.get('old_final_ba', 0))) for rr in res)
    print('SELFTEST OK')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['task', 'summary', 'selftest'])
    for k in ('dataset', 'variant', 'features', 'mats', 'checkpoint', 'out'): p.add_argument('--' + k)
    p.add_argument('--fmctta', default=os.environ.get('FMCTTA', '')); p.add_argument('--tid', type=int, default=0)
    a = p.parse_args()
    h = socket.gethostname().split('.')[0]
    if h.startswith(('login', 'head', 'gateway')): sys.exit('Refusing: login node. Submit with sbatch (Madar login-node rule)')
    if a.mode == 'task' and 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: task mode runs only inside a SLURM job')
    dict(task=task, summary=summary, selftest=selftest)[a.mode](a)
