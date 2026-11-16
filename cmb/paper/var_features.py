"""ENCODER-SIZE ROUND (VAR): frozen-feature caches for another UniFreq/FreqFault checkpoint (small or tiny).

The paper's results use the UniFreq-base checkpoint (embed 128 per branch, 256-D fused, 1.67 M parameters). This file
caches fused features of a second checkpoint for exactly the same windows, in the same row order, so that the unchanged
held-out test code (cttda11.py test / summary) can be rerun on them. Nothing in the method is retuned.

  python var_features.py <dataset> <reference npz (base features)> <MAT candidates, ':'-separated globs> <new checkpoint dir>
                         <base checkpoint dir> <FMCTTA dir> <out npz>
Checks (all fatal): MAT labels/domains identical to the reference cache; base-checkpoint features recomputed on 256 random
windows agree with the reference cache (cosine >= 0.999), i.e. the raw windows are the ones the base cache was built from;
new feature dimension equals 2 * embed_dim of the new checkpoint's config; all features finite.
"""
import os, sys, glob, json, socket, hashlib, numpy as np
host = socket.gethostname().split('.')[0]
if __name__ == '__main__' and os.environ.get('VAR_SELFTEST') != '1':
    if host.startswith(('login', 'head', 'gateway')) or 'SLURM_JOB_ID' not in os.environ: sys.exit('Refusing: compute node via sbatch only')

def load_mat(path):
    try:
        import h5py
        if h5py.is_hdf5(path):
            with h5py.File(path, 'r') as h: return {k: np.asarray(h[k]) for k in ('data', 'label', 'domain') if k in h}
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
            print('MAT matched', p, x.shape, flush=True); return p, x
        print('MAT label/domain mismatch', p, len(yy), len(y))
    return None, None

sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()

def main(dataset, ref, mats, ck_new, ck_base, fmctta, out):
    sys.path.insert(0, fmctta); import torch
    from fmctta.model import build_model
    z = np.load(ref); feats = z['features'].astype(np.float32); y = z['labels'].astype(int); d = z['domains'].astype(int)
    cands = [p for pat in mats.split(':') for p in sorted(glob.glob(pat))]
    path, X = find_mat(cands, y, d)
    if X is None: sys.exit(f'No MAT with labels/domains identical to {ref}; candidates: {cands}')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); n = int(y.max()) + 1
    def encode(ck, idx, bs):
        m, _ = build_model(ck, n, classifier='cosine', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
        m = m.to(dev).eval().requires_grad_(False); o = []
        with torch.no_grad():
            for i in range(0, len(idx), bs): o.append(m.forward_features(torch.from_numpy(X[idx[i:i + bs]]).to(dev)).float().cpu().numpy())
        return np.concatenate(o)
    idx = np.sort(np.random.default_rng(0).choice(len(X), min(256, len(X)), replace=False))
    BS = int(os.environ.get('VAR_BS', 64)); g = encode(ck_base, idx, BS)
    cos = (g * feats[idx]).sum(1) / (np.linalg.norm(g, axis=1) * np.linalg.norm(feats[idx], axis=1) + 1e-12)
    print('base-cache alignment cosine min', float(cos.min()), flush=True)
    if cos.min() < 0.999: sys.exit(f'Raw windows do not reproduce the base feature cache (min cosine {cos.min():.4f})')
    cfg = json.load(open(os.path.join(ck_new, 'config.json')))
    f = encode(ck_new, np.arange(len(X)), BS)
    if f.shape != (len(X), 2 * int(cfg['embed_dim'])): sys.exit(f'Unexpected feature shape {f.shape} for embed_dim {cfg["embed_dim"]}')
    if not np.isfinite(f).all(): sys.exit('Non-finite features')
    os.makedirs(os.path.dirname(out), exist_ok=True); tmp = out + '.tmp.npz'
    np.savez(tmp, features=f, labels=z['labels'], domains=z['domains']); os.replace(tmp, out)
    json.dump(dict(dataset=dataset, mat=path, reference=ref, model_name=cfg.get('model_name'), embed_dim=cfg['embed_dim'], heads=cfg.get('heads'),
                   feature_dim=int(f.shape[1]), n=int(len(f)), checkpoint_sha256=sha(os.path.join(ck_new, 'model.safetensors')),
                   base_checkpoint_sha256=sha(os.path.join(ck_base, 'model.safetensors')), alignment_cosine_min=float(cos.min()),
                   device=str(dev), host=host), open(out + '.json', 'w'), indent=1)
    print('VAR FEATURE CACHE COMPLETE', dataset, cfg.get('model_name'), f.shape, out, flush=True)

if __name__ == '__main__': main(*sys.argv[1:8])
