"""Cache frozen UniFreq / FreqFault features for a windowed dataset.

  python scripts/extract_features.py --mat data/PU_windows.mat --checkpoint ckpt/UniFreq-base --fmctta /path/to/FMCTTA --out feats/pu.npz

Input MAT file (v5 or v7.3): `data` (N x L or N x channels x L, float), `label` (N, 0..C-1), `domain` (N, condition id).
Windows of one (class, condition) pair must be stored in time order. The encoder is loaded through the FMCTTA
code base (https://github.com/Bojian-Chen/FMCTTA), exactly as in the paper; features are saved un-normalised.
"""
import os, sys, json, hashlib, argparse
import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--mat', required=True); p.add_argument('--checkpoint', required=True, help='folder with config.json and model.safetensors')
p.add_argument('--fmctta', required=True, help='path of a clone of the FMCTTA repository'); p.add_argument('--out', required=True)
p.add_argument('--batch', type=int, default=64)
a = p.parse_args()
sys.path.insert(0, a.fmctta)
import torch
from fmctta.model import build_model

def load_mat(path):
    try:
        import h5py
        if h5py.is_hdf5(path):
            with h5py.File(path, 'r') as h: return {k: np.asarray(h[k]) for k in ('data', 'label', 'domain')}
    except ImportError: pass
    from scipy.io import loadmat
    return loadmat(path, variable_names=['data', 'label', 'domain'])

m = load_mat(a.mat); x = np.asarray(m['data'], np.float32); x = x[:, None, :] if x.ndim == 2 else x
y, d = (np.asarray(m[k]).reshape(-1).astype(np.int64) for k in ('label', 'domain'))
assert len(x) == len(y) == len(d), 'data, label and domain must have the same length'
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, _ = build_model(a.checkpoint, int(y.max()) + 1, classifier='cosine', classifier_dropout=0.0, feature_branch='fused', local_files_only=True)
model = model.to(dev).eval().requires_grad_(False); out = []
with torch.no_grad():
    for i in range(0, len(x), a.batch): out.append(model.forward_features(torch.from_numpy(x[i:i + a.batch]).to(dev)).float().cpu().numpy())
f = np.concatenate(out); assert np.isfinite(f).all()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez(a.out, features=f, labels=y, domains=d)
sha = lambda q: hashlib.sha256(open(q, 'rb').read()).hexdigest()
json.dump(dict(mat=a.mat, checkpoint_sha256=sha(os.path.join(a.checkpoint, 'model.safetensors')), feature_dim=int(f.shape[1]), n=int(len(f)),
               classes=int(y.max()) + 1, conditions=sorted(set(d.tolist())), device=str(dev)), open(a.out + '.json', 'w'), indent=1)
print('saved', a.out, f.shape)
