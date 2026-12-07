import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""TabICL (modelo de fundação tabular, BSD-3) nos limpos, sobre PCA (ajustado no treino da dobra) de
visões de resíduo. Protocolo da biblioteca. Uso: run_tabicl.py <visões separadas por vírgula> <k> <n_jobs>"""
import sys, time, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(_ROOT / "src"))
from preprocess import Spectral, NONBIO_REGIONS, BIO_REGIONS, noise_level  # noqa
warnings.filterwarnings("ignore")
df = pd.read_csv(str(_ROOT / "data/raw/kaggle-training set/kaggle-training set/train_spectra.csv"))
y = df["class"].astype(int).to_numpy(); X = df.drop(columns=["id", "class"]); wn = X.columns.astype(float).to_numpy(); X = X.to_numpy(float)
low = np.log10(noise_level(X, wn)) < -3.8
Xc, yc = X[low], y[low]
FOLDS = {s: list(RepeatedStratifiedKFold(n_splits=10, n_repeats=4, random_state=sd).split(Xc, yc)) for s, sd in {"sel": 1001, "val": 2002}.items()}
REG = {"full": None, "nonbio": NONBIO_REGIONS, "vap": [(1300, 2300), (3500, 5000)], "fp": [(900, 1800)], "bio": BIO_REGIONS}
def vk(v):
    kind, reg = v.split("_")
    kw = dict(regions=REG[reg])
    d1 = kind.endswith("d1")
    kw["hp"] = int(kind[2:-2] if d1 else kind[2:]); kw["diff"] = d1
    return kw
def one(v, k, s, i, tr, va):
    warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(2)
    from tabicl import TabICLClassifier
    F = np.hstack([Spectral(wn, **vk(u)).transform(Xc) for u in v.split("+")])
    p = make_pipeline(StandardScaler(), PCA(k, random_state=0)).fit(F[tr])
    m = TabICLClassifier(random_state=0, device="cpu").fit(p.transform(F[tr]), yc[tr])
    pa, pt = m.predict_proba(p.transform(F[va]))[:, 1], m.predict_proba(p.transform(F[tr]))[:, 1]
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, 1))
    sc, st = lg(pa), lg(pt)
    return s, i, va, (sc - st.mean()) / (st.std() + 1e-12)
res = {}
for v in sys.argv[1].split(","):
    k = int(sys.argv[2]); t0 = time.time()
    out = Parallel(n_jobs=int(sys.argv[3]))(delayed(one)(v, k, s, i, tr, va) for s in FOLDS for i, (tr, va) in enumerate(FOLDS[s]))
    o = {s: np.zeros((4, len(yc))) for s in FOLDS}
    for s, i, va, z in out:
        o[s][i // 10, va] = z
    a = {s: np.mean([roc_auc_score(yc, r) for r in o[s]]) for s in o}
    res[f"{v}@tabicl_pca{k}"] = o
    print(f"{v}@tabicl_pca{k}: sel {a['sel']:.4f} val {a['val']:.4f}  {time.time()-t0:.0f}s", flush=True)
    np.savez(f"oof_tabicl_{k}.npz", **{f"{kk}|{s}": vv[s] for kk, vv in res.items() for s in ("sel", "val")})
