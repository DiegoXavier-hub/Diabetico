import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""MiniRocket/MultiRocket nos limpos (ambiente separado com aeon). Protocolo da biblioteca.
Uso: run_rocket.py <n_jobs> [mini|multi]"""
import sys, time, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeClassifierCV, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(_ROOT / "src"))
from preprocess import Spectral, NONBIO_REGIONS, noise_level  # noqa
warnings.filterwarnings("ignore")
df = pd.read_csv(str(_ROOT / "data/raw/kaggle-training set/kaggle-training set/train_spectra.csv"))
y = df["class"].astype(int).to_numpy(); X = df.drop(columns=["id", "class"]); wn = X.columns.astype(float).to_numpy(); X = X.to_numpy(float)
low = np.log10(noise_level(X, wn)) < -3.8
Xc, yc = X[low], y[low]
FOLDS = {s: list(RepeatedStratifiedKFold(n_splits=10, n_repeats=4, random_state=sd).split(Xc, yc)) for s, sd in {"sel": 1001, "val": 2002}.items()}
VAP = [(1300, 2300), (3500, 5000)]
VIEWS = {
    "raw_full_b2": dict(bin=2),
    "hp7_full": dict(hp=7),
    "hp61_nonbio": dict(regions=NONBIO_REGIONS, hp=61),
    "hp7_vap": dict(regions=VAP, hp=7),
    "raw_vap": dict(regions=VAP),
}
CLFS = ("ridge", "lr0.01", "lr0.001")
from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket  # noqa


def make_tf(kind, seed):
    if kind == "mini":
        return MiniRocket(n_kernels=10000, random_state=seed, n_jobs=1)
    return MultiRocket(n_kernels=6250, random_state=seed, n_jobs=1)


def one_fold(v, kind, s, i, tr, va):
    warnings.filterwarnings("ignore")
    A = Spectral(wn, **VIEWS[v]).transform(Xc)[:, None, :].astype(np.float32)
    tf = make_tf(kind, 0).fit(A[tr])
    Ftr, Fva = np.asarray(tf.transform(A[tr])), np.asarray(tf.transform(A[va]))
    zs = {}
    for clf in CLFS:
        if clf == "ridge":
            m = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-1, 5, 13)))
        else:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=float(clf[2:]), max_iter=3000))
        m.fit(Ftr, yc[tr])
        sc, st = m.decision_function(Fva), m.decision_function(Ftr)
        zs[clf] = (sc - st.mean()) / (st.std() + 1e-12)
    return s, i, va, zs


kinds = [sys.argv[2]] if len(sys.argv) > 2 else ["mini", "multi"]
res = {}
for k in kinds:
    for v in VIEWS:
        t0 = time.time()
        out = Parallel(n_jobs=int(sys.argv[1]))(delayed(one_fold)(v, k, s, i, tr, va)
                                                for s in FOLDS for i, (tr, va) in enumerate(FOLDS[s]))
        for c in CLFS:
            o = {s: np.zeros((4, len(yc))) for s in FOLDS}
            for s, i, va, zs in out:
                o[s][i // 10, va] = zs[c]
            a = {s: np.mean([roc_auc_score(yc, r) for r in o[s]]) for s in o}
            name = f"{v}@{k}_{c}"
            res[name] = o
            print(f"{name:34s} sel {a['sel']:.4f} val {a['val']:.4f}  {time.time()-t0:.0f}s", flush=True)
        np.savez(f"oof_rocket_{'_'.join(kinds)}.npz", **{f"{kk}|{s}": vv[s] for kk, vv in res.items() for s in ("sel", "val")})
