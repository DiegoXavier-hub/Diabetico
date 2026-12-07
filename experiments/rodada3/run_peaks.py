import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Posição/largura/assimetria de bandas pela derivada fornecida (cruzamento de zero), e visões de
resíduo com normalização por espectro. Protocolo da biblioteca. Saída: oof_peaks.npz."""
import time
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from common import Xc, yc, wn, Spectral, view_kwargs, oof_scores, auc

WIN = [(1025, 1060), (1065, 1100), (1225, 1265), (1385, 1425), (1435, 1475), (1525, 1565), (1625, 1675),
       (1725, 1755), (2845, 2862), (2865, 2885), (2915, 2940), (2950, 2972), (3250, 3320)]
def peak_feats(X, sg=11):
    D = savgol_filter(X, sg, 2, axis=1)
    out = []
    for lo, hi in WIN:
        m = np.flatnonzero((wn >= lo - 15) & (wn <= hi + 15))
        Dm, w = D[:, m], wn[m]
        feats = []
        for d in Dm:
            # cruzamento + -> - (pico da absorbância) mais forte dentro da janela
            s = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0))
            s = s[(w[s] >= lo) & (w[s] <= hi)]
            if len(s) == 0:
                pos = np.nan
            else:
                j = s[np.argmax(d[s] - d[s + 1])]
                pos = w[j] + (w[j + 1] - w[j]) * d[j] / (d[j] - d[j + 1])
            imax, imin = np.argmax(d), np.argmin(d)
            feats += [pos, w[imin] - w[imax], d[imax], -d[imin], (d[imax] + d[imin]) / (d[imax] - d[imin] + 1e-12)]
        out.append(np.array(feats).reshape(len(Dm), 5) if False else np.array(feats).reshape(-1, 5))
    F = np.hstack(out)
    # imputação simples pela mediana da coluna (sem rótulos)
    med = np.nanmedian(F, 0); F = np.where(np.isnan(F), med, F)
    return F

PK = peak_feats(Xc)
amp = np.hstack([PK[:, 2::5], PK[:, 3::5]])
PKrel = np.hstack([PK[:, 0::5], PK[:, 1::5], PK[:, 4::5], np.log(np.clip(amp, 1e-9, None) / np.clip(amp[:, [6]], 1e-9, None))])
PKrel = np.nan_to_num(PKrel); PK = np.nan_to_num(PK)  # amplitudes relativas à amida I
VIEWS = {"peaks": PK, "peaks_rel": PKrel}
for v in ["hp61_nonbio", "hp7d1_vap", "hp31_fp", "hp7_full", "hp7d1_nonbio"]:
    kw = view_kwargs(v)
    VIEWS[v + "_l2"] = Spectral(wn, norm="l2", **kw).transform(Xc)
    VIEWS[v + "_snv"] = Spectral(wn, norm="snv", **kw).transform(Xc)
MODELS = {"svm0.5": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=0.5 / nf)),
          "svm1": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=1 / nf)),
          "svm2": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=2 / nf)),
          "lr0.1": lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
          "lgbm": lambda nf: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                                            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=1)}
def run(v, mn):
    if mn == "lgbm" and VIEWS[v].shape[1] > 200:
        return None
    return f"{v}@{mn}", oof_scores(VIEWS[v], MODELS[mn])
t0 = time.time()
res = dict(r for r in Parallel(n_jobs=6)(delayed(run)(v, m) for v in VIEWS for m in MODELS) if r)
rows = sorted(((k, auc(o["sel"]), auc(o["val"])) for k, o in res.items()), key=lambda r: -r[1])
for r in rows:
    print(f"{r[0]:30s} sel {r[1]:.4f} val {r[2]:.4f}")
np.savez("oof_peaks.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
print(f"{len(res)} configs, {time.time()-t0:.0f}s")
