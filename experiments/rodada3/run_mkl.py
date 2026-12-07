import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""MKL uniforme (média de kernels RBF, um por visão, cada visão padronizada no treino da dobra) sobre
FAMÍLIAS inteiras de visões, sem escolher visão. Protocolo da biblioteca. Saída: oof_mkl.npz"""
import time, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Xc, yc, wn, Spectral, view_kwargs, FOLDS, NR, K, auc
REGS = ["full", "nonbio", "vap", "fp"]
FAM = {
  "hp_all4reg": [f"{h}_{r}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1") for r in REGS],
  "hp_nonbio_vap_fp": [f"{h}_{r}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1") for r in ("nonbio", "vap", "fp")],
  "hp_full": [f"{h}_full" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1")],
  "hpx_all5reg": [f"{h}_{r}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1") for r in REGS + ["bio"]],
  "allviews": [f"{h}_{r}" for h in ("hp7", "hp15", "hp31", "hp61", "hp7d1", "hp31d1") for r in REGS + ["bio"]]
              + [f"{k}_{r}_b2" for k in ("raw", "d1") for r in REGS + ["bio"]],
}
# pré-computa as visões (sem estado) uma vez
ALLV = sorted({v for vs in FAM.values() for v in vs})
VIEW = {v: Spectral(wn, **view_kwargs(v)).transform(Xc) for v in ALLV}

def fold(views, g, C, s, i, tr, va):
    Ktr, Kva = 0.0, 0.0
    for v in views:
        A = VIEW[v]
        sc = StandardScaler().fit(A[tr]); a, b = sc.transform(A[tr]), sc.transform(A[va])
        gg = g / a.shape[1]
        Ktr = Ktr + rbf_kernel(a, a, gamma=gg); Kva = Kva + rbf_kernel(b, a, gamma=gg)
    Ktr, Kva = Ktr / len(views), Kva / len(views)
    m = SVC(C=C, kernel="precomputed").fit(Ktr, yc[tr])
    st, sv = m.decision_function(Ktr), m.decision_function(Kva)
    return s, i, va, (sv - st.mean()) / (st.std() + 1e-12)

res = {}
jobs = [(f, g, C) for f in FAM for g in (0.5, 1, 2) for C in (10,)]
for f, g, C in jobs:
    t0 = time.time()
    out = Parallel(n_jobs=int(sys.argv[1]))(delayed(fold)(FAM[f], g, C, s, i, tr, va) for s in FOLDS for i, (tr, va) in enumerate(FOLDS[s]))
    o = {s: np.zeros((NR, len(yc))) for s in FOLDS}
    for s, i, va, z in out:
        o[s][i // K, va] = z
    name = f"mklU_{f}@g{g}C{C}"; res[name] = o
    print(f"{name:34s} n_vis={len(FAM[f]):2d} sel {auc(o['sel']):.4f} val {auc(o['val']):.4f}  {time.time()-t0:.0f}s", flush=True)
    np.savez("oof_mkl.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
