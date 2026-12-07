import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""OOF (protocolo da biblioteca) dos especialistas do v3 e do v3c; salva em oof_base.npz."""
import time
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Xc, yc, wn, Spectral, view_kwargs, oof_scores, auc
from models import PLSDA

def fac(mn):
    if mn == "lr":
        return lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
    if mn.startswith("pls"):
        k = int(mn[3:]); return lambda nf: make_pipeline(StandardScaler(), PLSDA(k))
    g = float(mn); return lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=g / nf))

V3 = "hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2".split("+")
uniq = list(dict.fromkeys(V3))
def run(name):
    v, mn = name.split("@")
    F = Spectral(wn, **view_kwargs(v)).transform(Xc)
    return name, oof_scores(F, fac(mn))
t0 = time.time()
res = dict(Parallel(n_jobs=6)(delayed(run)(n) for n in uniq))
for n, o in res.items():
    print(f"{n:22s} sel {auc(o['sel']):.4f} val {auc(o['val']):.4f}")
for tag, members in [("v3", V3), ("v3c", ["hp61_nonbio@1", "hp31_fp@1", "hp7d1_vap@1"])]:
    e = {s: np.mean([res[m][s] for m in members], 0) for s in ("sel", "val")}
    print(f"{tag}: sel {auc(e['sel']):.4f} val {auc(e['val']):.4f}")
    res["ENS_" + tag] = e
np.savez("oof_base.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
print(f"{time.time()-t0:.0f}s")
