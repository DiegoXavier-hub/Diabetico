import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import time, itertools
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Xc, yc, wn, oof_scores, auc
from models import PLSDA
from views_abs import absorb, band_feats

MODELS = {"svm0.5": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=0.5 / nf)),
          "svm1": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=1 / nf)),
          "svm2": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=2 / nf)),
          "svmraw1": lambda nf: SVC(C=10, gamma="scale"),
          "lr.01": lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
          "lr.1": lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
          "lr1": lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=5000)),
          "pls5": lambda nf: make_pipeline(StandardScaler(), PLSDA(5)),
          "pls10": lambda nf: make_pipeline(StandardScaler(), PLSDA(10)),
          "pls20": lambda nf: make_pipeline(StandardScaler(), PLSDA(20)),
          "plsns10": lambda nf: PLSDA(10)}
VIEWS = {}
for reg, norm in itertools.product(["fp", "bio", "wide", "am", "lip", "carb", "mid"], ["snv", "am1", "area", "none"]):
    VIEWS[f"abs_{reg}_{norm}"] = absorb(Xc, wn, reg, norm, bin=4 if reg in ("wide", "mid") else 2)
for k in ["ratio", "pairs"]:
    VIEWS[f"band_{k}"] = band_feats(Xc, wn, k)
def run(v, mn):
    return f"{v}@{mn}", oof_scores(VIEWS[v], MODELS[mn])
t0 = time.time()
res = dict(Parallel(n_jobs=18)(delayed(run)(v, m) for v in VIEWS for m in MODELS))
rows = sorted(((k, auc(o["sel"]), auc(o["val"])) for k, o in res.items()), key=lambda r: -r[1])
for r in rows[:40]:
    print(f"{r[0]:28s} sel {r[1]:.4f} val {r[2]:.4f}")
np.savez("oof_abs.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
print(f"{len(res)} configs, {time.time()-t0:.0f}s")
