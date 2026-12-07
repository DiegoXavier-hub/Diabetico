import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import sys
import numpy as np
sys.path.insert(0, str(_ROOT / "src"))
from data import load_train
_, X, y, wn = load_train()
D = str(_ROOT / "outputs/oof_random10") + "/"
P = {"v3": np.load(D + "ts__hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2__xgb.npy"),
     "v4": np.load(D + "ts__@v4__xgb.npy")}
import os
if os.path.exists(D + "ts__@unif72__xgb.npy"):
    P["u72"] = np.load(D + "ts__@unif72__xgb.npy")
FLOOR, N, B = 0.96447, 110, 20000
rng = np.random.default_rng(3)
idx = np.array([rng.choice(len(y), N, replace=False) for _ in range(B)]); yy = y[idx]
def ok(name, t, r):
    pred = (P[name][r][idx] > t).astype(int)
    tp = ((pred == 1) & (yy == 1)).sum(1); tn = ((pred == 0) & (yy == 0)).sum(1)
    fp = ((pred == 1) & (yy == 0)).sum(1); fn = ((pred == 0) & (yy == 1)).sum(1)
    return (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn)) / 2 >= FLOOR
R = range(6)
for n in P:
    e = [((P[n][r] > 0.5) != y).sum() for r in R]
    print(f"{n}: erros por repetição {e}  média {np.mean(e):.2f}")
print("pareado v4 - v3:", [int(((P['v4'][r] > .5) != y).sum() - ((P['v3'][r] > .5) != y).sum()) for r in R])
cands = [(m, t) for m in P for t in (0.5, 0.6, 0.65, 0.7, 0.75)]
single = {c: np.mean([ok(*c, r).mean() for r in R]) for c in cands}
print("sozinha:", " ".join(f"{m}@{t}:{v:.3f}" for (m, t), v in single.items()))
pairs = []
for i, a in enumerate(cands):
    for b in cands[i + 1:]:
        if a == b: continue
        pairs.append((np.mean([(ok(*a, r) | ok(*b, r)).mean() for r in R]), a, b))
pairs.sort(reverse=True)
for p, a, b in pairs[:12]:
    print(f"  {a[0]}@{a[1]} + {b[0]}@{b[1]}: {p:.3f}")
for a, b in [(("v4", .5), ("v3", .5)), (("v4", .5), ("v4", .7)), (("v4", .5), ("v3", .7)), (("v3", .5), ("v4", .7)), (("v3", .5), ("v3", .7))]:
    print(f"  ref {a[0]}@{a[1]} + {b[0]}@{b[1]}: {np.mean([(ok(*a, r) | ok(*b, r)).mean() for r in R]):.3f}")
