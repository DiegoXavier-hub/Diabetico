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
P = {"v4": np.load(D + "ts__@v4__xgb.npy"), "u72": np.load(D + "ts__@unif72__xgb.npy")}
FLOOR, N, B = 0.96447, 110, 30000
rng = np.random.default_rng(5)
idx = np.array([rng.choice(len(y), N, replace=False) for _ in range(B)]); yy = y[idx]
def ok(name, t, r):
    pred = (P[name][r][idx] > t).astype(int)
    tp = ((pred == 1) & (yy == 1)).sum(1); tn = ((pred == 0) & (yy == 0)).sum(1)
    fp = ((pred == 1) & (yy == 0)).sum(1); fn = ((pred == 0) & (yy == 1)).sum(1)
    return (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn)) / 2 >= FLOOR
R = range(6)
for n in P:
    print(n, " ".join(f"{t}:{np.mean([ok(n, t, r).mean() for r in R]):.3f}" for t in (0.4, 0.45, 0.5, 0.55, 0.6)))
for t1 in (0.45, 0.5, 0.55):
    print(f"v4@{t1} + v4@t2:", " ".join(f"{t2}:{np.mean([(ok('v4', t1, r) | ok('v4', t2, r)).mean() for r in R]):.3f}" for t2 in (0.6, 0.65, 0.7, 0.75, 0.8)))
    print(f"v4@{t1} + u72@t2:", " ".join(f"{t2}:{np.mean([(ok('v4', t1, r) | ok('u72', t2, r)).mean() for r in R]):.3f}" for t2 in (0.5, 0.6, 0.65, 0.7, 0.75)))
for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8)]:
    m = (P["v4"] > lo) & (P["v4"] <= hi)
    print(f"v4 p em ({lo},{hi}]: {m.sum(1).mean():.1f} espectros/rep, controles {((y[None]==0)&m).sum(1).mean():.1f}")
