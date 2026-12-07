import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Simulação do privado (110 espectros sorteados do treino, OOF da CV 10x6): P(F1 >= 0,96447) para uma
submissão e para pares (a nota privada final é a MELHOR das duas seleções)."""
import sys
import numpy as np
sys.path.insert(0, str(_ROOT / "src"))
from data import load_train
_, X, y, wn = load_train()
D = str(_ROOT / "outputs/oof_random10") + "/"
M = {"v3": "ts__hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2__xgb.npy",
     "v3c": "ts__hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1__xgb.npy",
     "lb": "ts__svm_nonbio+svm_hp7+svm_hp31__xgb.npy",
     "lb2": "ts__svm_nonbio+svm_hp7+svm_hp31+svm_hp7d1__xgb.npy"}
P = {k: np.load(D + f) for k, f in M.items()}
FLOOR, N, B = 0.96447, 110, 20000
rng = np.random.default_rng(0)
idx = np.array([rng.choice(len(y), N, replace=False) for _ in range(B)])   # B x N
yy = y[idx]
def f1_batch(pred):     # pred: B x N
    tp = ((pred == 1) & (yy == 1)).sum(1); tn = ((pred == 0) & (yy == 0)).sum(1)
    fp = ((pred == 1) & (yy == 0)).sum(1); fn = ((pred == 0) & (yy == 1)).sum(1)
    return (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn)) / 2
def pass_rate(name, thr, rep):
    return f1_batch((P[name][rep][idx] > thr).astype(int)) >= FLOOR
print("Uma submissão — P(F1 privado >= piso), média nas 6 repetições da CV; erros esperados em 110")
for name in M:
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        pr = np.mean([pass_rate(name, thr, r).mean() for r in range(6)])
        err = np.mean([((P[name][r] > thr) != y).mean() * N for r in range(6)])
        print(f"  {name:4s} thr {thr:.2f}: P = {pr:.3f}   erros esperados {err:.2f}")
print("Pares (melhor das duas):")
pairs = [(("v3", .5), ("v3c", .5)), (("v3", .5), ("lb", .5)), (("v3", .5), ("v3", .35)), (("v3", .5), ("v3", .65)),
         (("v3", .5), ("v3", .75)), (("v3", .5), ("v3", .25)), (("v3", .4), ("v3", .6)), (("v3", .5), ("v3", .8)),
         (("v3", .5), ("v3", .9)), (("v3", .5), ("v3", .7))]
for (a, ta), (b, tb) in pairs:
    pr = np.mean([(pass_rate(a, ta, r) | pass_rate(b, tb, r)).mean() for r in range(6)])
    print(f"  {a}@{ta} + {b}@{tb}: P = {pr:.3f}")
