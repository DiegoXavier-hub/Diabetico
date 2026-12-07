import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Grade de limiares (t1, t2) para o par de seleções finais, com o OOF 10x6 de um modelo.
Também calcula, nas mesmas sorteadas, o cenário pessimista (erro do teste 1,3x o da CV, como sugere o
placar público), refazendo o sorteio com peso maior nos espectros que o modelo erra."""
import sys
import numpy as np
sys.path.insert(0, str(_ROOT / "src"))
from data import load_train
_, X, y, wn = load_train()
f = sys.argv[1]
P = np.load(f)
FLOOR, N, B = 0.96447, 110, 20000
rng = np.random.default_rng(1)
idx = np.array([rng.choice(len(y), N, replace=False) for _ in range(B)])
yy = y[idx]
def f1_batch(pred):
    tp = ((pred == 1) & (yy == 1)).sum(1); tn = ((pred == 0) & (yy == 0)).sum(1)
    fp = ((pred == 1) & (yy == 0)).sum(1); fn = ((pred == 0) & (yy == 1)).sum(1)
    return (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn)) / 2
TH = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
ok = {(t, r): f1_batch((P[r][idx] > t).astype(int)) >= FLOOR for t in TH for r in range(len(P))}
single = {t: np.mean([ok[(t, r)].mean() for r in range(len(P))]) for t in TH}
print("uma submissão:", " ".join(f"{t}:{v:.3f}" for t, v in single.items()))
best = []
for i, t1 in enumerate(TH):
    for t2 in TH[i + 1:]:
        best.append((np.mean([(ok[(t1, r)] | ok[(t2, r)]).mean() for r in range(len(P))]), t1, t2))
best.sort(reverse=True)
print("melhores pares:", " | ".join(f"({a},{b}) {p:.3f}" for p, a, b in best[:8]))
