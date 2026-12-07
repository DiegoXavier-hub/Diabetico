import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import sys, numpy as np
sys.path.insert(0, str(_ROOT / "src"))
from data import load_train
from preprocess import noise_level
from twostage import GATE
ids, X, y, wn = load_train()
low = np.log10(noise_level(X, wn)) < GATE
print("wn first/last", wn[:3], wn[-3:], "step", np.diff(wn)[:3])
m = X.mean(0)
# integrate (cumsum along increasing wn) to see if it's a derivative of an absorbance spectrum
order = np.argsort(wn)
I = np.cumsum(m[order]) * np.mean(np.diff(wn[order]))
for w in [1000, 1080, 1240, 1400, 1450, 1545, 1650, 1740, 2100, 2350, 2930, 3300, 3700]:
    j = np.argmin(abs(wn - w)); k = np.argmin(abs(wn[order] - w))
    print(f"{w:5d}  mean X {m[j]: .5f}   cumsum {I[k]: .5f}")
print("value range", X.min(), X.max(), "frac neg", (X < 0).mean())
# per-spectrum sums and norms
print("row mean (clean/noisy)", X[low].mean(1).mean(), X[~low].mean(1).mean())
print("row std  (clean/noisy)", X[low].std(1).mean(), X[~low].std(1).mean())
print("ids range", ids.min(), ids.max())
print("class by regime: clean", np.bincount(y[low]), "noisy", np.bincount(y[~low]))
