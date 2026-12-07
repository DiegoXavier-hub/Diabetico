import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import numpy as np
from sklearn.metrics import roc_auc_score
from common import X, y, wn, low, noise_level
A = np.cumsum(X, axis=1)            # absorbância até uma constante (começa em 399 cm-1)
A0 = A - A[:, :1]
def band_max(lo, hi):
    m = (wn >= lo) & (wn <= hi); return A0[:, m].max(1)
stats = {
  "range_full": A0.max(1) - A0.min(1),
  "max_full": A0.max(1),
  "end_minus_start": A0[:, -1],
  "l2_full": np.linalg.norm(A0, axis=1),
  "sum_full": A0.sum(1),
  "amideI": band_max(1600, 1700) - A0[:, np.argmin(abs(wn - 1800))],
  "OH3300": band_max(3200, 3400) - A0[:, np.argmin(abs(wn - 3800))],
  "l2_deriv": np.linalg.norm(X, axis=1),
  "absmax_deriv": np.abs(X).max(1),
  "noise": np.log10(noise_level(X, wn)),
}
for k, v in stats.items():
    cv = v.std() / abs(v.mean())
    a_all = roc_auc_score(y, v); a_c = roc_auc_score(y[low], v[low])
    print(f"{k:16s} mean {v.mean(): .4f} cv {cv:.3f}  clean[{v[low].min():.3f},{v[low].max():.3f}] noisy[{v[~low].min():.3f},{v[~low].max():.3f}]  AUC all {a_all:.3f} clean {a_c:.3f}")
print("argmax wn of A0 (first 10):", wn[A0.argmax(1)][:10].round(0))
print("argmin wn of A0 (first 10):", wn[A0.argmin(1)][:10].round(0))
c = np.corrcoef(stats["noise"][low], np.log(stats["amideI"][low]))[0, 1]
print("corr(log noise, log amideI) clean:", round(c, 3))
c = np.corrcoef(stats["noise"], np.log(np.clip(stats["amideI"], 1e-3, None)))[0, 1]
print("corr(log noise, log amideI) all:", round(c, 3))
