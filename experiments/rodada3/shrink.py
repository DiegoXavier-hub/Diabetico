import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Seleção gulosa na metade A (como o v3) vs. mistura com ensembles sem seleção, avaliados na metade B."""
import re
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from common import yc
import importlib.util, sys
src = open(_P(__file__).resolve().parent / "halfsplit.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
ns = {"__file__": str(_P(__file__).resolve().parent / "halfsplit.py")}; exec(src, ns)
load, fast_auc, greedy = ns["load"], ns["fast_auc"], ns["greedy"]
OLD = load(["oof_lib.npz"]); ALL = load(["oof_lib.npz", "oof_new.npz", "oof_abs.npz", "oof_peaks.npz"])
U = [k for k in OLD if re.fullmatch(r"hp\d+(d1)?_(full|nonbio|vap|fp)@(0\.5|1|2)", k)]
Uv = np.mean([OLD[k]["val"] for k in U], 0)
keys = list(ALL); S = np.stack([ALL[k]["sel"] for k in keys]); V = np.stack([ALL[k]["val"] for k in keys])
rows = []
for A, B in StratifiedShuffleSplit(n_splits=30, test_size=0.5, random_state=11).split(np.zeros(len(yc)), yc):
    sel = greedy(OLD, A, 8)
    E = np.mean([OLD[k]["val"] for k in sel], 0)
    order = np.argsort(-fast_auc(S[:, :, A], yc[A])); T20 = V[order[:20]].mean(0)
    r = {"greedy": E, "uniforme": Uv, "top20": T20, "greedy+unif": (E + Uv) / 2, "greedy+top20": (E + T20) / 2,
         "greedy+unif+top20": (E + Uv + T20) / 3}
    rows.append({k: float(fast_auc(v[:, B], yc[B])) for k, v in r.items()})
base = np.array([r["greedy"] for r in rows])
for k in rows[0]:
    v = np.array([r[k] for r in rows]); d = v - base
    print(f"{k:20s} B {v.mean():.4f}   dif vs greedy {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f}  melhor em {np.mean(d>0):.0%}")
