import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Ganho marginal: v3 (8 membros) + candidato com peso w (em membros). Uso: addon.py oof_x.npz [...]"""
import sys
import numpy as np
from common import auc
base = np.load("oof_base.npz")
E = {s: base[f"ENS_v3|{s}"] for s in ("sel", "val")}
print(f"v3 base: sel {auc(E['sel']):.4f} val {auc(E['val']):.4f}")
rows = []
for f in sys.argv[1:]:
    d = np.load(f)
    names = sorted({k.split("|")[0] for k in d.files})
    for n in names:
        for w in (1, 2, 4):
            a = {s: auc((8 * E[s] + w * d[f"{n}|{s}"]) / (8 + w)) for s in ("sel", "val")}
            rows.append((n, w, a["sel"], a["val"]))
rows.sort(key=lambda r: -r[2])
for r in rows[:25]:
    print(f"{r[0]:30s} w={r[1]} sel {r[2]:.4f} val {r[3]:.4f}")
