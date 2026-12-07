import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Seleção gulosa (Caruana, com reposição) sobre a união de bibliotecas; seleção na semente 1001,
validação na 2002. Uso: greedy_all.py oof_lib.npz oof_new.npz ... [--start v3]"""
import sys
import numpy as np
from common import auc
files = [a for a in sys.argv[1:] if a.endswith(".npz")]
lib = {}
for f in files:
    d = np.load(f)
    for k in d.files:
        n, s = k.split("|")
        lib.setdefault(n, {})[s] = d[k]
lib = {k: v for k, v in lib.items() if not k.startswith("ENS_")}
print(len(lib), "candidatos")
top = sorted(lib, key=lambda k: -auc(lib[k]["sel"]))[:15]
for k in top:
    print(f"  {k:36s} sel {auc(lib[k]['sel']):.4f} val {auc(lib[k]['val']):.4f}")
start = []
if "--start" in sys.argv:
    start = "hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2".split("+")
sel = list(start)
if sel:
    print(f"início v3: sel {auc(np.mean([lib[s]['sel'] for s in sel], 0)):.4f} val {auc(np.mean([lib[s]['val'] for s in sel], 0)):.4f}")
for step in range(14):
    best = max(lib, key=lambda k: auc(np.mean([lib[s]["sel"] for s in sel + [k]], 0)))
    sel.append(best)
    a_s = auc(np.mean([lib[s]["sel"] for s in sel], 0)); a_v = auc(np.mean([lib[s]["val"] for s in sel], 0))
    print(f"passo {len(sel):2d}: +{best:36s} seleção {a_s:.4f} | validação {a_v:.4f}")
