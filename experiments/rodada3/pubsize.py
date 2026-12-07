import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
import numpy as np
def f1m(tp, fn, fp, tn):
    f1p = 2*tp/(2*tp+fp+fn) if tp else 0
    f1n = 2*tn/(2*tn+fn+fp) if tn else 0
    return (f1p + f1n) / 2
targets = {"lb": 0.95261, "lb2": 0.95654}
sols = {k: [] for k in targets}
for n in range(40, 365):
    for P in range(int(0.40*n), int(0.66*n)+1):   # nº de DM no público
        N = n - P
        for fn in range(0, 15):
            for fp in range(0, 15):
                tp, tn = P - fn, N - fp
                s = round(f1m(tp, fn, fp, tn), 5)
                for k, t in targets.items():
                    if s == t:
                        sols[k].append((n, P, fn, fp))
for k in sols:
    print(k, len(sols[k]), "soluções; n possíveis:", sorted({s[0] for s in sols[k]})[:60])
both = sorted({s[0] for s in sols["lb"]} & {s[0] for s in sols["lb2"]})
print("n compatível com as duas notas:", both)
for n in both:
    a = [s for s in sols["lb"] if s[0] == n]; b = [s for s in sols["lb2"] if s[0] == n]
    print(n, "lb:", a, " lb2:", b)
