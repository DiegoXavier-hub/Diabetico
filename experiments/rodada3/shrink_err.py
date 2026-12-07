import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Teste em metades com métrica de ERROS: mínimo de erros (melhor limiar) na metade B, que não
participou da seleção. Compara guloso (procedimento do v3) e guloso + uniforme (v4)."""
import re
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from common import yc
src = open(_P(__file__).resolve().parent / "halfsplit.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
ns = {"__file__": str(_P(__file__).resolve().parent / "halfsplit.py")}; exec(src, ns); load, fast_auc, greedy = ns["load"], ns["fast_auc"], ns["greedy"]
OLD = load(["oof_lib.npz"])
U = [k for k in OLD if re.fullmatch(r"hp\d+(d1)?_(full|nonbio|vap|fp)@(0\.5|1|2)", k)]
Uv = np.mean([OLD[k]["val"] for k in U], 0)
def min_err(S, yv):
    """S: (R, n) escores; média sobre R do mínimo de erros em todos os limiares."""
    out = []
    for s in S:
        o = np.argsort(s); ys = yv[o]
        # prever DM para tudo acima do corte c: erros = controles acima + DM abaixo
        dm_below = np.concatenate([[0], np.cumsum(ys == 1)])
        ctrl_above = (ys == 0).sum() - np.concatenate([[0], np.cumsum(ys == 0)])
        out.append((dm_below + ctrl_above).min())
    return float(np.mean(out))
rows = []
for A, B in StratifiedShuffleSplit(n_splits=40, test_size=0.5, random_state=21).split(np.zeros(len(yc)), yc):
    sel = greedy(OLD, A, 8)
    E = np.mean([OLD[k]["val"] for k in sel], 0)
    rows.append({k: min_err(v[:, B], yc[B]) for k, v in {"guloso": E, "uniforme": Uv, "guloso+unif": (E + Uv) / 2}.items()})
base = np.array([r["guloso"] for r in rows])
for k in rows[0]:
    v = np.array([r[k] for r in rows]); d = v - base
    print(f"{k:12s} erros mín. em B (190 limpos) {v.mean():.2f}   dif vs guloso {d.mean():+.2f} ± {d.std(ddof=1)/np.sqrt(len(d)):.2f}  pior em {np.mean(d>0):.0%} melhor em {np.mean(d<0):.0%}")
