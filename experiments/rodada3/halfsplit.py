import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Validação da SELEÇÃO em amostras novas: a seleção gulosa vê só a AUC numa metade A dos limpos;
o ensemble escolhido é avaliado na metade B (que não influiu na escolha), com a outra semente de dobras.
Compara (i) biblioteca antiga (como o v3 foi escolhido, 8 passos) e (ii) conjunto ampliado (12 passos)."""
import sys
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedShuffleSplit
from common import yc
def load(files):
    lib = {}
    for f in files:
        d = np.load(f)
        for k in d.files:
            n, s = k.split("|")
            if not n.startswith("ENS_"):
                lib.setdefault(n, {})[s] = d[k]
    # descarta candidatos degenerados (escore constante)
    return {k: v for k, v in lib.items() if np.all(np.std(v["sel"], 1) > 1e-9) and np.all(np.isfinite(v["sel"]))}
def fast_auc(S, yv):
    """S: (..., n) escores; AUC média sobre o penúltimo eixo (repetições)."""
    r = rankdata(S, axis=-1)
    pos = yv == 1; npos, nneg = pos.sum(), (~pos).sum()
    a = (r[..., pos].sum(-1) - npos * (npos + 1) / 2) / (npos * nneg)
    return a.mean(-1)
def greedy(lib, A, steps):
    keys = list(lib)
    S = np.stack([lib[k]["sel"][:, A] for k in keys])   # K x R x nA
    cur, sel = np.zeros_like(S[0]), []
    for t in range(steps):
        a = fast_auc((cur[None] * t + S) / (t + 1), yc[A])
        i = int(np.argmax(a)); sel.append(keys[i]); cur = (cur * t + S[i]) / (t + 1)
    return sel
if __name__ == "__main__":
    OLD = load(["oof_lib.npz"])
    ALL = load([f for f in ["oof_lib.npz", "oof_new.npz", "oof_abs.npz", "oof_peaks.npz", "oof_rocket_mini.npz"]])
    print(len(OLD), len(ALL), "candidatos")
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    sss = StratifiedShuffleSplit(n_splits=ns, test_size=0.5, random_state=7)
    res = {"old": [], "all": [], "all8": []}
    for A, B in sss.split(np.zeros(len(yc)), yc):
        for tag, lib, steps in (("old", OLD, 8), ("all", ALL, 12), ("all8", ALL, 8)):
            sel = greedy(lib, A, steps)
            ens = np.mean([lib[k]["val"] for k in sel], 0)[:, B]
            res[tag].append(float(fast_auc(ens, yc[B])))
        print(f"B: old {res['old'][-1]:.4f}  all12 {res['all'][-1]:.4f}  all8 {res['all8'][-1]:.4f}", flush=True)
    for t in ("all", "all8"):
        d = np.array(res[t]) - np.array(res["old"])
        print(f"{t}: média B {np.mean(res[t]):.4f} vs old {np.mean(res['old']):.4f}; dif {d.mean():+.4f} ± {d.std(ddof=1)/np.sqrt(len(d)):.4f} (ep); melhor em {np.mean(d>0):.0%}")
