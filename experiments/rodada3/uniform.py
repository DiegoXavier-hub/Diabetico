import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Ensembles SEM seleção (média uniforme de famílias inteiras) e top-K por AUC individual escolhido na
metade A e avaliado na metade B. Escores: semente 'val'."""
import re
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from common import yc
from halfsplit import load, fast_auc, greedy
ALL = load(["oof_lib.npz", "oof_new.npz", "oof_abs.npz", "oof_peaks.npz", "oof_rocket_mini.npz"])
def fam(pattern):
    return [k for k in ALL if re.fullmatch(pattern, k)]
FAMS = {
  "lib_svm_hp_g1": r"hp\d+(d1)?_(full|nonbio|vap|fp|bio)@1",
  "lib_svm_hp_all_g": r"hp\d+(d1)?_(full|nonbio|vap|fp|bio)@(0\.5|1|2)",
  "lib_svm_hp_nonbio_vap": r"hp\d+(d1)?_(nonbio|vap)@(0\.5|1|2)",
  "lib_svm_hp_nobio": r"hp\d+(d1)?_(full|nonbio|vap|fp)@(0\.5|1|2)",
  "lib_svm_all": r"(raw|d1|hp\d+(d1)?)_(full|nonbio|vap|fp|bio)(_b2)?@(0\.5|1|2)",
  "lib_all": r"(raw|d1|hp\d+(d1)?)_(full|nonbio|vap|fp|bio)(_b2)?@.*",
  "mkl_all": r"k\d@mkl.*",
  "v3": None,
}
V3 = "hp61_nonbio@1+hp31_fp@1+hp7d1_vap@1+hp61_nonbio@1+hp61_fp@pls20+hp7d1_vap@1+hp31_fp@1+hp7d1_nonbio@2".split("+")
for name, pat in FAMS.items():
    ks = V3 if pat is None else fam(pat)
    a = {s: float(fast_auc(np.mean([ALL[k][s] for k in ks], 0), yc)) for s in ("sel", "val")}
    print(f"{name:24s} n={len(ks):3d}  AUC sel {a['sel']:.4f} val {a['val']:.4f}")
# top-K por AUC individual em A, avaliado em B
sss = StratifiedShuffleSplit(n_splits=20, test_size=0.5, random_state=7)
keys = list(ALL); S = np.stack([ALL[k]["sel"] for k in keys]); V = np.stack([ALL[k]["val"] for k in keys])
out = {K: [] for K in (1, 3, 5, 10, 20, 40, 80)}
for A, B in sss.split(np.zeros(len(yc)), yc):
    single = fast_auc(S[:, :, A], yc[A])
    order = np.argsort(-single)
    for K in out:
        out[K].append(float(fast_auc(V[order[:K]].mean(0)[:, B], yc[B])))
print("top-K (escolhido em A, avaliado em B):", " ".join(f"K={K}: {np.mean(v):.4f}" for K, v in out.items()))
