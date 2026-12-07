import os as _os, shutil as _sh, sys as _sys  # noqa: E401  (cabeçalho: caminhos relativos ao repositório)
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parents[2]
_OUTD = _ROOT / "outputs" / "rodada3"; _OUTD.mkdir(parents=True, exist_ok=True)
if not (_OUTD / "oof_lib.npz").exists() and (_ROOT / "outputs" / "expert_library_oof.npz").exists():
    _sh.copy(_ROOT / "outputs" / "expert_library_oof.npz", _OUTD / "oof_lib.npz")
_sys.path.insert(0, str(_P(__file__).resolve().parent)); _os.chdir(_OUTD)
"""Banco de testes nos espectros limpos (mesmo protocolo de src/expert_library.py):
CV estratificada 10 dobras x 4 repetições em duas sementes (1001 = seleção, 2002 = validação);
escores fora da dobra padronizados pela média/dp dos escores no treino da dobra."""
import sys, warnings
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src"))
from data import load_train  # noqa
from preprocess import Spectral, noise_level  # noqa
from twostage import GATE, view_kwargs  # noqa
warnings.filterwarnings("ignore")
SEEDS = {"sel": 1001, "val": 2002}
NR, K = 4, 10

ids, X, y, wn = load_train()
low = np.log10(noise_level(X, wn)) < GATE
Xc, yc, idc = X[low], y[low], ids[low]
FOLDS = {s: list(RepeatedStratifiedKFold(n_splits=K, n_repeats=NR, random_state=sd).split(Xc, yc))
         for s, sd in SEEDS.items()}

def score_of(m, A):
    if hasattr(m, "decision_function"):
        return np.ravel(m.decision_function(A))
    return m.predict_proba(A)[:, 1]

def oof_scores(F, make_model, seeds=("sel", "val"), fold_transform=None):
    """F: matriz de atributos (n_limpos x d) OU função (Xtr, Xva) -> (Atr, Ava) ajustada só no treino."""
    warnings.filterwarnings("ignore")
    out = {}
    for s in seeds:
        oof = np.zeros((NR, len(yc)))
        for i, (tr, va) in enumerate(FOLDS[s]):
            if callable(F):
                Atr, Ava = F(Xc[tr], Xc[va], yc[tr])
            else:
                Atr, Ava = F[tr], F[va]
            m = make_model(Atr.shape[1]).fit(Atr, yc[tr])
            sc, st = score_of(m, Ava), score_of(m, Atr)
            oof[i // K, va] = (sc - st.mean()) / (st.std() + 1e-12)
        out[s] = oof
    return out

def auc(o):
    return float(np.mean([roc_auc_score(yc, r) for r in o]))
