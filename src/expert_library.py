"""Biblioteca de especialistas para os espectros de baixo ruído + seleção gulosa (só treino).

Visões (twostage.view_kwargs): cru, diferença, resíduo hp7/15/31/61 e diferença do resíduo, em 5 regiões.
Modelos: SVM RBF (gamma 0,5/1/2 por n_features), logística, PLS-DA 10/20. Cada configuração gera escores
fora da dobra padronizados (CV estratificada 10 dobras × 4 repetições, só nos limpos) em DUAS sementes:
a seleção gulosa (Caruana, com reposição) usa uma e a outra serve só para validar, evitando otimismo.
Saídas: outputs/expert_library.csv, outputs/expert_library_selection.json e outputs/expert_library_oof.npz.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from data import OUT, load_train  # noqa: E402
from models import PLSDA  # noqa: E402
from preprocess import Spectral, noise_level  # noqa: E402
from twostage import GATE, REGION_SETS, view_kwargs  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = {"sel": 1001, "val": 2002}
NR, K, STEPS = 4, 10, 15
MODELS = {"0.5": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=0.5 / nf)),
          "1": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=1 / nf)),
          "2": lambda nf: make_pipeline(StandardScaler(), SVC(C=10, gamma=2 / nf)),
          "lr": lambda nf: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)),
          "pls10": lambda nf: make_pipeline(StandardScaler(), PLSDA(10)),
          "pls20": lambda nf: make_pipeline(StandardScaler(), PLSDA(20))}


def views():
    out = []
    for r in REGION_SETS:
        out += [f"raw_{r}_b2", f"d1_{r}_b2"] + [f"hp{h}_{r}" for h in (7, 15, 31, 61)] + [f"hp7d1_{r}", f"hp31d1_{r}"]
    return out


def main():
    ids, X, y, wn = load_train()
    low = np.log10(noise_level(X, wn)) < GATE
    Xc, yc = X[low], y[low]
    F = {v: Spectral(wn, **view_kwargs(v)).transform(Xc) for v in views()}
    folds = {s: list(RepeatedStratifiedKFold(n_splits=K, n_repeats=NR, random_state=sd).split(Xc, yc))
             for s, sd in SEEDS.items()}

    def run(v, mn):
        warnings.filterwarnings("ignore")
        out = {}
        for s, cv in folds.items():
            A, oof = F[v], np.zeros((NR, len(yc)))
            for i, (tr, va) in enumerate(cv):
                m = MODELS[mn](A.shape[1]).fit(A[tr], yc[tr])
                sc, st = np.ravel(m.decision_function(A[va])), np.ravel(m.decision_function(A[tr]))
                oof[i // K, va] = (sc - st.mean()) / (st.std() + 1e-12)
            out[s] = oof
        return f"{v}@{mn}", out

    t0 = time.time()
    res = dict(Parallel(n_jobs=11)(delayed(run)(v, m) for v in F for m in MODELS))
    # escores fora da dobra de todas as configurações (usados em experiments/rodada3: viés de seleção)
    np.savez_compressed(OUT / "expert_library_oof.npz", **{f"{k}|{s}": v[s] for k, v in res.items() for s in ("sel", "val")})
    auc = lambda o: float(np.mean([roc_auc_score(yc, r) for r in o]))  # noqa: E731
    tab = pd.DataFrame([(k, auc(o["sel"]), auc(o["val"])) for k, o in res.items()],
                       columns=["especialista", "auc_selecao", "auc_validacao"]).sort_values("auc_selecao", ascending=False)
    tab.to_csv(OUT / "expert_library.csv", index=False)
    print(f"{len(res)} configurações em {time.time() - t0:.0f}s")
    print(tab.head(15).round(4).to_string(index=False))
    sel, hist = [], []
    for step in range(STEPS):
        best = max(res, key=lambda k: auc(np.mean([res[s]["sel"] for s in sel + [k]], 0)))
        sel.append(best)
        a_s, a_v = auc(np.mean([res[s]["sel"] for s in sel], 0)), auc(np.mean([res[s]["val"] for s in sel], 0))
        hist.append({"passo": step + 1, "adicionado": best, "auc_selecao": round(a_s, 4), "auc_validacao": round(a_v, 4)})
        print(f"passo {step + 1:2d}: +{best:24s} seleção {a_s:.4f} | validação {a_v:.4f}")
    (OUT / "expert_library_selection.json").write_text(json.dumps({"passos": hist}, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
