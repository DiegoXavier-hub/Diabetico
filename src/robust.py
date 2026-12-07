"""Robustez ao atalho "ruído → classe": augmentation por transplante de ruído + testes de estresse.

Para cada fold (mesma CV agrupada, só treino):
  - aug=tp: cada espectro de BAIXO ruído do treino ganha uma cópia somada ao resíduo de alta
    frequência (X − SG(X)) de um espectro de ALTO ruído do treino (mesmo rótulo do espectro limpo).
  - Testes de estresse na validação (contrafactuais do regime de aquisição):
      stress_dm_noisy  : DM de baixo ruído + ruído transplantado  → % ainda classificados DM
      stress_ctrl_clean: controles de alto ruído suavizados (SG)   → % ainda classificados controle
    Um modelo que aprendeu bioquímica deve manter as predições; um que aprendeu o atalho, não.
Uso: python -I src/robust.py --models plsda,svm_lin --preps bio_sg_b2 --aug tp --tag x
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).parent))
from cv import N_REPEATS, similarity_groups, splits, summarize  # noqa: E402
from data import OUT, load_train  # noqa: E402
from models import build  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402

warnings.filterwarnings("ignore")


def residual(X):
    return X - savgol_filter(X, 15, 2, axis=1)


def run_fold(mname, prep, X, y, wn, low, tr, va, seed, aug):
    rng = np.random.default_rng(seed)
    sp = Spectral(wn, **PREPROCS[prep])
    Xtr, ytr = X[tr], y[tr]
    R = residual(X[tr][~low[tr]])                       # banco de ruído (só treino)
    if aug == "tp":
        clean = np.flatnonzero(low[tr])
        Xa = X[tr][clean] + R[rng.integers(0, len(R), len(clean))]
        Xtr = np.vstack([Xtr, Xa]); ytr = np.concatenate([ytr, y[tr][clean]])
    m = build(mname, seed=seed)
    m.fit(sp.transform(Xtr), ytr)
    p = m.predict_proba(sp.transform(X[va]))[:, 1]
    # estresse
    yv, lv = y[va], low[va]
    dm_clean = X[va][(yv == 1) & lv]
    ctrl_noisy = X[va][(yv == 0) & ~lv]
    s1 = s2 = np.nan
    if len(dm_clean):
        Xs = dm_clean + R[rng.integers(0, len(R), len(dm_clean))]
        s1 = (m.predict_proba(sp.transform(Xs))[:, 1] > 0.5).mean()
    if len(ctrl_noisy):
        Xs = savgol_filter(ctrl_noisy, 15, 2, axis=1)
        s2 = (m.predict_proba(sp.transform(Xs))[:, 1] <= 0.5).mean()
    return va, p, s1, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="plsda,svm_lin,logreg,svm_rbf,lgbm")
    ap.add_argument("--preps", default="full_b4,bio_sg_b2")
    ap.add_argument("--aug", default="none")
    ap.add_argument("--tag", default="robust")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    ids, X, y, wn = load_train()
    groups = similarity_groups(X)
    low = np.log10(noise_level(X, wn)) < -3.8
    folds = splits(y, groups)
    rows = []
    for prep in a.preps.split(","):
        for mname in a.models.split(","):
            res = Parallel(n_jobs=a.jobs)(delayed(run_fold)(mname, prep, X, y, wn, low, tr, va, 100 * r + k, a.aug)
                                          for r, k, tr, va in folds)
            oof = np.zeros((N_REPEATS, len(y)))
            for (r, k, tr, va), (vidx, p, _, _) in zip(folds, res):
                oof[r, vidx] = p
            suffix = "" if a.aug == "none" else f"_{a.aug}"
            if a.aug != "none":   # sem augmentation, as OOF do benchmark já existem
                np.save(OUT / "oof" / f"{prep}__{mname}{suffix}.npy", oof)
            s = summarize(y, oof, low)
            row = {"prep": prep, "model": mname + suffix}
            row.update({k: round(v[0], 4) for k, v in s.items()})
            row["stress_dm_noisy"] = round(np.nanmean([x[2] for x in res]), 4)
            row["stress_ctrl_clean"] = round(np.nanmean([x[3] for x in res]), 4)
            rows.append(row)
            print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"robust_{a.tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["prep", "model", "f1_macro", "recall_dm", "recall_ctrl", "auc", "lowN_f1_macro", "lowN_bal_acc",
                  "lowN_auc", "stress_dm_noisy", "stress_ctrl_clean"]].to_string(index=False))


if __name__ == "__main__":
    main()
