"""Benchmark: pré-processamentos × modelos, CV agrupada repetida, SOMENTE no treino.

Uso: python -I src/benchmark.py [--models a,b] [--preps p,q] [--tag nome]
Saídas: outputs/oof/<prep>__<model>.npy (probabilidades OOF) e outputs/benchmark_<tag>.csv
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).parent))
from cv import N_REPEATS, similarity_groups, splits, summarize  # noqa: E402
from data import OUT, load_train  # noqa: E402
from models import MODEL_NAMES, build  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402

warnings.filterwarnings("ignore")
OOF = OUT / "oof"; OOF.mkdir(parents=True, exist_ok=True)


def run_fold(model_name, Xp, y, tr, va, seed):
    m = build(model_name, seed=seed)
    m.fit(Xp[tr], y[tr])
    return va, m.predict_proba(Xp[va])[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--preps", default=",".join(PREPROCS))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()

    ids, X, y, wn = load_train()
    groups = similarity_groups(X)
    low = np.log10(noise_level(X, wn)) < -3.8
    folds = splits(y, groups)
    print(f"n={len(y)} grupos={groups.max()} baixo-ruído={low.sum()} folds={len(folds)}", flush=True)

    rows = []
    for prep in a.preps.split(","):
        Xp = Spectral(wn, **PREPROCS[prep]).transform(X)
        for mname in a.models.split(","):
            t0 = time.time()
            res = Parallel(n_jobs=a.jobs)(delayed(run_fold)(mname, Xp, y, tr, va, r) for r, k, tr, va in folds)
            oof = np.zeros((N_REPEATS, len(y)))
            for (r, k, tr, va), (vidx, p) in zip(folds, res):
                oof[r, vidx] = p
            np.save(OOF / f"{prep}__{mname}.npy", oof)
            s = summarize(y, oof, low)
            row = {"prep": prep, "model": mname, "dim": Xp.shape[1], "sec": round(time.time() - t0, 1)}
            row.update({k: round(v[0], 4) for k, v in s.items()})
            row["f1_sd"] = round(s["f1_macro"][1], 4)
            rows.append(row)
            print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    df.to_csv(OUT / f"benchmark_{a.tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["prep", "model", "f1_macro", "f1_sd", "recall_dm", "recall_ctrl", "precision_macro", "auc",
                  "lowN_f1_macro", "lowN_bal_acc", "lowN_auc", "sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
