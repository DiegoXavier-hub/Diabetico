"""Avaliação "proxy do leaderboard": CV estratificada simples 5×3 (sem grupos), SOMENTE no treino.

Por quê: o conjunto de teste é uma partição aleatória do mesmo conjunto (ids intercalados), então a
nota pública se parece mais com uma CV aleatória do que com a CV agrupada (que é pessimista de
propósito). Mantemos a CV agrupada como referência de robustez (--cv grouped).

Especificação dos modelos (--models, separados por vírgula):
  g:<prep>:<modelo>          modelo global de models.build sobre PREPROCS[prep]
  ts:<especialista>:<global> TwoStage (twostage.py): especialista nos limpos + global nos ruidosos
  tsz:<especialistas>:<global> idem, com fusão por escores padronizados e calibração única
Saídas: outputs/oof_<cv>/<nome>.npy (3 × n) e outputs/lb_proxy_<cv>_<tag>.csv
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
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from cv import N_REPEATS, metrics, similarity_groups, splits, splits_random  # noqa: E402
from data import OUT, load_train  # noqa: E402
from models import build  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402
from twostage import GATE, TwoStage  # noqa: E402

warnings.filterwarnings("ignore")


def make(spec, wn, seed):
    kind, a, b = spec.split(":")
    if kind in ("ts", "tsz"):
        return None, TwoStage(wn, clean=a, noisy=b, seed=seed, fusion="z" if kind == "tsz" else "prob")
    return Spectral(wn, **PREPROCS[a]), build(b, seed)


def run_fold(spec, X, y, wn, tr, va, seed):
    warnings.filterwarnings("ignore")
    prep, m = make(spec, wn, seed)
    T = (lambda A: A) if prep is None else prep.transform
    m.fit(T(X[tr]), y[tr])
    return va, m.predict_proba(T(X[va]))[:, 1]


def report(y, oof, low, thr=0.5):
    rows = []
    for p in oof:
        yh = (p > thr).astype(int)
        m = metrics(y, p, thr)
        m["erros"] = int((yh != y).sum())
        m["erros_limpos"] = int((yh[low] != y[low]).sum())
        m["erros_ruidosos"] = int((yh[~low] != y[~low]).sum())
        m["bal_acc_limpo"] = balanced_accuracy_score(y[low], yh[low])
        rows.append(m)
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--cv", default="random", choices=["random", "grouped"])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    a = ap.parse_args()

    ids, X, y, wn = load_train()
    low = np.log10(noise_level(X, wn)) < GATE
    if a.cv == "random":
        folds = splits_random(y, y + 2 * (~low), n_splits=a.folds, n_repeats=a.repeats)
    else:
        folds = splits(y, similarity_groups(X), n_splits=a.folds, n_repeats=a.repeats)
    cvname = a.cv if a.folds == 5 else f"{a.cv}{a.folds}"
    odir = OUT / f"oof_{cvname}"; odir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.models.split(","):
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs)(delayed(run_fold)(spec, X, y, wn, tr, va, r) for r, k, tr, va in folds)
        oof = np.zeros((a.repeats, len(y)))
        for (r, k, tr, va), (vidx, p) in zip(folds, res):
            oof[r, vidx] = p
        name = spec.replace(":", "__")
        np.save(odir / f"{name}.npy", oof)
        s = report(y, oof, low)
        row = {"modelo": spec, "sec": round(time.time() - t0, 1)}
        row.update({k: round(v[0], 4) for k, v in s.items()})
        row["f1_sd"] = round(s["f1_macro"][1], 4)
        rows.append(row)
        print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
    out = OUT / f"lb_proxy_{cvname}_{a.tag}.csv"
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.modelo.isin(df.modelo)], df]).sort_values("f1_macro", ascending=False)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[["modelo", "f1_macro", "f1_sd", "erros", "erros_limpos", "erros_ruidosos", "bal_acc_limpo",
                  "recall_dm", "recall_ctrl", "auc", "sec"]].to_string(index=False))


if __name__ == "__main__":
    main()
