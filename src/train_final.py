"""Treino final + submissão.

Lê um JSON de seleção (membros "prep__modelo[_tp]" ou "ts:<especialistas>:<global>", o modelo em dois
estágios de twostage.py), treina cada membro no TREINO COMPLETO e só então carrega o teste para
predizer. O teste não participa de nenhuma decisão.
Saídas: submissions/submission.csv (id,class) e outputs/test_probabilities.csv.
Uso: python -I src/train_final.py [--selection outputs/ensemble_selection.json] [--key greedy] [--thr 0.5]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).parent))
from data import OUT, ROOT, load_test, load_train  # noqa: E402
from models import build  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402

warnings.filterwarnings("ignore")


def fit_predict_member(member, X, y, wn, low, Xte, seed=0):
    if member.startswith(("ts:", "tsz:")):
        from twostage import TwoStage
        kind, clean, noisy = member.split(":")
        return TwoStage(wn, clean=clean, noisy=noisy, seed=seed, fusion="z" if kind == "tsz" else "prob"
                        ).fit(X, y).predict_proba(Xte)[:, 1]
    prep, model = member.split("__")
    sp = Spectral(wn, **PREPROCS[prep])
    rng = np.random.default_rng(seed)
    if model.startswith("cnn"):
        from cnn import train_predict
        Xp, Xtp = sp.transform(X), sp.transform(Xte)
        bank = None
        if "_tp" in model:
            r = Xp - savgol_filter(Xp, 7, 2, axis=1)
            bank = r[~low]
        # média de 5 sementes para estabilidade
        return np.mean([train_predict(Xp, y, Xtp, seed=s, resid_tr=bank)[0] for s in range(5)], 0)
    Xtr, ytr = X, y
    if model.endswith("_tp"):
        model = model[:-3]
        R = X[~low] - savgol_filter(X[~low], 15, 2, axis=1)
        clean = np.flatnonzero(low)
        Xtr = np.vstack([X, X[clean] + R[rng.integers(0, len(R), len(clean))]])
        ytr = np.concatenate([y, y[clean]])
    m = build(model, seed=seed).fit(sp.transform(Xtr), ytr)
    return m.predict_proba(sp.transform(Xte))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", default=str(OUT / "ensemble_selection.json"))
    ap.add_argument("--key", default="greedy")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--thr", type=float, default=0.5,
                    help="limiar de p(DM); 0,5 = mínimo de erros esperado. A 2ª seleção final usa um limiar maior "
                         "(proteção contra controles limpos chamados de DM; ver REGISTRO, 3ª rodada)")
    a = ap.parse_args()
    members = json.loads(Path(a.selection).read_text())[a.key]
    print("membros:", members)

    ids, X, y, wn = load_train()
    low = np.log10(noise_level(X, wn)) < -3.8
    test_ids, Xte, wn_te = load_test()            # primeira e única leitura do teste
    assert np.allclose(wn, wn_te), "eixos espectrais de treino e teste diferem"

    probs = {}
    for mem in dict.fromkeys(members):           # cada membro distinto é treinado uma vez
        probs[mem] = fit_predict_member(mem, X, y, wn, low, Xte)
        print(f"  {mem}: média p(DM) no teste = {probs[mem].mean():.3f}", flush=True)
    # média com repetição (a seleção gulosa permite o mesmo membro várias vezes)
    p = np.mean([probs[m] for m in members], 0)
    sub = pd.DataFrame({"id": test_ids, "class": (p > a.thr).astype(int)})
    tmpl = pd.read_csv(ROOT / "submission_template.csv")
    sub = tmpl[["id"]].merge(sub, on="id", how="left")
    assert sub["class"].notna().all() and len(sub) == len(tmpl)
    (ROOT / "submissions").mkdir(exist_ok=True)
    sub.to_csv(ROOT / "submissions" / a.out, index=False)
    pd.DataFrame({"id": test_ids, "p_dm": p, **{k: v for k, v in probs.items()}}).to_csv(
        OUT / f"test_probabilities_{Path(a.out).stem}.csv", index=False)
    print("submissão:", ROOT / "submissions" / a.out, "| prop. DM predita:", sub["class"].mean().round(3))


if __name__ == "__main__":
    main()
