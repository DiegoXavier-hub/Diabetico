"""Treina o modelo no treino completo e gera submissions/submission.csv (id,class).

O teste é lido uma única vez, depois do treino, só para predizer.
Uso: python src/train.py
"""
import warnings

import numpy as np
import pandas as pd

from data import SUBMISSIONS, load_test, load_train
from model import LIMIAR, DoisEstagios

warnings.filterwarnings("ignore")


def main():
    _, X, y, wn = load_train()
    modelo = DoisEstagios(wn, seed=0).fit(X, y)
    print(f"treino: {len(y)} espectros ({modelo.limpos(X).sum()} limpos)")

    ids, Xte, wn_te = load_test()
    assert np.allclose(wn, wn_te), "eixos espectrais de treino e teste diferem"
    p = modelo.predict_proba(Xte)

    SUBMISSIONS.mkdir(exist_ok=True)
    sub = pd.DataFrame({"id": ids, "class": (p > LIMIAR).astype(int)})
    sub.to_csv(SUBMISSIONS / "submission.csv", index=False)
    print(f"teste: {len(ids)} espectros ({modelo.limpos(Xte).sum()} limpos); "
          f"preditos diabetes: {sub['class'].mean():.1%} (limiar {LIMIAR})")
    print("submissão:", SUBMISSIONS / "submission.csv")


if __name__ == "__main__":
    main()
