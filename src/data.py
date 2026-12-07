"""Leitura dos dados da competição (espectros FTIR; classe 0 = controle, 1 = diabetes).

Os CSVs não fazem parte do repositório (licença CC BY-NC-ND, uso restrito à disciplina): extraia o zip
do Kaggle em data/raw/ mantendo as pastas originais.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TRAIN_CSV = RAW / "kaggle-training set" / "kaggle-training set" / "train_spectra.csv"
TEST_CSV = RAW / "kaggle-test" / "kaggle-test" / "test_spectra.csv"
OUT = ROOT / "outputs"
SUBMISSIONS = ROOT / "submissions"


def load_train():
    """Retorna (ids, X, y, wn): X tem um espectro por linha; wn são os números de onda (cm⁻¹)."""
    df = pd.read_csv(TRAIN_CSV)
    ids = df["id"].to_numpy()
    y = df["class"].astype(int).to_numpy()
    X = df.drop(columns=["id", "class"])
    wn = X.columns.astype(float).to_numpy()
    return ids, X.to_numpy(dtype=np.float64), y, wn


def load_test():
    """Lido SOMENTE na predição final (regra da competição: o teste não entra em treino nem validação)."""
    df = pd.read_csv(TEST_CSV)
    ids = df["id"].to_numpy()
    X = df.drop(columns=["id"])
    wn = X.columns.astype(float).to_numpy()
    return ids, X.to_numpy(dtype=np.float64), wn
