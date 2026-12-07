"""Carregamento dos dados da competição (FTIR, controle=0 vs diabetes=1)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TRAIN_CSV = RAW / "kaggle-training set" / "kaggle-training set" / "train_spectra.csv"
TEST_CSV = RAW / "kaggle-test" / "kaggle-test" / "test_spectra.csv"
OUT = ROOT / "outputs"


def load_train():
    df = pd.read_csv(TRAIN_CSV)
    ids = df["id"].to_numpy()
    y = df["class"].astype(int).to_numpy()
    X = df.drop(columns=["id", "class"])
    wn = X.columns.astype(float).to_numpy()
    return ids, X.to_numpy(dtype=np.float64), y, wn


def load_test():
    """Usado SOMENTE na predição final (regra da competição)."""
    df = pd.read_csv(TEST_CSV)
    ids = df["id"].to_numpy()
    X = df.drop(columns=["id"])
    wn = X.columns.astype(float).to_numpy()
    return ids, X.to_numpy(dtype=np.float64), wn
