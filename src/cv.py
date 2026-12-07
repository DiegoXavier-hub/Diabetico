"""Validação: StratifiedGroupKFold repetido + métricas (geral e subgrupo de baixo ruído)."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS, N_REPEATS = 5, 3


def similarity_groups(X, thr=0.01):
    """Grupos de espectros quase idênticos (1 − correlação de Pearson < thr, ligação média).
    Não usa rótulos. Evita que réplicas/derivados do mesmo espectro caiam em treino e validação."""
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    D = 1 - np.clip(Z @ Z.T / X.shape[1], -1, 1)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), "average"), thr, "distance")


def splits(y, groups, n_splits=N_SPLITS, n_repeats=N_REPEATS):
    out = []
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=r)
        for k, (tr, va) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
            out.append((r, k, tr, va))
    return out


def metrics(y, p, thr=0.5):
    yh = (p > thr).astype(int)
    return {
        "f1_macro": f1_score(y, yh, average="macro"),
        "precision_macro": precision_score(y, yh, average="macro", zero_division=0),
        "precision_dm": precision_score(y, yh, zero_division=0),
        "recall_dm": recall_score(y, yh),
        "recall_ctrl": recall_score(y, yh, pos_label=0),
        "auc": roc_auc_score(y, p),
    }


def summarize(y, oof, low_noise_mask, thr=0.5):
    """oof: (n_repeats, n) probabilidades out-of-fold. Retorna média ± dp entre repetições."""
    rows = []
    for p in oof:
        m = metrics(y, p, thr)
        yl, pl = y[low_noise_mask], p[low_noise_mask]
        m["lowN_f1_macro"] = f1_score(yl, (pl > thr).astype(int), average="macro")
        m["lowN_bal_acc"] = balanced_accuracy_score(yl, (pl > thr).astype(int))
        m["lowN_auc"] = roc_auc_score(yl, pl)
        rows.append(m)
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def splits_random(y, strata, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=42):
    """CV estratificada simples (sem grupos), repetida: imita o leaderboard, que é uma partição
    aleatória do mesmo conjunto. `strata` = classe × regime de ruído, para manter as proporções."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [(i // n_splits, i % n_splits, tr, va) for i, (tr, va) in enumerate(cv.split(np.zeros(len(y)), strata))]
