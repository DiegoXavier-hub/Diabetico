"""Estudo complementar na base externa real e grande (CDC Diabetes Health Indicators, 253.680 pessoas).

Mesma filosofia metodológica do problema FTIR: PLS-DA como baseline quimiométrico + modelos de
última geração (LightGBM, XGBoost, CatBoost, TabPFN), CV estratificada 5-fold, F1-macro.
Base desbalanceada (13,9% positivos) ⇒ o limiar de decisão é escolhido por F1-macro numa
partição de validação interna do fold de treino (nunca no fold de teste).
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from models import PLSDA  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "external"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data" / "external" / "cdc_diabetes_health_indicators.csv")
y = df.pop("Diabetes_binary").to_numpy().astype(int)
X = df.to_numpy(dtype=np.float32)
print(X.shape, y.mean().round(4), flush=True)


def make(name, seed):
    if name == "plsda":
        return make_pipeline(StandardScaler(), PLSDA(n_components=8, scale=False))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=8)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", random_state=seed, n_jobs=8)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=800, learning_rate=0.08, depth=6, random_seed=seed, verbose=0,
                                  thread_count=8, allow_writing_files=False)
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, random_state=seed, device="cpu",
                                                           n_estimators=4, ignore_pretraining_limits=True)
    raise ValueError(name)


def best_thr(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    return grid[np.argmax([f1_score(y, (p > t).astype(int), average="macro") for t in grid])]


rows = []
cv = StratifiedKFold(5, shuffle=True, random_state=0)
ALL = ["plsda", "logreg", "lgbm", "xgb", "catboost", "tabpfn"]
# uso: python -I src/external_study.py [modelo,modelo]  (padrão: todos; atualiza só as linhas rodadas)
RUN = sys.argv[1].split(",") if len(sys.argv) > 1 else ALL
for name in RUN:
    t0 = time.time(); fold_m = []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        Xtr, ytr = X[tr], y[tr]
        if name == "tabpfn":   # foundation model: contexto limitado ⇒ subamostra estratificada do treino
            Xtr, _, ytr, _ = train_test_split(Xtr, ytr, train_size=5000, stratify=ytr, random_state=k)
            te = np.random.default_rng(k).choice(te, 10000, replace=False)
        Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, stratify=ytr, random_state=k)
        m = make(name, k).fit(Xf, yf)
        thr = best_thr(yv, m.predict_proba(Xv)[:, 1])
        m = make(name, k).fit(Xtr, ytr)
        p = m.predict_proba(X[te])[:, 1]; yh = (p > thr).astype(int)
        fold_m.append({"f1_macro": f1_score(y[te], yh, average="macro"),
                       "precision_macro": precision_score(y[te], yh, average="macro"),
                       "recall_dm": recall_score(y[te], yh), "recall_ctrl": recall_score(y[te], yh, pos_label=0),
                       "auc": roc_auc_score(y[te], p), "thr": thr})
        if name == "tabpfn" and k == 1:
            break   # CPU: 2 folds bastam como indicação
    r = {"model": name, "sec": round(time.time() - t0, 1)}
    r.update({key: round(float(np.mean([f[key] for f in fold_m])), 4) for key in fold_m[0]})
    r["f1_sd"] = round(float(np.std([f["f1_macro"] for f in fold_m])), 4)
    rows.append(r); print(json.dumps(r), flush=True)

res_path = OUT / "cdc_results.csv"
new = pd.DataFrame(rows)
if res_path.exists() and RUN != ALL:
    old = pd.read_csv(res_path)
    new = pd.concat([old[~old["model"].isin(RUN)], new], ignore_index=True)
new.set_index("model").reindex([m for m in ALL if m in set(new["model"])]).reset_index().to_csv(res_path, index=False)

# Importância (LightGBM, ganho) para interpretação
from lightgbm import LGBMClassifier  # noqa: E402
m = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=8,
                   importance_type="gain").fit(X, y)
imp = pd.Series(m.feature_importances_, index=df.columns).sort_values(ascending=False)
imp.to_csv(OUT / "cdc_lgbm_importance.csv")
print(imp.head(10).round(0).to_string())
