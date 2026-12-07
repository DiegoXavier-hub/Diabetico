"""Figuras de resultado para relatório/slides (lê outputs/leaderboard_cv.csv e ensemble_selection.json).

Paleta categórica validada (dataviz/validate_palette.js, modo claro): azul, laranja, aqua, amarelo.
Contraste < 3:1 em 3 cores ⇒ identidade também por forma do marcador + rótulos diretos + legenda.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import OUT  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAM = {  # família: (cor, marcador)
    "Quimiométricos / lineares": ("#257de0", "o"),
    "Árvores / boosting": ("#f47230", "s"),
    "CNN 1D / TabPFN": ("#00b894", "^"),
    "Ensembles": ("#f2a600", "D"),
}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"plsda": "PLS-DA", "pca_lda": "PCA-LDA", "logreg": "Logística", "svm_lin": "SVM linear", "svm_rbf": "SVM RBF",
         "knn": "kNN", "rf": "Random Forest", "et": "Extra Trees", "lgbm": "LightGBM", "xgb": "XGBoost",
         "catboost": "CatBoost", "tabpfn": "TabPFN v2", "cnn": "CNN 1D", "cnn_tp": "CNN 1D"}


def family(model):
    m = model.replace("_tp", "")
    if m in ("rf", "et", "lgbm", "xgb", "catboost"):
        return "Árvores / boosting"
    if m in ("cnn", "tabpfn"):
        return "CNN 1D / TabPFN"
    return "Quimiométricos / lineares"


def label(prep, model):
    base = NAMES.get(model.replace("_tp", ""), model)
    tp = " + transpl." if model.endswith("_tp") else ""
    reg = " (bio)" if prep.startswith("bio") else ""
    return base + reg + tp


df = pd.read_csv(OUT / "leaderboard_cv.csv")
df = df[~df["model"].str.contains("knn") & (df["prep"] != "bio_sg_b2_l2")]
df["fam"] = df["model"].map(family)
sel = json.loads((OUT / "ensemble_selection.json").read_text())
ens = pd.DataFrame([
    {"prep": "", "model": "ens", "fam": "Ensembles", "f1_macro": sel["combined_metrics"]["f1_macro"],
     "lowN_bal_acc": sel["combined_metrics"]["lowN_bal_acc"], "lab": "Ensemble robusto (final)"},
    {"prep": "", "model": "ens", "fam": "Ensembles", "f1_macro": sel["f1_metrics"]["f1_macro"],
     "lowN_bal_acc": sel["f1_metrics"]["lowN_bal_acc"], "lab": "Ensemble máx. F1"},
])
df["lab"] = [label(p, m) for p, m in zip(df["prep"], df["model"])]
allp = pd.concat([df, ens], ignore_index=True)

fig, ax = plt.subplots(figsize=(10, 6.2))
ax.grid(True, color=GRID, lw=.6); ax.set_axisbelow(True)
for fam, (col, mk) in FAM.items():
    d = allp[allp["fam"] == fam]
    ax.scatter(d["f1_macro"], d["lowN_bal_acc"], s=70 if fam == "Ensembles" else 40, c=col, marker=mk,
               edgecolors="white", linewidths=1.5, label=fam, zorder=3)
# rótulos diretos só para os pontos que contam a história
show = {"XGBoost", "LightGBM", "PLS-DA", "PLS-DA (bio) + transpl.", "SVM linear + transpl.", "SVM RBF + transpl.",
        "Ensemble robusto (final)", "Ensemble máx. F1", "CNN 1D + transpl.", "CNN 1D", "TabPFN v2", "XGBoost (bio)"}
OFFS = {"XGBoost (bio)": (0, -13, "center"),
        "Ensemble máx. F1": (6, -15, "right"), "LightGBM": (6, -10, "left"),
        "CNN 1D": (6, -3, "left"), "CNN 1D + transpl.": (-7, -3, "right")}
done = set()
for _, r in allp.sort_values("f1_macro", ascending=False).iterrows():
    if r["lab"] in show and r["lab"] not in done:
        done.add(r["lab"])
        dx, dy, ha = OFFS.get(r["lab"], (6, 4, "left"))
        ax.annotate(r["lab"], (r["f1_macro"], r["lowN_bal_acc"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, ha=ha)
ax.set_xlabel("F1-macro geral (CV agrupada 5×3) → o que o leaderboard mede")
ax.set_ylabel("Acurácia balanceada no subgrupo de baixo ruído\n→ sinal bioquímico, sem o atalho")
ax.set_title("Desempenho geral × robustez ao atalho de ruído", loc="left", color=INK, fontsize=13)
ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "figures" / "tradeoff_f1_vs_robustez.png", dpi=160)
print("ok", len(allp))
