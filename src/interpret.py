"""Interpretação: VIP do PLS-DA por número de onda + escores (LV1×LV2) por classe e regime de ruído.

Ajustado no treino completo apenas para visualização/interpretação (sem avaliar desempenho).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from data import OUT, load_train  # noqa: E402
from models import PLSDA  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402

FIG = OUT / "figures"
ids, X, y, wn = load_train()
low = np.log10(noise_level(X, wn)) < -3.8
BANDS = {2962: "CH₃ (lip.)", 2925: "CH₂", 1641: "amida I", 1545: "amida II", 1450: "CH₂ def.",
         1240: "amida III/PO₂⁻", 1073: "C–O (carb.)"}

rows = []
fig, axes = plt.subplots(2, 1, figsize=(13, 8))
for ax, prep in zip(axes, ["full_b4", "bio_sg_b2"]):
    sp = Spectral(wn, **PREPROCS[prep]); Xp = sp.transform(X); w = sp.wn_out_
    gs = GridSearchCV(PLSDA(), {"n_components": [2, 3, 4, 6, 8, 10, 12, 15, 20]}, scoring="f1_macro",
                      cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xp, y)
    m = gs.best_estimator_; v = m.vip()
    print(prep, "n_components", m.n_components, "VIP>1:", (v > 1).sum(), "de", len(v))
    order = np.argsort(w)
    ax.plot(w[order], v[order], lw=.8, c="k"); ax.axhline(1, c="r", ls="--", lw=.8)
    ax.invert_xaxis(); ax.set_ylabel("VIP"); ax.set_title(f"PLS-DA ({prep}, {m.n_components} VL) — VIP por número de onda")
    for b, name in BANDS.items():
        if w.min() <= b <= w.max():
            ax.axvline(b, c="orange", ls=":", lw=.8); ax.text(b, ax.get_ylim()[1] * .92, name, rotation=90, fontsize=7, ha="right")
    top = np.argsort(v)[::-1][:15]
    for i in top:
        rows.append({"prep": prep, "wavenumber": round(float(w[i]), 1), "vip": round(float(v[i]), 3)})
    # regiões: VIP médio
    for lo, hi, nm in [(400, 900, "400–900"), (900, 1800, "900–1800 (digital)"), (1800, 2800, "1800–2800 (silenciosa)"),
                       (2800, 3050, "2800–3050 (CH)"), (3050, 4001, "3050–4000 (OH/NH/borda)")]:
        mk = (w >= lo) & (w < hi)
        if mk.any():
            print(f"   VIP médio {nm:28s} {v[mk].mean():.2f}  (frac VIP>1: {(v[mk] > 1).mean():.2f})")
    if prep == "bio_sg_b2":
        T = m.pls_.x_scores_
fig.tight_layout(); fig.savefig(FIG / "plsda_vip.png", dpi=130)
pd.DataFrame(rows).to_csv(OUT / "plsda_top_vip.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 6))
for c, col in [(0, "tab:blue"), (1, "tab:red")]:
    for reg, mk in [(True, "o"), (False, "x")]:
        s = (y == c) & (low == reg)
        ax.scatter(T[s, 0], T[s, 1], c=col, marker=mk, s=14, alpha=.6,
                   label=f"{['Controle', 'DM'][c]} — {'baixo' if reg else 'alto'} ruído (n={s.sum()})")
ax.set_xlabel("VL1"); ax.set_ylabel("VL2"); ax.legend(fontsize=8); ax.set_title("Escores PLS-DA (bio_sg_b2, treino)")
fig.tight_layout(); fig.savefig(FIG / "plsda_scores.png", dpi=130)
print(pd.DataFrame(rows).to_string(index=False))
