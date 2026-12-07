"""Análise exploratória do conjunto de TREINO (o teste não é tocado)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data import OUT, load_train  # noqa: E402

FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ids, X, y, wn = load_train()
print("shape", X.shape, "classes", np.bincount(y), "prop DM", y.mean().round(3))
print("wn range", wn.min(), wn.max(), "step", np.diff(wn).mean().round(4), "n", len(wn))
print("ids range", ids.min(), ids.max(), "unique", len(np.unique(ids)))
print("NaN", np.isnan(X).sum(), "neg values frac", (X < 0).mean().round(4))
print("global min/max", X.min().round(4), X.max().round(4))

# Estatísticas por espectro
mx = X.max(1); mn = X.min(1); area = np.trapezoid(X, wn, axis=1)
for name, v in [("max", mx), ("min", mn), ("area", area)]:
    print(f"{name}: ctrl mean {v[y==0].mean():.4f} sd {v[y==0].std():.4f} | DM mean {v[y==1].mean():.4f} sd {v[y==1].std():.4f}")

# ids x classe: há blocos?
order = np.argsort(ids)
ys = y[order]; idss = ids[order]
runs = np.flatnonzero(np.diff(ys)) + 1
print("n class runs when sorted by id:", len(runs) + 1)
print("first ids:", idss[:20], ys[:20])

# Similaridade: correlação de Pearson entre espectros (após centrar cada espectro)
Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
C = Z @ Z.T / X.shape[1]
np.fill_diagonal(C, -np.inf)
nn = C.max(1); nn_idx = C.argmax(1)
print("NN corr quantiles", np.quantile(nn, [0, .05, .25, .5, .75, .95, 1]).round(5))
print("NN same class frac", (y[nn_idx] == y).mean().round(3))
# distância euclidiana mínima bruta
from scipy.spatial.distance import cdist
D = cdist(X, X); np.fill_diagonal(D, np.inf)
print("min euclid dist quantiles", np.quantile(D.min(1), [0, .05, .25, .5, .75, .95, 1]).round(6))
print("exact duplicates", (D.min(1) < 1e-9).sum())

# Agrupamento hierárquico por correlação → número de "pacientes" plausível
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
Dc = 1 - np.clip(Z @ Z.T / X.shape[1], -1, 1)
np.fill_diagonal(Dc, 0)
L = linkage(squareform(Dc, checks=False), "average")
for t in [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]:
    g = fcluster(L, t, "distance")
    sizes = np.bincount(g)[1:]
    pure = np.mean([len(set(y[g == k])) == 1 for k in np.unique(g)])
    print(f"thr {t}: n_groups {g.max()}, size med {np.median(sizes)}, max {sizes.max()}, purity {pure:.3f}")

# Figuras
fig, ax = plt.subplots(2, 1, figsize=(12, 8))
for c, col in [(0, "tab:blue"), (1, "tab:red")]:
    m = X[y == c].mean(0); s = X[y == c].std(0)
    ax[0].plot(wn, m, col, label=["Controle", "Diabetes"][c]); ax[0].fill_between(wn, m - s, m + s, color=col, alpha=.15)
ax[0].invert_xaxis(); ax[0].legend(); ax[0].set_title("Espectro médio ± dp (treino)"); ax[0].set_xlabel("cm$^{-1}$")
d = X[y == 1].mean(0) - X[y == 0].mean(0)
ax[1].plot(wn, d, "k"); ax[1].axhline(0, c="gray", lw=.5); ax[1].invert_xaxis(); ax[1].set_title("Diferença média (DM − Controle)")
for b in [2962, 1641, 1545, 1073]:
    ax[1].axvline(b, c="orange", ls="--", lw=.8)
fig.tight_layout(); fig.savefig(FIG / "eda_mean_spectra.png", dpi=130)

fig, ax = plt.subplots(figsize=(12, 5))
rng = np.random.default_rng(0)
for i in rng.choice(len(X), 40, replace=False):
    ax.plot(wn, X[i], c=["tab:blue", "tab:red"][y[i]], lw=.5, alpha=.6)
ax.invert_xaxis(); ax.set_title("40 espectros aleatórios (azul=controle, vermelho=DM)")
fig.tight_layout(); fig.savefig(FIG / "eda_random_spectra.png", dpi=130)

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(nn, bins=60); ax.set_title("Correlação com vizinho mais próximo"); fig.tight_layout()
fig.savefig(FIG / "eda_nn_corr.png", dpi=130)
print("figs saved")
