"""Investiga o nível de ruído por espectro (possível atalho real/sintético) — só TREINO."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from data import OUT, load_train  # noqa: E402

ids, X, y, wn = load_train()
FIG = OUT / "figures"

def region(lo, hi):
    return (wn >= lo) & (wn <= hi)

regs = {"silent_1900_2300": region(1900, 2300), "hi_3700_4000": region(3700, 4000),
        "lo_400_600": region(400, 600), "bio_900_1800": region(900, 1800), "ch_2800_3000": region(2800, 3000)}
feats = {}
for name, m in regs.items():
    seg = X[:, m]
    resid = seg - savgol_filter(seg, 15, 2, axis=1)
    feats[name] = resid.std(1)
    v = feats[name]
    print(f"{name:18s} ctrl med {np.median(v[y==0]):.2e} [{np.quantile(v[y==0],.1):.2e},{np.quantile(v[y==0],.9):.2e}] | "
          f"DM med {np.median(v[y==1]):.2e} [{np.quantile(v[y==1],.1):.2e},{np.quantile(v[y==1],.9):.2e}] | AUC(noise->ctrl) {roc_auc_score(y==0, v):.3f}")

# Clusters de ruído
v = np.log10(feats["silent_1900_2300"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist([v[y == 0], v[y == 1]], bins=50, label=["Controle", "DM"], stacked=False, alpha=.7)
ax[0].legend(); ax[0].set_title("log10 ruído (1900–2300 cm⁻¹)")
ax[1].scatter(v, np.log10(feats["bio_900_1800"]), c=y, cmap="coolwarm", s=8)
ax[1].set_xlabel("log ruído silencioso"); ax[1].set_ylabel("log ruído 900–1800")
fig.tight_layout(); fig.savefig(FIG / "eda_noise.png", dpi=130)

# Limiar simples
thr = np.quantile(v, np.linspace(.05, .95, 19))
for t in thr:
    hi = v > t
    print(f"thr {t:.2f}: high-noise n={hi.sum()} ctrl frac {np.mean(y[hi]==0):.2f} | low-noise n={(~hi).sum()} ctrl frac {np.mean(y[~hi]==0):.2f}")

# Correlação entre espectros dentro do grupo de baixo ruído (estrutura de réplicas?)
lo = v < np.median(v)
print("low-noise class counts", np.bincount(y[lo]), "high-noise", np.bincount(y[~lo]))
