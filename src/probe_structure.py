"""Sondagem da estrutura do treino (só treino): de onde vêm os espectros ruidosos/artificiais?

H1: espectros ruidosos = espectro "pai" limpo + ruído. Se for verdade, depois de suavizar, cada ruidoso
    tem um vizinho limpo com correlação muito acima do típico.
H2: o leaderboard é uma partição aleatória; uma CV estratificada simples (sem grupos) aproxima melhor a
    nota pública do que a CV agrupada.
"""
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from data import OUT, load_train  # noqa: E402
from preprocess import noise_level  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ids, X, y, wn = load_train()
lvl = np.log10(noise_level(X, wn))
noisy = lvl >= -3.8
print("n", len(y), "| DM", y.sum(), "| ruidosos", noisy.sum(), "| ctrl ruidosos", (noisy & (y == 0)).sum())


def zrows(A):
    A = A - A.mean(1, keepdims=True)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def corr_to(A, B):
    return zrows(A) @ zrows(B).T


rows = []
for win in (15, 31, 61):
    S = savgol_filter(X, win, 2, axis=1)
    for reg_name, sel in {"full": np.ones_like(wn, bool),
                          "bio": ((wn >= 900) & (wn <= 1800)) | ((wn >= 2800) & (wn <= 3050))}.items():
        C = corr_to(S[:, sel], S[:, sel])
        np.fill_diagonal(C, -1)
        # vizinho mais parecido de cada espectro, separado por limpo/ruidoso
        for src_name, src in (("ruidoso", noisy), ("limpo", ~noisy)):
            for dst_name, dst in (("limpo", ~noisy), ("ruidoso", noisy)):
                sub = C[np.ix_(src, dst)]
                best = sub.max(1)
                arg = np.where(dst)[0][sub.argmax(1)]
                same = (y[src] == y[arg]).mean()
                rows.append(dict(sg=win, reg=reg_name, de=src_name, para=dst_name,
                                 corr_med=np.median(best), corr_p10=np.quantile(best, .1),
                                 corr_p90=np.quantile(best, .9), mesma_classe=same))
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv(OUT / "probe_nn_structure.csv", index=False)

# Contagem de "filhos": quantos ruidosos apontam para o mesmo limpo (SG 61, bio)
S = savgol_filter(X, 61, 2, axis=1)
sel = ((wn >= 900) & (wn <= 1800)) | ((wn >= 2800) & (wn <= 3050))
C = corr_to(S[noisy][:, sel], S[~noisy][:, sel])
par = np.where(~noisy)[0][C.argmax(1)]
cnt = pd.Series(par).value_counts()
print("ruidosos -> pai limpo: pais distintos", cnt.size, "| filhos por pai (distribuição):",
      cnt.value_counts().sort_index().to_dict())
print("classe dos pais:", pd.Series(y[cnt.index]).value_counts().to_dict(),
      "| classe dos filhos == classe do pai:", (y[noisy] == y[par]).mean().round(3))
