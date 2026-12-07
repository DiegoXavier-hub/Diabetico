"""Seleção de ensemble sobre predições OOF (só treino).

Ensemble = média das probabilidades de modelos-base, escolhidos por seleção gulosa com reposição
(Caruana et al., 2004). Dois objetivos:
  - "combined" (regra principal, fixada antes de ver os resultados):
        0,5 × F1-macro geral + 0,5 × acurácia balanceada no subgrupo de baixo ruído
  - "f1": só F1-macro geral (perfil "leaderboard", referência de comparação)
A seleção usa as mesmas OOF que avalia ⇒ leve otimismo (reportado no REGISTRO).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cv import summarize  # noqa: E402
from data import OUT, load_train  # noqa: E402
from preprocess import noise_level  # noqa: E402

ids, X, y, wn = load_train()
low = np.log10(noise_level(X, wn)) < -3.8
oofs = {f.stem: np.load(f) for f in sorted((OUT / "oof").glob("*.npy")) if "smoke" not in f.stem}

OBJECTIVES = {
    "combined": lambda s: 0.5 * s["f1_macro"][0] + 0.5 * s["lowN_bal_acc"][0],
    "f1": lambda s: s["f1_macro"][0],
}


def greedy(obj, pool_size=20, steps=15):
    singles = sorted(((obj(summarize(y, o, low)), k) for k, o in oofs.items()), reverse=True)
    pool = [k for _, k in singles[:pool_size]]
    chosen, best = [], -1.0
    for _ in range(steps):
        sc, k = max((obj(summarize(y, np.mean([oofs[m] for m in chosen + [c]], 0), low)), c) for c in pool)
        if sc <= best + 1e-4:
            break
        chosen.append(k); best = sc
    return singles, chosen, best


result = {}
for name, obj in OBJECTIVES.items():
    singles, chosen, best = greedy(obj)
    print(f"\n=== objetivo: {name} ===")
    for sc, k in singles[:8]:
        print(f"  {sc:.4f}  {k}")
    s = summarize(y, np.mean([oofs[m] for m in chosen], 0), low)
    row = {"members": chosen, "objective_value": round(best, 4)}
    row.update({k: round(v[0], 4) for k, v in s.items()})
    print(json.dumps(row))
    result[name] = chosen
    result[name + "_metrics"] = row
result["greedy"] = result["combined"]          # chave padrão usada por train_final.py
(OUT / "ensemble_selection.json").write_text(json.dumps(result, indent=2))
