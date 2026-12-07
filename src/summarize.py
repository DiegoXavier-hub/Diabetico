"""Resume todas as predições OOF salvas em outputs/oof/ numa tabela única (outputs/leaderboard_cv.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cv import summarize  # noqa: E402
from data import OUT, load_train  # noqa: E402
from preprocess import noise_level  # noqa: E402

ids, X, y, wn = load_train()
low = np.log10(noise_level(X, wn)) < -3.8
rows = []
for f in sorted((OUT / "oof").glob("*.npy")):
    if "smoke" in f.stem:
        continue
    prep, model = f.stem.split("__")
    s = summarize(y, np.load(f), low)
    r = {"prep": prep, "model": model}
    r.update({k: round(v[0], 4) for k, v in s.items()})
    r["f1_sd"] = round(s["f1_macro"][1], 4)
    rows.append(r)
df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
df.to_csv(OUT / "leaderboard_cv.csv", index=False)
cols = ["prep", "model", "f1_macro", "f1_sd", "precision_macro", "recall_dm", "recall_ctrl", "auc",
        "lowN_f1_macro", "lowN_bal_acc", "lowN_auc"]
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print(df[cols].to_string(index=False))
