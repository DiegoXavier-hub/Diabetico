"""CNN 1D (ResNet leve) para espectros FTIR, com data augmentation espectral.

Mesma CV agrupada do benchmark (só treino). Uso:
  python -I src/cnn.py --prep full_sg_b4 [--transplant] [--tag nome]
--transplant: augmentation de "transplante de ruído" (resíduo de alta frequência de um espectro
ruidoso somado a um espectro limpo), para quebrar o atalho ruído→classe.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).parent))
from cv import N_REPEATS, similarity_groups, splits, summarize  # noqa: E402
from data import OUT, load_train  # noqa: E402
from preprocess import PREPROCS, Spectral, noise_level  # noqa: E402


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, k, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride, k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, 1, k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))
                     if (c_in != c_out or stride != 1) else nn.Identity())

    def forward(self, x):
        h = torch.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return torch.relu(h + self.skip(x))


class SpecNet(nn.Module):
    def __init__(self, width=16, drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, width, 9, 1, 4, bias=False), nn.BatchNorm1d(width), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock(width, width, 7, 2), ResBlock(width, 2 * width, 7, 2),
                                    ResBlock(2 * width, 4 * width, 5, 2), ResBlock(4 * width, 4 * width, 5, 2))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(8 * width, 1))

    def forward(self, x):
        h = self.blocks(self.stem(x.unsqueeze(1)))
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)   # pooling médio + máximo
        return self.head(h).squeeze(1)


def augment(xb, rng, resid_bank=None):
    """Augmentations físicas: escala de intensidade, deslocamento espectral (±2 pts),
    ruído gaussiano leve e, opcionalmente, transplante de ruído real."""
    n, d = xb.shape
    xb = xb * rng.uniform(0.9, 1.1, (n, 1))
    shifts = rng.integers(-2, 3, n)
    xb = np.stack([np.roll(r, s) for r, s in zip(xb, shifts)])
    xb = xb + rng.normal(0, 0.02, xb.shape)
    if resid_bank is not None:
        sel = rng.random(n) < 0.5
        if sel.any():
            xb[sel] += resid_bank[rng.integers(0, len(resid_bank), sel.sum())]
    return xb


def train_predict(Xtr, ytr, Xva, seed, epochs=120, resid_tr=None, extra_eval=None):
    torch.manual_seed(seed); torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8      # padronização ajustada só no treino
    Z = (Xtr - mu) / sd
    bank = None if resid_tr is None else resid_tr / sd
    net = SpecNet()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * int(np.ceil(len(Z) / 32)))
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(Z))
        for i in range(0, len(Z), 32):
            b = perm[i:i + 32]
            if len(b) < 2:
                continue
            xb = torch.tensor(augment(Z[b], rng, bank), dtype=torch.float32)
            yb = torch.tensor(ytr[b], dtype=torch.float32)
            opt.zero_grad(); lossf(net(xb), yb).backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        f = lambda A: torch.sigmoid(net(torch.tensor((A - mu) / sd, dtype=torch.float32))).numpy()
        return f(Xva), (None if extra_eval is None else [f(E) for E in extra_eval])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="full_sg_b4")
    ap.add_argument("--transplant", action="store_true")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--tag", default="")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    ids, X, y, wn = load_train()
    groups = similarity_groups(X)
    low = np.log10(noise_level(X, wn)) < -3.8
    folds = splits(y, groups)
    sp = Spectral(wn, **PREPROCS[a.prep])
    Xp = sp.transform(X)
    # banco de resíduos de alta frequência (no espaço pré-processado), só de espectros ruidosos
    resid = Xp - savgol_filter(Xp, 7, 2, axis=1)

    def job(r, k, tr, va):
        bank = resid[tr][~low[tr]] if a.transplant else None
        p, _ = train_predict(Xp[tr], y[tr], Xp[va], seed=100 * r + k, epochs=a.epochs, resid_tr=bank)
        return va, p

    t0 = time.time()
    res = Parallel(n_jobs=a.jobs)(delayed(job)(*f) for f in folds)
    oof = np.zeros((N_REPEATS, len(y)))
    for (r, k, tr, va), (vidx, p) in zip(folds, res):
        oof[r, vidx] = p
    name = f"{a.prep}__cnn{'_tp' if a.transplant else ''}{a.tag}"
    np.save(OUT / "oof" / f"{name}.npy", oof)
    s = summarize(y, oof, low)
    row = {"prep": a.prep, "model": name.split("__")[1], "sec": round(time.time() - t0, 1)}
    row.update({k: round(v[0], 4) for k, v in s.items()}); row["f1_sd"] = round(s["f1_macro"][1], 4)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
