"""Visões espectrais e medida de ruído. Tudo é calculado espectro a espectro, sem parâmetros aprendidos,
portanto não há vazamento entre treino e validação. (Padronização e calibração, que aprendem com os
dados, ficam dentro dos modelos.)

Uma visão é descrita por um nome "<transformação>_<região>":
  transformação  hp<N>   resíduo de alta frequência X − SG(X, N, 2) (Savitzky–Golay, janela N, ordem 2)
                 hp<N>d1 o mesmo resíduo seguido de diferença de primeira ordem
  região         full    espectro inteiro (399–4000 cm⁻¹)
                 nonbio  faixas sem bioquímica útil: < 900, 1800–2800 e > 3050 cm⁻¹
                 vap     faixas das linhas de vapor d'água: 1300–2300 e 3500–5000 cm⁻¹
                 fp      impressão digital bioquímica: 900–1800 cm⁻¹
Exemplo: "hp7d1_vap" = resíduo com janela 7, diferenciado, só nas faixas de vapor d'água.
"""
import numpy as np
from scipy.signal import savgol_filter

REGIONS = {
    "full": None,
    "nonbio": [(0, 899.9), (1800.1, 2799.9), (3050.1, 5000)],
    "vap": [(1300, 2300), (3500, 5000)],
    "fp": [(900, 1800)],
}


class Spectral:
    """Recorta regiões e, em cada trecho contíguo (o filtro nunca atravessa duas regiões), aplica na ordem:
    resíduo de alta frequência (hp), média de `bin` pontos vizinhos e diferença de primeira ordem."""

    def __init__(self, wn, regions=None, hp=None, diff=False, bin=1):
        self.wn, self.regions, self.hp, self.diff, self.bin = wn, regions, hp, diff, bin

    def _segments(self):
        if self.regions is None:
            mask = np.ones(len(self.wn), bool)
        else:
            mask = np.zeros(len(self.wn), bool)
            for lo, hi in self.regions:
                mask |= (self.wn >= lo) & (self.wn <= hi)
        idx = np.flatnonzero(mask)
        return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)

    def transform(self, X):
        parts = []
        for seg in self._segments():
            S = X[:, seg]
            if self.hp is not None:
                S = S - savgol_filter(S, self.hp, 2, axis=1)
            if self.bin > 1:
                n = (S.shape[1] // self.bin) * self.bin
                S = S[:, :n].reshape(len(S), -1, self.bin).mean(2)
            if self.diff:
                S = np.diff(S, axis=1)
            parts.append(S)
        return np.hstack(parts)


def view(wn, name):
    """Constrói a visão a partir do nome (ver docstring do módulo)."""
    kind, region = name.split("_")
    d1 = kind.endswith("d1")
    window = int(kind[2:-2] if d1 else kind[2:])
    return Spectral(wn, regions=REGIONS[region], hp=window, diff=d1)


def noise_level(X, wn, lo=1900, hi=2300):
    """Ruído de cada espectro: desvio-padrão do resíduo SG(15, 2) na região silenciosa 1900–2300 cm⁻¹."""
    m = (wn >= lo) & (wn <= hi)
    S = X[:, m]
    return (S - savgol_filter(S, 15, 2, axis=1)).std(1)
