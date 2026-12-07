"""Pré-processamentos espectrais SEM estado aprendido (aplicados por espectro).

Como nenhum deles estima parâmetros a partir do conjunto de dados, não há vazamento entre
folds de validação. Transformações com estado (padronização, PCA) ficam dentro dos pipelines
de cada modelo e são ajustadas apenas no fold de treino.
"""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin

BIO_REGIONS = [(900, 1800), (2800, 3050)]          # impressão digital + CH alifático
BIO_WIDE = [(900, 1800), (2800, 3700)]             # + amida A / OH
# complemento de BIO_REGIONS: borda baixa, região silenciosa/CO2 e O–H/vapor d'água (sem bioquímica útil,
# mas com a "impressão digital" de aquisição; ver REGISTRO, etapa da meta 0,96447)
NONBIO_REGIONS = [(0, 899.9), (1800.1, 2799.9), (3050.1, 5000)]


class Spectral(BaseEstimator, TransformerMixin):
    """Pipeline espectral configurável.

    regions : None (todo o espectro) ou lista de (lo, hi) em cm^-1
    sg      : None ou (janela, ordem) do filtro Savitzky–Golay (suavização, deriv=0)
    hp      : None ou janela; se dado, usa só o resíduo de alta frequência X − SG(X, hp, 2)
    diff    : se True, aplica diferença de primeira ordem ao final (por segmento)
    norm    : None | "l2" (normalização vetorial) | "snv"
    bin     : fator de agregação (média de pontos vizinhos) para reduzir dimensão
    """

    def __init__(self, wn, regions=None, sg=None, norm=None, bin=1, hp=None, diff=False):
        self.diff = diff
        self.wn = wn
        self.regions = regions
        self.sg = sg
        self.hp = hp
        self.norm = norm
        self.bin = bin

    def fit(self, X, y=None):
        return self

    def mask(self):
        if self.regions is None:
            return np.ones(len(self.wn), bool)
        m = np.zeros(len(self.wn), bool)
        for lo, hi in self.regions:
            m |= (self.wn >= lo) & (self.wn <= hi)
        return m

    def _segments(self):
        """Índices contíguos de cada região (suavização não atravessa regiões)."""
        m = self.mask()
        idx = np.flatnonzero(m)
        cuts = np.flatnonzero(np.diff(idx) > 1) + 1
        return np.split(idx, cuts)

    def transform(self, X):
        parts, wparts = [], []
        for seg in self._segments():
            S = X[:, seg]
            w = self.wn[seg]
            if self.hp is not None:
                S = S - savgol_filter(S, self.hp, 2, axis=1)
            if self.sg is not None:
                win, order = self.sg
                S = savgol_filter(S, win, order, axis=1)
            if self.bin > 1:
                n = (S.shape[1] // self.bin) * self.bin
                S = S[:, :n].reshape(len(S), -1, self.bin).mean(2)
                w = w[:n].reshape(-1, self.bin).mean(1)
            if self.diff:
                S = np.diff(S, axis=1)
                w = (w[1:] + w[:-1]) / 2
            parts.append(S)
            wparts.append(w)
        Z = np.hstack(parts)
        self.wn_out_ = np.concatenate(wparts)
        if self.norm == "l2":
            Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        elif self.norm == "snv":
            Z = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
        return Z


PREPROCS = {
    # nome: kwargs de Spectral
    "full_b4": dict(regions=None, sg=None, norm=None, bin=4),
    "full_sg_b4": dict(regions=None, sg=(15, 2), norm=None, bin=4),
    "bio_sg_b2": dict(regions=BIO_REGIONS, sg=(15, 2), norm=None, bin=2),
    "bio_sg_b2_l2": dict(regions=BIO_REGIONS, sg=(15, 2), norm="l2", bin=2),
}


def noise_level(X, wn, lo=1900, hi=2300):
    """Ruído (dp do resíduo SG) numa região sem sinal biológico. Usado só para análise."""
    m = (wn >= lo) & (wn <= hi)
    S = X[:, m]
    return (S - savgol_filter(S, 15, 2, axis=1)).std(1)
