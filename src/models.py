"""Modelos: PLS-DA (exigido) + clássicos de quimiometria + estado da arte tabular."""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")   # avisos de depreciação do sklearn nos workers paralelos


class PLSDA(BaseEstimator, ClassifierMixin):
    """PLS-DA binário: regressão PLS sobre y ∈ {0,1}; classe = ŷ > limiar.

    predict_proba devolve ŷ recortado em [0,1] (escore contínuo, útil para ensembles/AUC).
    scale=False por padrão: em espectros, autoescalar amplifica regiões de ruído.
    """

    def __init__(self, n_components=10, scale=False, threshold=0.5):
        self.n_components = n_components
        self.scale = scale
        self.threshold = threshold

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        k = min(self.n_components, X.shape[1], X.shape[0] - 1)
        self.pls_ = PLSRegression(n_components=k, scale=self.scale).fit(X, y.astype(float))
        return self

    def decision_function(self, X):
        return self.pls_.predict(X).ravel()

    def predict_proba(self, X):
        p = np.clip(self.decision_function(X), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > self.threshold).astype(int)

    def vip(self):
        """Variable Importance in Projection (Wold) — interpretação das bandas."""
        t = self.pls_.x_scores_; w = self.pls_.x_weights_; q = self.pls_.y_loadings_
        p, h = w.shape
        s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
        wn = (w / np.linalg.norm(w, axis=0)) ** 2
        return np.sqrt(p * (wn @ s).ravel() / s.sum())


INNER = StratifiedKFold(4, shuffle=True, random_state=123)


def _gs(est, grid):
    return GridSearchCV(est, grid, scoring="f1_macro", cv=INNER, n_jobs=1)


def build(name, seed=0):
    """Fábrica de modelos. Hiperparâmetros principais ajustados por CV interna (nested)."""
    if name == "plsda":
        return _gs(PLSDA(), {"n_components": [2, 3, 4, 6, 8, 10, 12, 15, 20, 25]})
    if name == "pca_lda":
        return _gs(make_pipeline(PCA(random_state=seed), LinearDiscriminantAnalysis()),
                   {"pca__n_components": [5, 10, 20, 30, 50]})
    if name == "logreg":
        return _gs(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                   {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1]})
    if name == "svm_rbf":
        return _gs(make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
                   {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-4, 1e-3]})
    if name == "svm_lin":
        return _gs(make_pipeline(StandardScaler(), SVC(kernel="linear", probability=True, random_state=seed)),
                   {"svc__C": [1e-4, 1e-3, 1e-2]})
    if name == "knn":
        return _gs(KNeighborsClassifier(metric="cosine", weights="distance"), {"n_neighbors": [1, 3, 5, 9, 15]})
    if name == "rf":
        return RandomForestClassifier(500, max_features="sqrt", n_jobs=4, random_state=seed)
    if name == "et":
        return ExtraTreesClassifier(800, max_features="sqrt", n_jobs=4, random_state=seed)
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.3, min_child_samples=10,
                              random_state=seed, verbose=-1, n_jobs=4)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                             colsample_bytree=0.3, tree_method="hist", random_state=seed, n_jobs=4)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=500, learning_rate=0.05, depth=5, rsm=0.2,
                                  random_seed=seed, verbose=0, thread_count=4, allow_writing_files=False)
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        # TabPFN v2 (Hollmann et al., Nature 2025): pesos abertos, sem login. Versões ≥2.5 exigem
        # aceite de licença via navegador. Limite de ~500 features ⇒ PCA (ajustada só no fold de treino).
        return make_pipeline(PCA(100, random_state=seed),
                             TabPFNClassifier.create_default_for_version(
                                 ModelVersion.V2, random_state=seed, n_estimators=8, device="cpu"))
    raise ValueError(name)


MODEL_NAMES = ["plsda", "pca_lda", "logreg", "svm_lin", "svm_rbf", "knn", "rf", "et", "lgbm", "xgb", "catboost"]
