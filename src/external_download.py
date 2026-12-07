"""Baixa a base externa grande e real: CDC Diabetes Health Indicators (UCI id 891, BRFSS 2015).

253.680 respondentes, 21 indicadores de saúde, alvo Diabetes_binary (0 = sem diabetes,
1 = pré-diabetes ou diabetes). Base PÚBLICA (CC BY 4.0) — usada como estudo complementar;
não é misturada aos espectros FTIR (modalidades diferentes).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "data" / "external"
DST.mkdir(parents=True, exist_ok=True)

from ucimlrepo import fetch_ucirepo  # noqa: E402

ds = fetch_ucirepo(id=891)
df = ds.data.features.copy()
df["Diabetes_binary"] = ds.data.targets.iloc[:, 0].values
df.to_csv(DST / "cdc_diabetes_health_indicators.csv", index=False)
print(df.shape, df["Diabetes_binary"].value_counts().to_dict())
print(ds.metadata.get("doi") or ds.metadata.get("repository_url"))
sys.exit(0)
