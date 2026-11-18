"""Modelo de puntos esperados por tiro (xPTS).

Estima la probabilidad de que cada tiro de campo entre (xFG) y la multiplica por su valor.
Diseño, fijado antes de mirar los resultados:
- Prueba temporal: se entrena con la temporada completa anterior y se predice la actual.
- Para las métricas de jugadores y equipos, cada partido lo predice un modelo que no lo vio
  (validación cruzada en 5 grupos de partidos sobre ambas temporadas).
- Hiperparámetros fijos, sin búsqueda.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.compose import ColumnTransformer

from pipeline.comun import DERIVADO, PUBLICADO, SEMILLA, etiqueta, temporadas
from pipeline.tiros import agrupar_tipos

NUM = ["distancia", "angulo", "segundos_restantes", "margen", "segundos_posesion", "periodo"]
BIN = ["triple", "local", "tras_rebote_of"]
CAT = ["tipo_tiro"]
NOMBRES = {
    "distancia": "Distancia al aro", "angulo": "Ángulo", "segundos_restantes": "Tiempo restante del periodo",
    "margen": "Marcador", "segundos_posesion": "Segundos desde la recuperación", "periodo": "Periodo",
    "triple": "Triple", "local": "Local", "tras_rebote_of": "Tras rebote ofensivo", "tipo_tiro": "Tipo de tiro",
}


def matriz(t: pd.DataFrame) -> pd.DataFrame:
    X = t[NUM + BIN + CAT].copy()
    X["tipo_tiro"] = X["tipo_tiro"].astype("category")
    return X


def gbm() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.05, max_iter=400, l2_regularization=1.0, min_samples_leaf=80,
        categorical_features="from_dtype", random_state=SEMILLA)


def logistica():
    """Referencia: solo dónde se tira (distancia con splines y si es triple)."""
    pre = ColumnTransformer([("d", SplineTransformer(n_knots=8, degree=3), ["distancia"]), ("t", "passthrough", ["triple"])])
    return make_pipeline(pre, StandardScaler(), LogisticRegression(max_iter=2000))


def metricas(y, p) -> dict:
    return {"log_loss": round(float(log_loss(y, p, labels=[0, 1])), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4)}


def diferencia_bootstrap(y, pa, pb, grupos, reps: int = 1000) -> dict:
    """Diferencia de log loss (a menos b) con remuestreo por partido: intervalo del 95 %."""
    rng = np.random.default_rng(SEMILLA)
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = ll(np.clip(pa, 1e-9, 1 - 1e-9)) - ll(np.clip(pb, 1e-9, 1 - 1e-9))
    g = pd.DataFrame({"d": d, "g": grupos}).groupby("g")["d"].agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    sims = g[idx, 0].sum(axis=1) / g[idx, 1].sum(axis=1)
    return {"diferencia": round(float(d.mean()), 5), "ic95": [round(float(np.quantile(sims, q)), 5) for q in (0.025, 0.975)]}


def calibracion(y, p, cubos: int = 10) -> list[dict]:
    t = pd.DataFrame({"y": y, "p": p})
    t["c"] = pd.qcut(t["p"], cubos, duplicates="drop")
    g = t.groupby("c", observed=True).agg(predicho=("p", "mean"), observado=("y", "mean"), tiros=("y", "size"))
    return [{"predicho": round(float(r.predicho), 4), "observado": round(float(r.observado), 4), "tiros": int(r.tiros)} for r in g.itertuples()]


def main() -> None:
    previa, actual = temporadas()
    tiros, tipos = agrupar_tipos(pd.read_parquet(DERIVADO / "tiros.parquet"))
    X, y = matriz(tiros), tiros["anotado"].to_numpy()

    # 1. Prueba temporal: la temporada anterior predice la actual.
    tr = (tiros["temporada"] == previa).to_numpy()
    te = (tiros["temporada"] == actual).to_numpy()
    m_gbm = gbm().fit(X[tr], y[tr])
    m_log = logistica().fit(X.loc[tr, ["distancia", "triple"]], y[tr])
    tasa = tiros[tr].groupby("valor")["anotado"].mean()
    pred = {
        "tasa_base": tiros.loc[te, "valor"].map(tasa).to_numpy(),
        "solo_ubicacion": m_log.predict_proba(X.loc[te, ["distancia", "triple"]])[:, 1],
        "xpts": m_gbm.predict_proba(X[te])[:, 1],
    }
    partidos_te = tiros.loc[te, "partido"].to_numpy()
    prueba = {k: metricas(y[te], p) for k, p in pred.items()}
    comparacion = diferencia_bootstrap(y[te], pred["xpts"], pred["solo_ubicacion"], partidos_te)

    # Qué variables pesan: caída del log loss al barajar cada una (sobre una muestra de la prueba).
    rng = np.random.default_rng(SEMILLA)
    muestra = rng.choice(np.flatnonzero(te), size=min(15000, te.sum()), replace=False)
    imp = permutation_importance(m_gbm, X.iloc[muestra], y[muestra], scoring="neg_log_loss", n_repeats=5, random_state=SEMILLA)
    importancia = sorted(({"variable": NOMBRES[c], "aporte": round(float(v), 5)} for c, v in zip(X.columns, imp.importances_mean)),
                         key=lambda r: -r["aporte"])

    # 2. Predicciones fuera de muestra para todos los tiros: cada partido lo predice un modelo que no lo vio.
    xfg = np.zeros(len(tiros))
    for a, b in GroupKFold(n_splits=5).split(X, y, groups=tiros["partido"]):
        xfg[b] = gbm().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    tiros["xfg"] = xfg
    tiros["xpts"] = xfg * tiros["valor"]
    tiros.to_parquet(DERIVADO / "tiros_xpts.parquet", index=False)

    PUBLICADO.mkdir(exist_ok=True)
    resumen = {
        "entrenamiento": etiqueta(previa), "prueba": etiqueta(actual),
        "tiros_entrenamiento": int(tr.sum()), "tiros_prueba": int(te.sum()), "partidos_prueba": int(len(set(partidos_te))),
        "tipos_de_tiro": len(tipos) + 1,
        "metricas_prueba": prueba,
        "xpts_menos_ubicacion": comparacion,
        "fuera_de_muestra": {etiqueta(t): metricas(y[(tiros.temporada == t).to_numpy()], xfg[(tiros.temporada == t).to_numpy()]) for t in (previa, actual)},
        "calibracion_prueba": calibracion(y[te], pred["xpts"]),
        "importancia": importancia,
        "puntos_por_tiro": {etiqueta(t): round(float(tiros.loc[tiros.temporada == t, "puntos"].mean()), 4) for t in (previa, actual)},
    }
    (PUBLICADO / "modelo_tiro.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: resumen[k] for k in ("metricas_prueba", "xpts_menos_ubicacion", "fuera_de_muestra")}, indent=1))
    print(importancia[:6])


if __name__ == "__main__":
    main()
