"""Pruebas de las piezas del modelo de tiro (pipeline/modelo_tiro.py) con tiros simulados, sin descargas."""
import math

import numpy as np
import pandas as pd
import pytest

from pipeline import modelo_tiro as mt


def _tiros(n=6000, semilla=0):
    """Tiros con probabilidad conocida: baja con la distancia y los tiros en bandeja entran más."""
    rng = np.random.default_rng(semilla)
    dist = rng.uniform(0, 28, n)
    triple = (dist > 23.75).astype(int)
    tipo = np.where(dist < 4, rng.choice(["Layup", "Dunk"], n), "Jump")
    logit = 0.9 - 0.09 * dist + np.where(tipo == "Dunk", 2.0, 0.0)
    p = 1 / (1 + np.exp(-logit))
    t = pd.DataFrame({
        "distancia": dist, "angulo": rng.uniform(-90, 90, n), "segundos_restantes": rng.uniform(0, 720, n),
        "margen": rng.integers(-20, 21, n), "segundos_posesion": rng.uniform(0, 24, n), "periodo": rng.integers(1, 5, n),
        "triple": triple, "local": rng.integers(0, 2, n), "tras_rebote_of": rng.integers(0, 2, n), "tipo_tiro": tipo,
        "anotado": (rng.uniform(size=n) < p).astype(int), "partido": rng.integers(0, 200, n),
    })
    return t, p


def test_metricas_de_un_pronostico_constante():
    y = np.array([0, 1, 0, 1])
    m = mt.metricas(y, np.full(4, 0.5))
    assert m["log_loss"] == round(math.log(2), 4)
    assert m["brier"] == 0.25
    assert m["auc"] == 0.5


def test_diferencia_bootstrap_es_cero_contra_si_mismo():
    t, p = _tiros(2000)
    r = mt.diferencia_bootstrap(t.anotado.to_numpy(), p, p, t.partido.to_numpy(), reps=200)
    assert r["diferencia"] == 0 and r["ic95"] == [0, 0]


def test_diferencia_bootstrap_favorece_al_modelo_que_conoce_la_probabilidad():
    t, p = _tiros()
    y, g = t.anotado.to_numpy(), t.partido.to_numpy()
    r = mt.diferencia_bootstrap(y, p, np.full(len(y), y.mean()), g, reps=300)
    # a menos b: negativo cuando a (la verdad) tiene menor log loss que b (la tasa constante)
    assert r["diferencia"] < 0
    assert r["ic95"][0] < r["diferencia"] < r["ic95"][1] < 0
    # y es antisimétrica
    r2 = mt.diferencia_bootstrap(y, np.full(len(y), y.mean()), p, g, reps=300)
    assert r2["diferencia"] == pytest.approx(-r["diferencia"], abs=1e-5)


def test_calibracion_de_probabilidades_verdaderas():
    t, p = _tiros(20000)
    c = mt.calibracion(t.anotado.to_numpy(), p)
    assert len(c) == 10
    assert sum(r["tiros"] for r in c) == 20000
    assert [r["predicho"] for r in c] == sorted(r["predicho"] for r in c)
    # con las probabilidades verdaderas, observado y predicho se separan poco en cada cubo
    assert max(abs(r["observado"] - r["predicho"]) for r in c) < 0.04


def test_calibracion_con_pocos_valores_distintos_no_falla():
    y = np.array([0, 1] * 50)
    c = mt.calibracion(y, np.repeat([0.2, 0.8], 50))
    assert sum(r["tiros"] for r in c) == 100 and len(c) <= 2


def test_matriz_toma_las_columnas_del_modelo_y_tipo_como_categoria():
    t, _ = _tiros(50)
    X = mt.matriz(t)
    assert list(X.columns) == mt.NUM + mt.BIN + mt.CAT
    assert isinstance(X["tipo_tiro"].dtype, pd.CategoricalDtype)
    assert "anotado" not in X.columns and set(mt.NOMBRES) == set(X.columns)


def test_los_modelos_aprenden_la_distancia_y_el_gbm_el_tipo_de_tiro():
    # el GBM necesita volumen (en los datos reales entrena con cientos de miles de tiros)
    t, p = _tiros(40000)
    ent, pru = t.index < 30000, t.index >= 30000
    X, y = mt.matriz(t), t.anotado.to_numpy()
    log = mt.logistica().fit(X.loc[ent, ["distancia", "triple"]], y[ent])
    gbm = mt.gbm().fit(X[ent], y[ent])
    p_log = log.predict_proba(X.loc[pru, ["distancia", "triple"]])[:, 1]
    p_gbm = gbm.predict_proba(X[pru])[:, 1]
    # la referencia por ubicación ya separa lejos de cerca
    cerca = log.predict_proba(pd.DataFrame({"distancia": [2.0], "triple": [0]}))[0, 1]
    lejos = log.predict_proba(pd.DataFrame({"distancia": [26.0], "triple": [1]}))[0, 1]
    assert cerca > lejos + 0.3
    # el GBM usa el tipo de tiro: a igual distancia, la clavada entra más que la bandeja
    base = X[pru & (t.tipo_tiro != "Jump")].iloc[:1]
    clavada, bandeja = base.copy(), base.copy()
    clavada["tipo_tiro"] = pd.Categorical(["Dunk"], categories=X.tipo_tiro.cat.categories)
    bandeja["tipo_tiro"] = pd.Categorical(["Layup"], categories=X.tipo_tiro.cat.categories)
    assert gbm.predict_proba(clavada)[0, 1] > gbm.predict_proba(bandeja)[0, 1] + 0.1
    # y por eso predice mejor que la referencia, sin pasar a la probabilidad verdadera
    y_p = y[pru]
    ll = {k: mt.metricas(y_p, v)["log_loss"] for k, v in {"log": p_log, "gbm": p_gbm, "verdad": p[pru]}.items()}
    assert ll["verdad"] <= ll["gbm"] + 0.005 and ll["gbm"] < ll["log"]
