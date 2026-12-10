"""Pruebas de lo que se publica para la app (pipeline/publicar.py): tiro por jugador y equipo, umbral de
calificados, percentiles y jugadores similares, con datos sintéticos."""
import numpy as np
import pandas as pd
import pytest

from pipeline import publicar as pu


def _tiros():
    return pd.DataFrame({
        "temporada": 2026, "fase": ["Regular"] * 4 + ["Playoffs"],
        "jugador_id": [1, 1, 1, 2, 1], "equipo": ["BOS", "BOS", "BOS", "NYK", "BOS"], "rival": ["NYK", "NYK", "NYK", "BOS", "NYK"],
        "anotado": [1, 0, 1, 1, 1], "puntos": [3, 0, 2, 2, 3], "xpts": [1.1, 0.9, 1.0, 1.2, 1.5], "distancia": [24, 10, 2, 5, 25],
    })


def test_tiro_por_jugador_solo_temporada_regular_y_conversion_cada_100_tiros():
    g = pu.tiro_por_jugador(_tiros()).set_index("jugador_id")
    assert g.loc[1, "tiros"] == 3                          # el tiro de playoffs no cuenta
    assert g.loc[1, "xpts_tiro"] == pytest.approx(1.0)
    assert g.loc[1, "pts_tiro"] == pytest.approx(5 / 3)
    assert g.loc[1, "anotacion_sobre_esperado"] == pytest.approx(100 * (5 - 3.0) / 3)
    assert g.loc[1, "dist_media"] == pytest.approx(12)


def test_tiro_por_equipo_cruza_lo_generado_con_lo_permitido():
    e = pu.tiro_por_equipo(_tiros()).set_index("equipo")
    assert e.loc["BOS", "xpts_tiro"] == pytest.approx(1.0)
    assert e.loc["BOS", "opp_xpts_tiro"] == pytest.approx(1.2)   # lo que generó NYK contra BOS
    assert e.loc["NYK", "opp_pts_tiro"] == pytest.approx(5 / 3)


def test_calificados_umbral_proporcional_a_los_partidos_jugados():
    j = pd.DataFrame({"temporada": [2025, 2025, 2026, 2026, 2026], "min": [999, 1000, 500, 450, 900], "tiros": [80, 80, 60, 60, np.nan]})
    c = pu.calificados(j, {2025: 82, 2026: 41})                  # media temporada: umbral de 500 minutos
    assert c.tolist() == [False, True, True, False, False]       # el último no tiene 50 tiros


def test_percentiles_solo_calificados_y_perdidas_invertidas():
    n = 10
    j = pd.DataFrame({"temporada": 2026, "calificado": [True] * n + [False], **{c: np.arange(n + 1, dtype=float) for c in pu.PERCENTILES}})
    j = pu.percentiles(j)
    assert j.loc[n - 1, "pct_rapm"] == pytest.approx(1.0) and j.loc[0, "pct_rapm"] == pytest.approx(0.1)
    # Menos pérdidas es mejor: el de menos pérdidas queda en el percentil 100.
    assert j.loc[0, "pct_tov_pct"] == pytest.approx(1.0) and j.loc[n - 1, "pct_tov_pct"] == pytest.approx(0.1)
    assert np.isnan(j.loc[n, "pct_rapm"])                        # no calificado: sin percentil


def test_similares_no_repite_jugador_ni_se_cuenta_a_si_mismo():
    rng = np.random.default_rng(4)
    filas = []
    for jid in range(8):
        base = rng.normal(size=len(pu.ESTILO))
        for t in (2025, 2026):  # el mismo jugador en dos temporadas, casi idéntico
            filas.append({"temporada": t, "jugador_id": jid, "jugador": f"J{jid}", "equipo": "X", "calificado": True,
                          **dict(zip(pu.ESTILO, base + rng.normal(0, 0.01, len(pu.ESTILO))))})
    # El jugador 99 es un clon del 0 en 2026.
    filas.append({**filas[1], "jugador_id": 99, "jugador": "Clon"})
    s = pu.similares(pd.DataFrame(filas), k=3)
    for r in s.itertuples():
        ids = [x["jugador_id"] for x in r.similares]
        assert len(ids) == 3 and len(set(ids)) == 3 and r.jugador_id not in ids
        assert all(0 < x["parecido"] <= 1 for x in r.similares)
    primero = s[(s.jugador_id == 0) & (s.temporada == 2026)].similares.iloc[0][0]
    assert primero["jugador_id"] == 99 and primero["parecido"] > 0.95
