"""Pruebas de la matriz de diseño, la penalización y el prior del RAPM (pipeline/rapm.py), con datos sintéticos."""
import numpy as np
import pandas as pd
import pytest

from pipeline import rapm


def _tramo(partido=1, local=(1, 2, 3, 4, 5), visita=(6, 7, 8, 9, 10), pos=(10.0, 12.0), pts=(11.0, 9.0), valido=True):
    return {"partido": partido, "valido": valido, "local_ids": local, "visita_ids": visita,
            "pos_local": pos[0], "pos_visita": pos[1], "pts_local": pts[0], "pts_visita": pts[1]}


def test_diseno_dos_filas_por_tramo_con_ataque_defensa_y_local():
    tr = pd.DataFrame([_tramo()])
    jug = list(range(1, 11))
    X, y, w, g = rapm.diseno(tr, jug)
    X = X.toarray()
    n = len(jug)
    assert X.shape == (2, 2 * n + 1)
    # Fila 0: ataca el local (columnas 0-4), defiende la visita (columnas n+5 a n+9), indicador local = 1.
    assert X[0, :5].tolist() == [1] * 5 and X[0, 5:n].sum() == 0
    assert X[0, n + 5:2 * n].tolist() == [1] * 5 and X[0, n:n + 5].sum() == 0
    assert X[0, 2 * n] == 1 and X[1, 2 * n] == 0
    # Fila 1: ataca la visita.
    assert X[1, 5:n].tolist() == [1] * 5 and X[1, n:n + 5].tolist() == [1] * 5
    # Resultado por 100 posesiones con el promedio de posesiones de ambos equipos (11), y ese promedio como peso.
    assert y == pytest.approx([100 * 11 / 11, 100 * 9 / 11])
    assert w.tolist() == [11.0, 11.0]
    assert g.tolist() == [1, 1]


def test_ajustar_descarta_tramos_invalidos_y_muy_cortos():
    filas = [_tramo(partido=k) for k in range(30)]
    filas.append(_tramo(partido=99, local=(11, 12, 13, 14, 15), valido=False))
    filas.append(_tramo(partido=98, visita=(16, 17, 18, 19, 20), pos=(0.2, 0.4)))  # 0,3 posesiones < MIN_POS
    res, info = rapm.ajustar(pd.DataFrame(filas), alfa=100)
    assert set(res.jugador_id) == set(range(1, 11))
    assert info["filas"] == 60
    # Las posesiones de cada jugador promedian ataque y defensa: 30 tramos de 11 posesiones.
    assert res.posesiones.tolist() == pytest.approx([330.0] * 10)
    assert (res.rapm == res.orapm + res.drapm).all()


def test_con_penalizacion_enorme_el_resultado_es_el_prior():
    rng = np.random.default_rng(2)
    filas = []
    for k in range(200):
        q = rng.choice(np.arange(1, 21), 10, replace=False)
        filas.append(_tramo(partido=k // 10, local=tuple(q[:5]), visita=tuple(q[5:]),
                            pts=(rng.normal(11, 3), rng.normal(11, 3))))
    tr = pd.DataFrame(filas)
    previo = pd.DataFrame({"orapm": [4.0, -2.0], "drapm": [1.5, 3.0]}, index=pd.Index([1, 2], name="jugador_id"))
    res, _ = rapm.ajustar(tr, alfa=1e9, previo=previo)
    r = res.set_index("jugador_id")
    assert r.loc[1, "orapm"] == pytest.approx(4.0, abs=1e-3)
    assert r.loc[2, "drapm"] == pytest.approx(3.0, abs=1e-3)
    assert r.loc[3, "rapm"] == pytest.approx(0.0, abs=1e-3)  # sin temporada anterior, el prior es cero
    sin_prior, _ = rapm.ajustar(tr, alfa=1e9)
    assert sin_prior.rapm.abs().max() < 1e-3


def test_elegir_alfa_devuelve_el_minimo_de_la_curva():
    rng = np.random.default_rng(3)
    filas = []
    for k in range(400):
        q = rng.choice(np.arange(1, 31), 10, replace=False)
        filas.append(_tramo(partido=k // 8, local=tuple(q[:5]), visita=tuple(q[5:]), pts=(rng.normal(11, 3), rng.normal(11, 3))))
    tr = pd.DataFrame(filas)
    X, y, w, g = rapm.diseno(tr, sorted({p for c in ("local_ids", "visita_ids") for t in tr[c] for p in t}))
    alfa, curva = rapm.elegir_alfa(X, y, w, g)
    assert [c["alfa"] for c in curva] == rapm.ALFAS
    assert alfa == min(curva, key=lambda c: c["error"])["alfa"]
    # Sin efectos reales, la validación cruzada prefiere encoger más.
    assert alfa >= 5000
