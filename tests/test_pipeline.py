import numpy as np
import pandas as pd

from pipeline import alineaciones as al
from pipeline import rapm
from pipeline.comun import etiqueta, temporada_actual, temporadas
from pipeline.publicar import zona
from pipeline.tiros import ARO_X, ARO_Y
import datetime as dt


def test_temporadas_cambian_en_octubre():
    assert temporada_actual(dt.date(2026, 11, 18)) == 2027
    assert temporada_actual(dt.date(2027, 6, 10)) == 2027
    assert temporadas(dt.date(2026, 9, 30)) == [2025, 2026]
    assert etiqueta(2027) == "2026-27"


def test_zonas_de_tiro():
    t = pd.DataFrame({
        "x": [ARO_X, 25, 10, 2, 25], "y": [ARO_Y, 12, 8, 4, 28],
        "triple": [0, 0, 0, 1, 1],
    })
    t["distancia"] = np.hypot(t.x - ARO_X, t.y - ARO_Y)
    assert list(zona(t)) == ["Zona restringida", "Pintura", "Media distancia", "Triple de esquina", "Triple frontal"]


def _ev(tipo, a1=None, a2=None):
    return {"tipo": tipo, "athlete_id_1": np.nan if a1 is None else float(a1), "athlete_id_2": np.nan if a2 is None else float(a2),
            "athlete_id_3": np.nan}


def test_quinteto_inicial_se_infiere_de_las_jugadas():
    equipos = {(1, p): 10 for p in range(1, 8)}
    ev = pd.DataFrame([
        _ev("Jump Shot", 1), _ev("Defensive Rebound", 2), _ev("Substitution", 6, 3),   # 3 sale sin haber aparecido: era titular
        _ev("Jump Shot", 6), _ev("Lost Ball Turnover", 4, None), _ev("Shooting Foul", 5), _ev("Technical Foul", 7),
    ])
    q = al.quintetos_iniciales(ev, equipos, 1, previos={})
    assert q[10] == {1, 2, 3, 4, 5}   # 6 entró por cambio y 7 solo tuvo una técnica desde el banco


def test_quinteto_se_completa_con_el_periodo_anterior():
    equipos = {(1, p): 10 for p in range(1, 7)}
    ev = pd.DataFrame([_ev("Jump Shot", 1), _ev("Jump Shot", 2), _ev("Jump Shot", 3), _ev("Jump Shot", 4)])
    q = al.quintetos_iniciales(ev, equipos, 1, previos={10: {1, 2, 3, 4, 5}})
    assert q[10] == {1, 2, 3, 4, 5}


def test_posesiones():
    assert al.posesiones(85, 25, 10, 14) == 85 + 11 - 10 + 14


def test_rapm_recupera_un_efecto_conocido():
    """Con datos simulados donde el jugador 0 vale +8 en ataque, la ridge lo pone primero."""
    rng = np.random.default_rng(1)
    jugadores = list(range(40))
    filas = []
    for k in range(4000):
        q = rng.choice(jugadores, 10, replace=False)
        loc, vis = tuple(sorted(q[:5])), tuple(sorted(q[5:]))
        pos = 6.0
        efecto_l = 8 if 0 in loc else 0
        efecto_v = 8 if 0 in vis else 0
        filas.append({"partido": k // 20, "valido": True, "local_ids": loc, "visita_ids": vis,
                      "pos_local": pos, "pos_visita": pos,
                      "pts_local": max(0, rng.normal(1.12 * pos + efecto_l * pos / 100, 3)),
                      "pts_visita": max(0, rng.normal(1.12 * pos + efecto_v * pos / 100, 3))})
    res, info = rapm.ajustar(pd.DataFrame(filas), alfa=200)
    assert res.sort_values("orapm", ascending=False).iloc[0]["jugador_id"] == 0
    assert res.loc[res.jugador_id == 0, "orapm"].iloc[0] > 3
