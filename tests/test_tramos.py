"""Pruebas de la marca de eventos y de los tramos sin cambios de un partido (pipeline/alineaciones.py).

Partido sintético: local 10 (jugadores 1-6) contra visita 20 (jugadores 11-15), un solo periodo.
"""
import numpy as np
import pandas as pd

from pipeline import alineaciones as al

NAN = np.nan


def _jugadas():
    # tipo, a1, a2, equipo, tiro, anota, marcador local, marcador visita
    filas = [
        ("Jump Shot", 1, NAN, 10, True, True, 2, 0),
        ("Jump Shot", 11, NAN, 20, True, False, 2, 0),
        ("Offensive Rebound", 12, NAN, 20, False, False, 2, 0),
        ("Layup Shot", 12, NAN, 20, True, True, 2, 2),
        ("Lost Ball Turnover", 2, 13, 10, False, False, 2, 2),
        ("Defensive Rebound", 3, NAN, 10, False, False, 2, 2),
        ("Shooting Foul", 4, NAN, 10, False, False, 2, 2),
        ("Free Throw - 1 of 2", 14, NAN, 20, True, True, 2, 3),
        ("Free Throw - 2 of 2", 14, NAN, 20, True, False, 2, 3),
        ("Offensive Rebound", 15, NAN, 20, False, False, 2, 3),
        ("Jump Shot", 5, NAN, 10, True, False, 2, 3),
        ("Substitution", 6, 5, 10, False, False, 2, 3),       # entra 6, sale 5
        ("Three Point Jumper", 6, NAN, 10, True, True, 5, 3),
        ("Technical Foul", 99, NAN, 10, False, False, 5, 3),  # alguien del banco: no entra al quinteto
    ]
    j = pd.DataFrame(filas, columns=["tipo", "athlete_id_1", "athlete_id_2", "team_id", "shooting_play", "scoring_play",
                                     "home_score", "away_score"])
    j["athlete_id_3"] = NAN
    j["game_id"] = 7
    j["home_team_id"], j["away_team_id"] = 10, 20
    j["period_number"] = 1
    j["t"] = np.arange(len(j)) * 20.0
    return j


EQUIPOS = {**{(7, p): 10 for p in (1, 2, 3, 4, 5, 6, 99)}, **{(7, p): 20 for p in (11, 12, 13, 14, 15)}}


def test_marcar_eventos_tiros_libres_perdidas_y_rebotes_ofensivos():
    j = al.marcar_eventos(_jugadas())
    assert j.es_fga.sum() == 5          # tiros de campo, sin contar los libres
    assert j.es_fta.sum() == 2
    assert j.es_tov.sum() == 1
    # Ambos rebotes ofensivos alargan la posesión: tras un tiro fallado y tras el último libre fallado.
    assert j.oreb_real.tolist()[2] == 1 and j.oreb_real.tolist()[9] == 1
    assert j.d_local.sum() == 5 and j.d_visita.sum() == 3


def test_rebote_tras_un_primer_libre_fallado_no_cuenta():
    j = _jugadas()
    j.loc[7, ["scoring_play", "away_score"]] = [False, 2]
    j.loc[8, "tipo"] = "Offensive Rebound"  # después del 1 de 2: la posesión sigue de todos modos
    j.loc[8, "shooting_play"] = False
    m = al.marcar_eventos(j)
    assert m.oreb_real.tolist()[8] == 0


def test_tramos_se_cortan_en_cada_cambio():
    t, control = al.tramos_partido(al.marcar_eventos(_jugadas()), EQUIPOS)
    assert len(t) == 2
    assert t.local_ids.tolist() == [(1, 2, 3, 4, 5), (1, 2, 3, 4, 6)]
    assert t.visita_ids.tolist() == [(11, 12, 13, 14, 15)] * 2
    assert t.valido.all()
    assert t.pts_local.tolist() == [2.0, 3.0] and t.pts_visita.tolist() == [3.0, 0.0]
    assert t.fga_visita.tolist() == [2, 0] and t.fta_visita.tolist() == [2, 0] and t.oreb_visita.tolist() == [2, 0]
    assert t.tov_local.tolist() == [1, 0]
    # Todos los tiradores de campo estaban en cancha según el quinteto reconstruido.
    assert control == {"tiros": 5, "tirador_en_cancha": 5}


def test_quinteto_incompleto_se_marca_como_invalido():
    j = _jugadas()
    j = j[~j.athlete_id_1.isin([15])]   # el 15 nunca aparece y no hay periodo anterior para completarlo
    t, _ = al.tramos_partido(al.marcar_eventos(j), EQUIPOS)
    assert not t.valido.any()
    assert t.visita_ids.iloc[0] == (11, 12, 13, 14)
