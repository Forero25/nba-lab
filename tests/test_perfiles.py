"""Pruebas de las fórmulas de pipeline/perfiles.py con un partido sintético calculable a mano.

Equipo 1 (A): el jugador 101 y cuatro compañeros iguales. Equipo 2 (B): cinco jugadores iguales.
Todos juegan los 48 minutos, salvo en la prueba de ponderación por minutos.
"""
import pandas as pd
import pytest

from pipeline.perfiles import perfiles_equipos, perfiles_jugadores, totales_equipo

STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "pts", "min"]
#                fgm fga 3m 3a ftm fta or dr ast stl blk tov pf pts min
ESTRELLA_A = [10, 20, 2, 5, 4, 5, 2, 6, 3, 1, 1, 2, 2, 26, 48]
COMPANERO_A = [5, 10, 1, 3, 2, 2, 1, 5, 4, 1, 0, 3, 2, 13, 48]
JUGADOR_B = [6, 14, 1, 4, 1, 2, 2, 4, 3, 1, 1, 2, 3, 14, 48]
# Totales que salen de lo anterior (A = estrella + 4 compañeros; B = 5 jugadores):
# A: fgm 30, fga 60, 3m 6, 3a 17, ftm 12, fta 13, oreb 6, dreb 26, tov 14, pts 78
# B: fgm 30, fga 70, 3m 5, 3a 20, ftm 5, fta 10, oreb 10, dreb 20, tov 10, pts 70
POS_A = 60 + 0.44 * 13 - 6 + 14   # 73,72
POS_B = 70 + 0.44 * 10 - 10 + 10  # 74,4


def _fila(jugador, equipo, rival, stats, gano, titular=True):
    return {
        "game_id": 1, "game_date": "2026-11-01", "team_id": equipo, "opponent_team_id": rival,
        "team_abbreviation": {1: "AAA", 2: "BBB"}[equipo], "team_display_name": f"Equipo {equipo}",
        "athlete_id": jugador, "athlete_display_name": f"Jugador {jugador}", "athlete_position_abbreviation": "G",
        "starter": titular, "team_winner": gano, **dict(zip(STATS, stats)),
    }


def _box(filas_extra=(), estrella=ESTRELLA_A):
    filas = [_fila(101, 1, 2, estrella, True)]
    filas += [_fila(j, 1, 2, COMPANERO_A, True) for j in range(102, 106)]
    filas += [_fila(j, 2, 1, JUGADOR_B, False) for j in range(201, 206)]
    return pd.DataFrame(filas + list(filas_extra))


def test_totales_de_equipo_y_del_rival():
    t = totales_equipo(_box()).set_index("team_id")
    assert len(t) == 2
    assert t.loc[1, "pts"] == 78 and t.loc[1, "opp_pts"] == 70
    assert t.loc[2, "pts"] == 70 and t.loc[2, "opp_pts"] == 78
    assert t.loc[1, "pos"] == pytest.approx(POS_A)
    assert t.loc[1, "opp_pos"] == pytest.approx(POS_B)
    assert bool(t.loc[1, "gano"]) and not bool(t.loc[2, "gano"])


def test_perfiles_de_equipo_cuadran_entre_rivales():
    e = perfiles_equipos(totales_equipo(_box()), 2027).set_index("equipo")
    a, b = e.loc["AAA"], e.loc["BBB"]
    ritmo = (POS_A + POS_B) / 2   # en un partido de 48 minutos el ritmo es el promedio de posesiones
    assert a["ortg"] == pytest.approx(100 * 78 / ritmo)
    assert a["ortg"] == pytest.approx(b["drtg"]) and a["drtg"] == pytest.approx(b["ortg"])
    assert a["net"] + b["net"] == pytest.approx(0)
    assert a["ritmo"] == pytest.approx(ritmo) and b["ritmo"] == pytest.approx(ritmo)
    # Cuatro factores: el rebote ofensivo de uno y el defensivo del otro se reparten los mismos rebotes.
    assert a["oreb_pct"] == pytest.approx(6 / 26)
    assert a["oreb_pct"] + b["dreb_pct"] == pytest.approx(1)
    assert a["efg"] == pytest.approx((30 + 0.5 * 6) / 60)
    assert a["efg"] == pytest.approx(b["opp_efg"])
    assert a["tov_pct"] == pytest.approx(14 / (60 + 0.44 * 13 + 14))
    assert a["ft_rate"] == pytest.approx(12 / 60)
    assert a["ganados"] == 1 and b["ganados"] == 0 and a["temporada"] == 2027


def test_perfil_de_jugador_con_minutos_completos():
    b = _box()
    p = perfiles_jugadores(b, totales_equipo(b), 2027).set_index("jugador_id")
    s = p.loc[101]
    assert s["ts"] == pytest.approx(26 / (2 * (20 + 0.44 * 5)))
    assert s["efg"] == pytest.approx((10 + 0.5 * 2) / 20)
    assert s["usg"] == pytest.approx((20 + 0.44 * 5 + 2) / (60 + 0.44 * 13 + 14))
    assert s["ast_pct"] == pytest.approx(3 / (30 - 10))      # asistencias sobre las canastas de los compañeros
    assert s["oreb_pct"] == pytest.approx(2 / (6 + 20))      # rebotes ofensivos del equipo + defensivos del rival
    assert s["dreb_pct"] == pytest.approx(6 / (26 + 10))
    assert s["stl_pct"] == pytest.approx(1 / POS_B)
    assert s["blk_pct"] == pytest.approx(1 / (70 - 20))      # solo tiros de dos del rival
    assert s["tov_pct"] == pytest.approx(2 / (20 + 0.44 * 5 + 2))
    assert s["pts_36"] == pytest.approx(36 * 26 / 48)
    assert s["reb_36"] == pytest.approx(36 * 8 / 48)
    assert s["min_partido"] == 48 and s["partidos"] == 1 and s["titular"] == 1
    # Con todos en cancha los 48 minutos, el uso de los cinco de un equipo suma exactamente 1.
    assert p.loc[101:105, "usg"].sum() == pytest.approx(1)
    assert p.loc[201:205, "usg"].sum() == pytest.approx(1)
    assert not any(c.startswith("w_") for c in p.columns)


def test_porcentajes_se_ponderan_por_los_minutos_en_cancha():
    """Si la estrella juega 24 de 48 minutos, se le compara con la mitad de lo que hizo su equipo."""
    media = ESTRELLA_A[:-1] + [24]
    suplente = _fila(106, 1, 2, [0] * 14 + [24], True, titular=False)
    b = _box([suplente], estrella=media)
    p = perfiles_jugadores(b, totales_equipo(b), 2027).set_index("jugador_id")
    s = p.loc[101]
    assert s["usg"] == pytest.approx((20 + 0.44 * 5 + 2) / (0.5 * (60 + 0.44 * 13 + 14)))
    assert s["stl_pct"] == pytest.approx(1 / (0.5 * POS_B))
    assert s["pts_36"] == pytest.approx(36 * 26 / 24)
    # El suplente no tiró ni perdió balones: su uso es cero y su efectividad queda indefinida, no en cero.
    assert p.loc[106, "usg"] == 0
    assert pd.isna(p.loc[106, "ts"]) and pd.isna(p.loc[106, "fg3_pct"])
