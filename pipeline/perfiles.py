"""Perfil avanzado de jugadores y equipos a partir de los box scores (temporada regular).

Las fórmulas siguen las definiciones habituales de Basketball-Reference y de Dean Oliver
(«Basketball on Paper»). Las de porcentaje (uso, asistencias, rebotes, robos, tapones) comparan
al jugador con lo que hicieron su equipo y el rival en los partidos que jugó, ponderado por sus
minutos en cancha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.comun import CRUDO, DERIVADO, temporadas

COLS = {
    "field_goals_made": "fgm", "field_goals_attempted": "fga", "three_point_field_goals_made": "fg3m",
    "three_point_field_goals_attempted": "fg3a", "free_throws_made": "ftm", "free_throws_attempted": "fta",
    "offensive_rebounds": "oreb", "defensive_rebounds": "dreb", "assists": "ast", "steals": "stl", "blocks": "blk",
    "turnovers": "tov", "fouls": "pf", "points": "pts", "minutes": "min",
}
# Mínimo de minutos para entrar en percentiles y similares: en la temporada en curso escala con lo jugado.
MIN_MINUTOS_COMPLETA = 1000


def box_regular(temporada: int) -> pd.DataFrame:
    b = pd.read_parquet(CRUDO / f"box_{temporada}.parquet")
    b = b[(b["season_type"] == 2) & ~b["did_not_play"].fillna(False).astype(bool)].copy()
    # Solo los 30 equipos (fuera los del Juego de las Estrellas).
    reales = b.groupby("team_abbreviation")["game_id"].nunique()
    b = b[b["team_abbreviation"].isin(reales[reales >= 5].index)]
    b = b.rename(columns=COLS)
    for c in COLS.values():
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0)
    return b


def totales_equipo(b: pd.DataFrame) -> pd.DataFrame:
    """Totales de cada equipo y de su rival en cada partido."""
    t = b.groupby(["game_id", "team_id", "team_abbreviation", "team_display_name", "opponent_team_id"], as_index=False)[list(COLS.values())].sum()
    t["pos"] = t["fga"] + 0.44 * t["fta"] - t["oreb"] + t["tov"]
    opp = t.drop(columns=["opponent_team_id", "team_abbreviation", "team_display_name"]).rename(
        columns={"team_id": "opponent_team_id", **{c: f"opp_{c}" for c in list(COLS.values()) + ["pos"]}})
    t = t.merge(opp, on=["game_id", "opponent_team_id"])
    gana = b.groupby(["game_id", "team_id"])["team_winner"].first().astype(bool).rename("gano")
    return t.merge(gana, on=["game_id", "team_id"])


def perfiles_jugadores(b: pd.DataFrame, eq: pd.DataFrame, temporada: int) -> pd.DataFrame:
    x = b.merge(eq.add_prefix("tm_").rename(columns={"tm_game_id": "game_id", "tm_team_id": "team_id"}), on=["game_id", "team_id"])
    # Totales del equipo ponderados por la fracción de minutos del jugador (MP / (TmMP/5)).
    f = x["min"] / (x["tm_min"] / 5).replace(0, np.nan)
    agg = {c: "sum" for c in COLS.values()}
    for c in ["fgm", "fga", "fta", "tov", "oreb", "dreb", "pos"]:
        x[f"w_tm_{c}"] = f * x[f"tm_{c}"]
    for c in ["oreb", "dreb", "fga", "fg3a", "pos"]:
        x[f"w_opp_{c}"] = f * x[f"tm_opp_{c}"]
    agg.update({c: "sum" for c in x.columns if c.startswith("w_")})
    g = x.sort_values("game_date").groupby("athlete_id")
    p = g.agg(agg)
    meta = g.agg(jugador=("athlete_display_name", "last"), equipo=("team_abbreviation", "last"),
                 posicion=("athlete_position_abbreviation", "last"), partidos=("game_id", "nunique"),
                 titular=("starter", "sum"))
    p = meta.join(p).reset_index().rename(columns={"athlete_id": "jugador_id"})
    p["jugador_id"] = p["jugador_id"].astype("int64")
    m = p["min"].replace(0, np.nan)
    tsa = p["fga"] + 0.44 * p["fta"]
    p["ts"] = p["pts"] / (2 * tsa.replace(0, np.nan))
    p["efg"] = (p["fgm"] + 0.5 * p["fg3m"]) / p["fga"].replace(0, np.nan)
    p["usg"] = (p["fga"] + 0.44 * p["fta"] + p["tov"]) / (p["w_tm_fga"] + 0.44 * p["w_tm_fta"] + p["w_tm_tov"]).replace(0, np.nan)
    p["ast_pct"] = p["ast"] / (p["w_tm_fgm"] - p["fgm"]).replace(0, np.nan)
    p["oreb_pct"] = p["oreb"] / (p["w_tm_oreb"] + p["w_opp_dreb"]).replace(0, np.nan)
    p["dreb_pct"] = p["dreb"] / (p["w_tm_dreb"] + p["w_opp_oreb"]).replace(0, np.nan)
    p["stl_pct"] = p["stl"] / p["w_opp_pos"].replace(0, np.nan)
    p["blk_pct"] = p["blk"] / (p["w_opp_fga"] - p["w_opp_fg3a"]).replace(0, np.nan)
    p["tov_pct"] = p["tov"] / (tsa + p["tov"]).replace(0, np.nan)
    p["tasa_triples"] = p["fg3a"] / p["fga"].replace(0, np.nan)
    p["tasa_libres"] = p["fta"] / p["fga"].replace(0, np.nan)
    p["fg3_pct"] = p["fg3m"] / p["fg3a"].replace(0, np.nan)
    p["ft_pct"] = p["ftm"] / p["fta"].replace(0, np.nan)
    for c in ["pts", "ast", "oreb", "dreb", "stl", "blk", "tov"]:
        p[f"{c}_36"] = 36 * p[c] / m
    p["reb_36"] = p["oreb_36"] + p["dreb_36"]
    p["min_partido"] = p["min"] / p["partidos"]
    p["temporada"] = temporada
    return p.drop(columns=[c for c in p.columns if c.startswith("w_")])


def perfiles_equipos(eq: pd.DataFrame, temporada: int) -> pd.DataFrame:
    s = eq.groupby(["team_id", "team_abbreviation", "team_display_name"]).agg(
        partidos=("game_id", "nunique"), ganados=("gano", "sum"),
        **{c: (c, "sum") for c in ["pts", "fgm", "fga", "fg3m", "fta", "ftm", "oreb", "dreb", "tov", "pos", "min",
                                   "opp_pts", "opp_fgm", "opp_fga", "opp_fg3m", "opp_fta", "opp_ftm", "opp_oreb", "opp_dreb", "opp_tov", "opp_pos"]}
    ).reset_index()
    pos = (s["pos"] + s["opp_pos"]) / 2
    s["ortg"] = 100 * s["pts"] / pos
    s["drtg"] = 100 * s["opp_pts"] / pos
    s["net"] = s["ortg"] - s["drtg"]
    s["ritmo"] = 48 * pos / (s["min"] / 5)
    # Los cuatro factores de Dean Oliver, en ataque y en defensa.
    s["efg"] = (s["fgm"] + 0.5 * s["fg3m"]) / s["fga"]
    s["tov_pct"] = s["tov"] / (s["fga"] + 0.44 * s["fta"] + s["tov"])
    s["oreb_pct"] = s["oreb"] / (s["oreb"] + s["opp_dreb"])
    s["ft_rate"] = s["ftm"] / s["fga"]
    s["opp_efg"] = (s["opp_fgm"] + 0.5 * s["opp_fg3m"]) / s["opp_fga"]
    s["opp_tov_pct"] = s["opp_tov"] / (s["opp_fga"] + 0.44 * s["opp_fta"] + s["opp_tov"])
    s["dreb_pct"] = s["dreb"] / (s["dreb"] + s["opp_oreb"])
    s["opp_ft_rate"] = s["opp_ftm"] / s["opp_fga"]
    s["temporada"] = temporada
    return s.rename(columns={"team_abbreviation": "equipo", "team_display_name": "nombre"})


def main() -> None:
    DERIVADO.mkdir(parents=True, exist_ok=True)
    jug, eqs = [], []
    for t in temporadas():
        b = box_regular(t)
        eq = totales_equipo(b)
        jug.append(perfiles_jugadores(b, eq, t))
        eqs.append(perfiles_equipos(eq, t))
    j, e = pd.concat(jug, ignore_index=True), pd.concat(eqs, ignore_index=True)
    j.to_parquet(DERIVADO / "jugadores_box.parquet", index=False)
    e.to_parquet(DERIVADO / "equipos.parquet", index=False)
    print(e.sort_values(["temporada", "net"], ascending=[True, False]).groupby("temporada").head(3)[["temporada", "equipo", "ganados", "partidos", "ortg", "drtg", "net", "ritmo"]].round(1).to_string(index=False))
    print(j[j["min"] >= 1500].nlargest(5, "usg")[["jugador", "usg", "ts", "ast_pct", "pts_36"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
