"""Tabla de tiros de campo con las variables del modelo de puntos esperados.

Solo entran variables que se conocen en el instante del tiro: dónde, cómo (el tipo que anota
ESPN: tras bote, en carrera, bandeja, mate...), el contexto del partido y cuánto tiempo pasó
desde que el equipo recuperó el balón. Quedan fuera el resultado y lo que pasa después
(asistencia, tapón, falta).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.comun import CRUDO, DERIVADO, temporadas

# Sistema de coordenadas de ESPN (pies): x de 0 a 50 a lo ancho, y desde la línea de fondo.
# El aro está en (25, 1): es el punto que mejor reproduce la distancia que dice cada jugada
# («makes 25-foot three point jumper»), con un error medio de 0,4 pies.
ARO_X, ARO_Y = 25.0, 1.0
MIN_TIPO = 300   # tipos de tiro con menos intentos se agrupan como «Otro»

CAMBIO_POSESION = ("Defensive Rebound",)


def es_perdida(tipo: pd.Series) -> pd.Series:
    return tipo.str.contains("Turnover", case=False, na=False) | tipo.isin(["Traveling", "Offensive Charge", "Offensive Foul"])


def preparar_jugadas(pbp: pd.DataFrame) -> pd.DataFrame:
    """Ordena las jugadas y agrega el marcador previo y el tiempo transcurrido de partido."""
    j = pbp.sort_values(["game_id", "game_play_number"]).reset_index(drop=True)
    j["tipo"] = j["type_text"].astype(str).str.replace("\n", " ", regex=False)
    g = j.groupby("game_id", sort=False)
    j["local_antes"] = g["home_score"].shift(1).fillna(0)
    j["visita_antes"] = g["away_score"].shift(1).fillna(0)
    # Segundos jugados (las prórrogas duran 5 minutos).
    per = j["period_number"].astype(int)
    restante = j["start_quarter_seconds_remaining"].astype(float)
    largo = np.where(per <= 4, 720, 300)
    inicio = np.where(per <= 4, (per - 1) * 720, 2880 + (per - 5) * 300)
    j["t"] = inicio + (largo - restante)
    return j


def variables_contexto(j: pd.DataFrame) -> pd.DataFrame:
    """Segundos desde que el equipo que tira consiguió la posesión y si viene de rebote ofensivo."""
    j = j.copy()
    tiro = j["shooting_play"].fillna(False) & ~j["tipo"].str.contains("Free Throw", na=False)
    anota = j["scoring_play"].fillna(False)
    # Eventos que le dan la posesión a un equipo, y a cuál.
    gana = pd.Series(np.nan, index=j.index)
    rd = j["tipo"].isin(CAMBIO_POSESION)
    gana[rd] = j.loc[rd, "team_id"]
    rival = np.where(j["team_id"] == j["home_team_id"], j["away_team_id"], j["home_team_id"])
    perd = es_perdida(j["tipo"])
    gana[perd] = rival[perd]
    canasta = anota & j["shooting_play"].fillna(False)
    gana[canasta] = rival[canasta]      # tras una canasta (o el último libre anotado) saca el rival
    nuevo_periodo = j["period_number"] != j.groupby("game_id")["period_number"].shift(1)
    j["_inicio_pos"] = np.where(gana.notna() | nuevo_periodo, j["t"], np.nan)
    j["_inicio_pos"] = j.groupby(["game_id", "period_number"])["_inicio_pos"].ffill()
    j["_inicio_pos"] = j.groupby(["game_id", "period_number"])["_inicio_pos"].shift(1)
    j["segundos_posesion"] = (j["t"] - j["_inicio_pos"]).clip(lower=0)
    j["segundos_posesion"] = j["segundos_posesion"].fillna(j["t"] - j.groupby(["game_id", "period_number"])["t"].transform("min"))
    # Rebote ofensivo del mismo equipo justo antes del tiro (segunda oportunidad).
    previo_tipo = j.groupby("game_id")["tipo"].shift(1)
    previo_equipo = j.groupby("game_id")["team_id"].shift(1)
    previo_t = j.groupby("game_id")["t"].shift(1)
    j["tras_rebote_of"] = (previo_tipo == "Offensive Rebound") & (previo_equipo == j["team_id"]) & ((j["t"] - previo_t) <= 4)
    j["es_tiro"] = tiro
    return j


def tabla_tiros(pbp: pd.DataFrame, temporada: int) -> pd.DataFrame:
    j = variables_contexto(preparar_jugadas(pbp))
    s = j[j["es_tiro"]].copy()
    x, y = s["coordinate_x_raw"].astype(float), s["coordinate_y_raw"].astype(float)
    valido = x.between(0, 50) & y.between(-5, 94) & s["athlete_id_1"].notna() & s["points_attempted"].isin([2, 3])
    s = s[valido]
    x, y = s["coordinate_x_raw"].astype(float), s["coordinate_y_raw"].astype(float)
    local = s["team_id"] == s["home_team_id"]
    propios = np.where(local, s["local_antes"], s["visita_antes"])
    ajenos = np.where(local, s["visita_antes"], s["local_antes"])
    out = pd.DataFrame({
        "temporada": temporada,
        "fase": s["season_type"].map({2: "Regular", 3: "Playoffs", 5: "Play-in"}).fillna("Otra"),
        "partido": s["game_id"].astype("int64"),
        "fecha": pd.to_datetime(s["game_date"]).dt.date.astype(str),
        "jugada": s["game_play_number"].astype("int64"),
        "jugador_id": s["athlete_id_1"].astype("int64"),
        "jugador": s["athlete_name_1"].astype(str),
        "equipo_id": s["team_id"].astype("int64"),
        "equipo": np.where(local, s["home_team_abbrev"], s["away_team_abbrev"]),
        "rival": np.where(local, s["away_team_abbrev"], s["home_team_abbrev"]),
        "x": x, "y": y,
        "distancia": np.hypot(x - ARO_X, y - ARO_Y),
        "angulo": np.degrees(np.abs(np.arctan2(x - ARO_X, (y - ARO_Y).clip(lower=0.01)))),
        "triple": (s["points_attempted"] == 3).astype(int),
        "valor": s["points_attempted"].astype(int),
        "tipo_tiro": s["tipo"],
        "periodo": s["period_number"].astype(int).clip(upper=5),
        "segundos_restantes": s["start_quarter_seconds_remaining"].astype(float),
        "margen": (propios - ajenos).astype(float),
        "local": local.astype(int),
        "segundos_posesion": s["segundos_posesion"].astype(float).clip(upper=60),
        "tras_rebote_of": s["tras_rebote_of"].astype(int),
        "anotado": s["scoring_play"].astype(bool).astype(int),
    })
    out["puntos"] = out["anotado"] * out["valor"]
    return out.reset_index(drop=True)


def agrupar_tipos(t: pd.DataFrame, tipos_validos: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    if tipos_validos is None:
        conteo = t["tipo_tiro"].value_counts()
        tipos_validos = sorted(conteo[conteo >= MIN_TIPO].index)
    t = t.copy()
    t["tipo_tiro"] = t["tipo_tiro"].where(t["tipo_tiro"].isin(tipos_validos), "Otro")
    return t, tipos_validos


def main() -> None:
    DERIVADO.mkdir(parents=True, exist_ok=True)
    partes = []
    for t in temporadas():
        pbp = pd.read_parquet(CRUDO / f"pbp_{t}.parquet")
        tabla = tabla_tiros(pbp, t)
        print(f"{t}: {len(tabla):,} tiros de campo, {tabla.partido.nunique():,} partidos, {tabla.anotado.mean():.3f} de acierto")
        partes.append(tabla)
    pd.concat(partes, ignore_index=True).to_parquet(DERIVADO / "tiros.parquet", index=False)


if __name__ == "__main__":
    main()
