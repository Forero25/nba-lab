"""Reconstruye quiénes estaban en cancha en cada jugada y arma los tramos sin cambios («stints»).

ESPN no dice quién empieza cada periodo. Se infiere: un jugador estaba en cancha al empezar el
periodo si aparece en una jugada (tiro, rebote, falta, pérdida, o saliendo en un cambio) antes de
entrar por un cambio. Si a un equipo le faltan jugadores (alguien jugó todo el periodo sin
registrar nada), se completan con los que terminaron el periodo anterior y no salieron. Los tramos
con un quinteto que no se pudo completar se descartan, y se informa cuántos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.comun import CRUDO, DERIVADO, temporadas
from pipeline.tiros import es_perdida, preparar_jugadas

NO_EN_CANCHA = ("Technical", "Ejection", "Timeout", "Delay", "Coach", "Review", "End ", "Instant Replay")


def mapa_equipos(box: pd.DataFrame) -> dict[tuple[int, int], int]:
    b = box.dropna(subset=["athlete_id", "team_id"])
    return {(int(g), int(a)): int(t) for g, a, t in zip(b["game_id"], b["athlete_id"], b["team_id"])}


def _apariciones(fila) -> list[int]:
    ids = []
    for c in ("athlete_id_1", "athlete_id_2", "athlete_id_3"):
        v = getattr(fila, c)
        if v == v and v is not None:  # no es NaN
            ids.append(int(v))
    return ids


def quintetos_iniciales(ev: pd.DataFrame, equipos: dict, juego: int, previos: dict[int, set]) -> dict[int, set]:
    """Quinteto de cada equipo al empezar el periodo."""
    vistos: dict[int, set] = {}
    entraron: set[int] = set()
    for f in ev.itertuples(index=False):
        if f.tipo == "Substitution":
            entra, sale = f.athlete_id_1, f.athlete_id_2
            if sale == sale and int(sale) not in entraron:
                eq = equipos.get((juego, int(sale)))
                if eq is not None:
                    vistos.setdefault(eq, set()).add(int(sale))
            if entra == entra:
                entraron.add(int(entra))
            continue
        if any(p in f.tipo for p in NO_EN_CANCHA):
            continue
        for a in _apariciones(f):
            eq = equipos.get((juego, a))
            if eq is not None and a not in entraron:
                vistos.setdefault(eq, set()).add(a)
    for eq, conjunto in vistos.items():
        if len(conjunto) < 5:
            for a in sorted(previos.get(eq, set()) - conjunto - entraron):
                if len(conjunto) == 5:
                    break
                conjunto.add(a)
    return vistos


def tramos_partido(j: pd.DataFrame, equipos: dict) -> tuple[pd.DataFrame, dict]:
    """Devuelve los tramos de un partido con el quinteto de cada equipo y sus estadísticas."""
    juego = int(j["game_id"].iloc[0])
    local, visita = int(j["home_team_id"].iloc[0]), int(j["away_team_id"].iloc[0])
    filas, control = [], {"tiros": 0, "tirador_en_cancha": 0}
    previos: dict[int, set] = {}
    for periodo, ev in j.groupby("period_number", sort=True):
        en_cancha = quintetos_iniciales(ev, equipos, juego, previos)
        tramo = None
        for f in ev.itertuples(index=False):
            if f.tipo == "Substitution":
                entra, sale = f.athlete_id_1, f.athlete_id_2
                eq = equipos.get((juego, int(entra))) if entra == entra else None
                if eq is None and sale == sale:
                    eq = equipos.get((juego, int(sale)))
                if eq is not None:
                    s = en_cancha.setdefault(eq, set())
                    if sale == sale:
                        s.discard(int(sale))
                    if entra == entra:
                        s.add(int(entra))
                tramo = None
                continue
            if tramo is None:
                ql, qv = en_cancha.get(local, set()), en_cancha.get(visita, set())
                tramo = {"partido": juego, "periodo": int(periodo), "t0": float(f.t),
                         "local_ids": tuple(sorted(ql)), "visita_ids": tuple(sorted(qv)),
                         "valido": len(ql) == 5 and len(qv) == 5,
                         "pts_local": 0.0, "pts_visita": 0.0,
                         **{f"{k}_{lado}": 0.0 for k in ("fga", "fta", "oreb", "tov") for lado in ("local", "visita")}}
                filas.append(tramo)
            lado = "local" if f.team_id == local else "visita" if f.team_id == visita else None
            tramo["pts_local"] += f.d_local
            tramo["pts_visita"] += f.d_visita
            tramo["t1"] = float(f.t)
            if lado:
                tramo[f"fga_{lado}"] += f.es_fga
                tramo[f"fta_{lado}"] += f.es_fta
                tramo[f"oreb_{lado}"] += f.oreb_real
                tramo[f"tov_{lado}"] += f.es_tov
            if f.es_fga and lado and f.athlete_id_1 == f.athlete_id_1:
                control["tiros"] += 1
                control["tirador_en_cancha"] += int(int(f.athlete_id_1) in (tramo["local_ids"] if lado == "local" else tramo["visita_ids"]))
        previos = {eq: set(s) for eq, s in en_cancha.items()}
    return pd.DataFrame(filas), control


def marcar_eventos(j: pd.DataFrame) -> pd.DataFrame:
    j = j.copy()
    ft = j["tipo"].str.contains("Free Throw", na=False)
    tiro = j["shooting_play"].fillna(False).astype(bool)
    j["es_fga"] = (tiro & ~ft).astype(int)
    j["es_fta"] = (tiro & ft & ~j["tipo"].str.contains("Technical", na=False)).astype(int)
    j["es_tov"] = ((es_perdida(j["tipo"]) & ~j["tipo"].isin(["Offensive Charge", "Offensive Foul", "No Turnover"])) | (j["tipo"] == "Traveling")).astype(int)
    # Rebote ofensivo que alarga la posesión: tras un tiro de campo fallado o un último libre fallado.
    previo = j.groupby("game_id")["tipo"].shift(1)
    previo_anota = j.groupby("game_id")["scoring_play"].shift(1).fillna(False).astype(bool)
    previo_tiro = j.groupby("game_id")["shooting_play"].shift(1).fillna(False).astype(bool)
    ultimo_libre = previo.str.contains(r"Free Throw - (?:1 of 1|2 of 2|3 of 3)", regex=True, na=False)
    tras_fallo = previo_tiro & ~previo_anota & (~previo.str.contains("Free Throw", na=False) | ultimo_libre)
    j["oreb_real"] = ((j["tipo"] == "Offensive Rebound") & tras_fallo).astype(int)
    g = j.groupby("game_id")
    j["d_local"] = (j["home_score"] - g["home_score"].shift(1).fillna(0)).clip(lower=0)
    j["d_visita"] = (j["away_score"] - g["away_score"].shift(1).fillna(0)).clip(lower=0)
    return j


def posesiones(fga, fta, oreb, tov):
    return fga + 0.44 * fta - oreb + tov


def tramos_temporada(pbp: pd.DataFrame, box: pd.DataFrame, temporada: int) -> tuple[pd.DataFrame, dict]:
    pbp = pbp[pbp["season_type"] == 2]  # temporada regular
    j = marcar_eventos(preparar_jugadas(pbp))
    equipos = mapa_equipos(box)
    partes, control = [], {"tiros": 0, "tirador_en_cancha": 0}
    for _, g in j.groupby("game_id", sort=False):
        t, c = tramos_partido(g, equipos)
        partes.append(t)
        control = {k: control[k] + c[k] for k in control}
    tr = pd.concat(partes, ignore_index=True)
    tr["temporada"] = temporada
    tr["segundos"] = (tr["t1"] - tr["t0"]).clip(lower=0)
    tr["pos_local"] = posesiones(tr.fga_local, tr.fta_local, tr.oreb_local, tr.tov_local)
    tr["pos_visita"] = posesiones(tr.fga_visita, tr.fta_visita, tr.oreb_visita, tr.tov_visita)
    control["tramos"] = len(tr)
    control["tramos_validos"] = int(tr["valido"].sum())
    control["posesiones_validas"] = float((tr.pos_local + tr.pos_visita)[tr.valido].sum() / 2)
    control["posesiones_totales"] = float((tr.pos_local + tr.pos_visita).sum() / 2)
    return tr, control


def main() -> None:
    DERIVADO.mkdir(parents=True, exist_ok=True)
    partes = []
    for t in temporadas():
        pbp = pd.read_parquet(CRUDO / f"pbp_{t}.parquet")
        box = pd.read_parquet(CRUDO / f"box_{t}.parquet")
        tr, c = tramos_temporada(pbp, box, t)
        partidos = tr.partido.nunique()
        print(f"{t}: {partidos} partidos, {c['tramos']:,} tramos, {c['tramos_validos'] / c['tramos']:.1%} válidos, "
              f"{c['posesiones_validas'] / c['posesiones_totales']:.1%} de las posesiones, "
              f"{c['posesiones_totales'] / partidos / 1:.1f} posesiones por partido (ambos equipos /2), "
              f"tirador en cancha {c['tirador_en_cancha'] / c['tiros']:.2%}")
        partes.append(tr)
    tr = pd.concat(partes, ignore_index=True)
    tr["local_ids"] = tr["local_ids"].map(list)
    tr["visita_ids"] = tr["visita_ids"].map(list)
    tr.to_parquet(DERIVADO / "tramos.parquet", index=False)


if __name__ == "__main__":
    main()
