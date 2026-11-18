"""Une las métricas y escribe los archivos que lee la app (publicado/).

- jugadores.parquet: perfil avanzado, RAPM, calidad y conversión de tiro, percentiles y similares.
- tiros.parquet: cada tiro de campo con su ubicación, resultado y puntos esperados.
- equipos.parquet: ratings, cuatro factores y calidad de tiro generada y permitida.
- resumen.json: fecha de corte, cobertura y versiones.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from pipeline.comun import DERIVADO, PUBLICADO, etiqueta, temporadas

PERCENTILES = {
    "rapm": "RAPM", "orapm": "RAPM ofensivo", "drapm": "RAPM defensivo",
    "pts_36": "Puntos por 36", "ts": "Tiro verdadero (TS%)", "usg": "Uso", "ast_pct": "Asistencias (AST%)",
    "oreb_pct": "Rebote ofensivo", "dreb_pct": "Rebote defensivo", "stl_pct": "Robos", "blk_pct": "Tapones",
    "tov_pct": "Pérdidas", "xpts_tiro": "Calidad de tiro", "anotacion_sobre_esperado": "Conversión sobre lo esperado",
}
INVERTIDOS = {"tov_pct"}  # menos es mejor
ESTILO = ["usg", "ast_pct", "oreb_pct", "dreb_pct", "stl_pct", "blk_pct", "tov_pct", "tasa_triples", "tasa_libres",
          "ts", "xpts_tiro", "dist_media"]


def zona(t: pd.DataFrame) -> pd.Series:
    """Zonas de tiro de la NBA a partir de las coordenadas (pies)."""
    z = np.select(
        [t["distancia"] < 4,
         (t["triple"] == 0) & t["x"].between(17, 33) & (t["y"] < 19),
         t["triple"] == 0,
         (t["triple"] == 1) & (t["y"] <= 14),
         t["triple"] == 1],
        ["Zona restringida", "Pintura", "Media distancia", "Triple de esquina", "Triple frontal"], "Otro")
    return pd.Series(z, index=t.index)


def tiro_por_jugador(t: pd.DataFrame) -> pd.DataFrame:
    r = t[t["fase"] == "Regular"]
    g = r.groupby(["temporada", "jugador_id"]).agg(tiros=("anotado", "size"), puntos_tiro=("puntos", "sum"),
                                                   xpts_total=("xpts", "sum"), dist_media=("distancia", "mean"))
    g["xpts_tiro"] = g["xpts_total"] / g["tiros"]
    g["pts_tiro"] = g["puntos_tiro"] / g["tiros"]
    # Puntos por encima de lo esperado cada 100 tiros: cuánto mejor (o peor) convierte que un
    # jugador promedio con esos mismos tiros.
    g["anotacion_sobre_esperado"] = 100 * (g["puntos_tiro"] - g["xpts_total"]) / g["tiros"]
    return g.reset_index()


def tiro_por_equipo(t: pd.DataFrame) -> pd.DataFrame:
    r = t[t["fase"] == "Regular"]
    a = r.groupby(["temporada", "equipo"]).agg(xpts_tiro=("xpts", "mean"), pts_tiro=("puntos", "mean"))
    d = r.groupby(["temporada", "rival"]).agg(opp_xpts_tiro=("xpts", "mean"), opp_pts_tiro=("puntos", "mean"))
    d.index = d.index.set_names(["temporada", "equipo"])
    return a.join(d).reset_index()


def calificados(j: pd.DataFrame, partidos_equipo: dict[int, float]) -> pd.Series:
    """1.000 minutos en una temporada completa, proporcional a los partidos jugados en la actual."""
    umbral = j["temporada"].map(lambda t: 1000 * min(1, partidos_equipo[t] / 82))
    return (j["min"] >= umbral) & (j["tiros"].fillna(0) >= 50)


def percentiles(j: pd.DataFrame) -> pd.DataFrame:
    for c in PERCENTILES:
        p = j[j["calificado"]].groupby("temporada")[c].rank(pct=True)
        j[f"pct_{c}"] = (1 - p + 1 / p.groupby(j["temporada"]).transform("size")) if c in INVERTIDOS else p
    return j


def similares(j: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Los k jugadores con el estilo estadístico más parecido (distancia euclídea en z-scores)."""
    c = j[j["calificado"]].dropna(subset=ESTILO).copy()
    z = (c[ESTILO] - c[ESTILO].mean()) / c[ESTILO].std()
    m = z.to_numpy()
    d = np.sqrt(((m[:, None, :] - m[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    # No contar al mismo jugador en la otra temporada como «similar».
    mismo = c["jugador_id"].to_numpy()[:, None] == c["jugador_id"].to_numpy()[None, :]
    d[mismo] = np.inf
    filas = []
    ids = c["jugador_id"].to_numpy()
    for i, (_, r) in enumerate(c.iterrows()):
        orden, vistos = [], set()
        for o in np.argsort(d[i]):   # un jugador aparece una sola vez, en su temporada más parecida
            if ids[o] in vistos or not np.isfinite(d[i, o]):
                continue
            vistos.add(ids[o]); orden.append(o)
            if len(orden) == k:
                break
        filas.append({"temporada": r["temporada"], "jugador_id": r["jugador_id"],
                      "similares": [{"jugador_id": int(c.iloc[o]["jugador_id"]), "jugador": c.iloc[o]["jugador"],
                                     "temporada": int(c.iloc[o]["temporada"]), "equipo": c.iloc[o]["equipo"],
                                     "parecido": round(float(1 / (1 + d[i, o] / len(ESTILO) ** 0.5)), 3)} for o in orden]})
    return pd.DataFrame(filas)


def main() -> None:
    PUBLICADO.mkdir(exist_ok=True)
    previa, actual = temporadas()
    tiros = pd.read_parquet(DERIVADO / "tiros_xpts.parquet")
    tiros["zona"] = zona(tiros)
    box = pd.read_parquet(DERIVADO / "jugadores_box.parquet")
    rapm = pd.read_parquet(DERIVADO / "rapm.parquet")[["temporada", "jugador_id", "orapm", "drapm", "rapm", "posesiones"]]
    equipos = pd.read_parquet(DERIVADO / "equipos.parquet")

    j = box.merge(rapm, on=["temporada", "jugador_id"], how="left").merge(tiro_por_jugador(tiros), on=["temporada", "jugador_id"], how="left")
    partidos = equipos.groupby("temporada")["partidos"].median().to_dict()
    j["calificado"] = calificados(j, partidos)
    j = percentiles(j)
    j = j.merge(similares(j), on=["temporada", "jugador_id"], how="left")
    j["similares"] = j["similares"].map(lambda s: json.dumps(s, ensure_ascii=False) if isinstance(s, list) else "[]")
    j.to_parquet(PUBLICADO / "jugadores.parquet", index=False)

    e = equipos.merge(tiro_por_equipo(tiros), on=["temporada", "equipo"], how="left")
    e.to_parquet(PUBLICADO / "equipos.parquet", index=False)

    cols = ["temporada", "fase", "partido", "fecha", "jugador_id", "jugador", "equipo", "rival", "x", "y", "distancia",
            "triple", "zona", "tipo_tiro", "anotado", "puntos", "xfg", "xpts"]
    t = tiros[cols].copy()
    for c in ["x", "y", "distancia"]:
        t[c] = t[c].astype("float32")
    for c in ["xfg", "xpts"]:
        t[c] = t[c].round(4).astype("float32")
    t.to_parquet(PUBLICADO / "tiros.parquet", index=False, compression="zstd")

    ultima = pd.to_datetime(tiros.loc[tiros.temporada == actual, "fecha"]).max()
    resumen = {
        "generado_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "temporadas": {str(t): etiqueta(t) for t in (previa, actual)},
        "actual": actual, "previa": previa,
        "ultimo_partido": ultima.date().isoformat() if pd.notna(ultima) else None,
        "partidos": {etiqueta(t): int(tiros.loc[tiros.temporada == t, "partido"].nunique()) for t in (previa, actual)},
        "tiros": {etiqueta(t): int((tiros.temporada == t).sum()) for t in (previa, actual)},
        "calificados": {etiqueta(t): int(j.loc[j.temporada == t, "calificado"].sum()) for t in (previa, actual)},
        "minimo_minutos": {etiqueta(t): round(1000 * min(1, partidos[t] / 82)) for t in (previa, actual)},
        "percentiles": PERCENTILES,
        "fuente": "ESPN vía sportsdataverse (hoopR-nba-data), CC BY 4.0",
    }
    (PUBLICADO / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for f in sorted(PUBLICADO.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB")
    print(json.dumps({k: resumen[k] for k in ("ultimo_partido", "partidos", "calificados", "minimo_minutos")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
