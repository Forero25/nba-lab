"""Descarga el play-by-play y los box scores de jugadores de ESPN que publica sportsdataverse
(hoopR-nba-data, licencia CC BY 4.0). Uso: python -m pipeline.descargar

Cada archivo se baja a un temporal, se revisa (Parquet legible, al menos una fila y las columnas
que lee el resto del pipeline) y solo entonces reemplaza al anterior en data/crudo. Antes se
escribía directo en el destino: si el último reintento se cortaba a la mitad quedaba un Parquet
truncado, y si sportsdataverse cambiaba el nombre de una columna el error salía varios pasos
después (en tiros, alineaciones o perfiles) con un KeyError difícil de rastrear. Un 404 ya no se
reintenta: el archivo no existe y esperar no lo hace aparecer.
"""
from __future__ import annotations

import os
import pathlib
import time
import urllib.error
import urllib.request

import pyarrow.parquet as pq

from pipeline.comun import CRUDO, FUENTE, temporadas
from pipeline.perfiles import COLS

ARCHIVOS = {
    "pbp": "espn_nba_pbp/play_by_play_{t}.parquet",
    "box": "espn_nba_player_boxscores/player_box_{t}.parquet",
}
UA = {"User-Agent": "nba-lab portfolio project (github.com/Forero25/nba-lab)"}

# Columnas que leen pipeline/tiros.py y pipeline/alineaciones.py (pbp) y pipeline/perfiles.py y
# pipeline/rapm.py (box). Si falta alguna, la descarga se detiene aquí con el nombre de la columna.
COLUMNAS = {
    "pbp": ["game_id", "game_play_number", "type_text", "period_number", "start_quarter_seconds_remaining",
            "home_score", "away_score", "team_id", "home_team_id", "away_team_id", "shooting_play",
            "scoring_play", "athlete_id_1", "athlete_id_2", "athlete_name_1", "coordinate_x_raw", "coordinate_y_raw",
            "points_attempted", "season_type", "game_date", "home_team_abbrev", "away_team_abbrev"],
    "box": ["game_id", "game_date", "season_type", "athlete_id", "athlete_display_name", "team_id",
            "team_abbreviation", "team_display_name", "opponent_team_id", "did_not_play", *COLS],
}


def validar(clave: str, ruta: pathlib.Path) -> int:
    """Filas del Parquet si se puede leer y trae las columnas esperadas; si no, ValueError con el motivo."""
    try:
        meta = pq.ParquetFile(ruta)
    except Exception as e:  # noqa: BLE001 - archivo truncado, página HTML o cualquier cosa que no sea Parquet
        raise ValueError(f"{ruta.name}: no es un Parquet legible ({e})") from e
    filas = meta.metadata.num_rows
    if filas == 0:
        raise ValueError(f"{ruta.name}: no tiene filas")
    faltan = [c for c in COLUMNAS[clave] if c not in meta.schema_arrow.names]
    if faltan:
        raise ValueError(f"{ruta.name}: faltan las columnas {faltan}")
    return filas


def bajar(url: str, destino: pathlib.Path, intentos: int = 4, espera: float = 10) -> None:
    """Escribe la URL en destino.tmp; reintenta ante cortes de red, pero no ante un 404."""
    tmp = destino.with_name(destino.name + ".tmp")
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                while bloque := r.read(1 << 20):
                    f.write(bloque)
            return
        except urllib.error.HTTPError as e:
            if e.code == 404 or i == intentos - 1:
                tmp.unlink(missing_ok=True)
                raise
            print(f"  reintento {i + 1}: {e}", flush=True)
        except Exception as e:  # red inestable: reintentar con espera creciente
            if i == intentos - 1:
                tmp.unlink(missing_ok=True)
                raise
            print(f"  reintento {i + 1}: {e}", flush=True)
        time.sleep(espera * (i + 1))


def traer(clave: str, url: str, destino: pathlib.Path, bajar=bajar) -> int:
    """Baja, valida y reemplaza: si algo falla, el archivo anterior en data/crudo queda intacto."""
    tmp = destino.with_name(destino.name + ".tmp")
    bajar(url, destino)
    try:
        filas = validar(clave, tmp)
    except ValueError:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, destino)
    return filas


def main(crudo: pathlib.Path = CRUDO, bajar=bajar) -> None:
    crudo.mkdir(parents=True, exist_ok=True)
    for t in temporadas():
        for clave, patron in ARCHIVOS.items():
            destino = crudo / f"{clave}_{t}.parquet"
            t0 = time.time()
            filas = traer(clave, f"{FUENTE}/{patron.format(t=t)}", destino, bajar)
            print(f"{destino.name}: {filas:,} filas, {destino.stat().st_size / 1e6:.1f} MB en {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
