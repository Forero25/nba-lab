"""Descarga el play-by-play y los box scores de jugadores de ESPN que publica sportsdataverse
(hoopR-nba-data, licencia CC BY 4.0). Uso: python -m pipeline.descargar"""
from __future__ import annotations

import time
import urllib.request

from pipeline.comun import CRUDO, FUENTE, temporadas

ARCHIVOS = {
    "pbp": "espn_nba_pbp/play_by_play_{t}.parquet",
    "box": "espn_nba_player_boxscores/player_box_{t}.parquet",
}


def bajar(url: str, destino, intentos: int = 4) -> None:
    for i in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nba-lab"})
            with urllib.request.urlopen(req, timeout=600) as r, open(destino, "wb") as f:
                while bloque := r.read(1 << 20):
                    f.write(bloque)
            return
        except Exception as e:  # red inestable: reintentar con espera creciente
            if i == intentos - 1:
                raise
            print(f"  reintento {i + 1}: {e}", flush=True)
            time.sleep(10 * (i + 1))


def main() -> None:
    CRUDO.mkdir(parents=True, exist_ok=True)
    for t in temporadas():
        for clave, patron in ARCHIVOS.items():
            ruta = patron.format(t=t)
            destino = CRUDO / f"{clave}_{t}.parquet"
            t0 = time.time()
            bajar(f"{FUENTE}/{ruta}", destino)
            print(f"{destino.name}: {destino.stat().st_size / 1e6:.1f} MB en {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
