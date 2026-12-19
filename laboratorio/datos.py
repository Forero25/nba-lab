"""Carga de los datos publicados por el pipeline.

En local lee la carpeta publicado/. Publicada, descarga los archivos del release «datos» del
repositorio (los reemplaza la corrida diaria) y los vuelve a leer si tienen más de seis horas.

Si la descarga falla al vencer la copia (un corte de red, GitHub caído un rato), la app sigue con la copia
anterior y lo vuelve a intentar en la siguiente carga, en vez de mostrar un error a quien la está usando.
Sin copia anterior, el error sí sube: no hay datos que mostrar.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass

import pandas as pd

ORIGEN = os.environ.get("ORIGEN_DATOS", "https://github.com/Forero25/nba-lab/releases/download/datos/")
LOCAL = pathlib.Path(__file__).resolve().parent.parent / "publicado"
CACHE = pathlib.Path(tempfile.gettempdir()) / "nba-lab"
ARCHIVOS = ["jugadores.parquet", "tiros.parquet", "equipos.parquet", "resumen.json", "modelo_tiro.json", "rapm.json"]
VIGENCIA = 6 * 3600


@dataclass
class Datos:
    jugadores: pd.DataFrame
    tiros: pd.DataFrame
    equipos: pd.DataFrame
    resumen: dict
    modelo: dict
    rapm: dict
    leido: float


def _ruta(nombre: str) -> pathlib.Path:
    if os.environ.get("USAR_LOCAL", "1") == "1" and (LOCAL / nombre).exists():
        return LOCAL / nombre
    CACHE.mkdir(parents=True, exist_ok=True)
    destino = CACHE / nombre
    if not destino.exists() or time.time() - destino.stat().st_mtime > VIGENCIA:
        tmp = destino.with_suffix(".tmp")
        try:
            with urllib.request.urlopen(urllib.request.Request(ORIGEN + nombre, headers={"User-Agent": "nba-lab"}), timeout=120) as r:
                contenido = r.read()
            if not contenido:
                raise OSError(f"{nombre} llegó vacío")
        except OSError as e:  # URLError, HTTPError, tiempo agotado y cortes de conexión son OSError
            if not destino.exists():
                raise
            print(f"aviso: no se pudo actualizar {nombre} ({e}); se usa la copia anterior", file=sys.stderr)
            return destino
        tmp.write_bytes(contenido)
        tmp.replace(destino)
    return destino


def cargar() -> Datos:
    rutas = {n: _ruta(n) for n in ARCHIVOS}
    leer_json = lambda n: json.loads(rutas[n].read_text(encoding="utf-8"))
    j = pd.read_parquet(rutas["jugadores.parquet"])
    j["similares"] = j["similares"].map(json.loads)
    return Datos(
        jugadores=j,
        tiros=pd.read_parquet(rutas["tiros.parquet"]),
        equipos=pd.read_parquet(rutas["equipos.parquet"]),
        resumen=leer_json("resumen.json"),
        modelo=leer_json("modelo_tiro.json"),
        rapm=leer_json("rapm.json"),
        leido=time.time(),
    )


_DATOS: Datos | None = None


def datos() -> Datos:
    """Datos compartidos por todas las sesiones; se recargan cuando vencen."""
    global _DATOS
    if _DATOS is None or time.time() - _DATOS.leido > VIGENCIA:
        try:
            _DATOS = cargar()
        except Exception as e:  # noqa: BLE001 - un archivo nuevo ilegible no debe tumbar la app que ya funciona
            if _DATOS is None:
                raise
            print(f"aviso: no se pudieron recargar los datos ({e}); se siguen usando los anteriores", file=sys.stderr)
    return _DATOS
