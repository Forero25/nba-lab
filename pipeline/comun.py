"""Rutas, temporadas y utilidades compartidas por el pipeline."""
from __future__ import annotations

import datetime as dt
import pathlib

RAIZ = pathlib.Path(__file__).resolve().parent.parent
CRUDO = RAIZ / "data" / "crudo"
DERIVADO = RAIZ / "data" / "derivado"
PUBLICADO = RAIZ / "publicado"

FUENTE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SEMILLA = 2026

# Temporada de ESPN: la que termina en ese año (2026 = 2025-26).
def temporada_actual(hoy: dt.date | None = None) -> int:
    hoy = hoy or dt.date.today()
    return hoy.year + 1 if hoy.month >= 10 else hoy.year


def temporadas(hoy: dt.date | None = None) -> list[int]:
    """La última temporada completa y la que está en curso."""
    t = temporada_actual(hoy)
    return [t - 1, t]


def etiqueta(temporada: int) -> str:
    return f"{temporada - 1}-{str(temporada)[2:]}"
