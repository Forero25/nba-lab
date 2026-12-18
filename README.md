# NBA Lab

Métricas avanzadas de la NBA calculadas desde el play-by-play, en una app de **Shiny for Python**. Los datos se actualizan cada madrugada.

**App:** por ahora no está publicada en línea; se corre en local con los pasos de [Correrlo](#correrlo) y lee los datos del release `datos`, que sí se actualiza a diario.

## Qué calcula

| Métrica | Qué es | Cómo |
|---|---|---|
| **xPTS** (puntos esperados) | Cuántos puntos vale cada tiro según dónde, cómo y cuándo se lanza | Gradient boosting propio sobre todos los tiros de campo de las dos temporadas (296.040 al 7 de diciembre de 2026; la cuenta diaria está en `resumen.json` del release) |
| **Conversión sobre lo esperado** | Puntos anotados menos xPTS, por cada 100 tiros | Predicciones fuera de muestra: cada partido lo predice un modelo que no lo vio |
| **RAPM** ofensivo y defensivo | Puntos por 100 posesiones que aporta un jugador frente a uno promedio, separado de compañeros y rivales | Ridge ponderada sobre los tramos sin cambios, con alineaciones reconstruidas desde el play-by-play |
| **Perfil avanzado** | TS%, eFG%, uso, AST%, OREB%, DREB%, STL%, BLK%, TOV%, percentiles y jugadores similares | Fórmulas de Basketball-Reference con totales de equipo y rival por partido |
| **Equipos** | Rating ofensivo, defensivo y neto, ritmo y los cuatro factores de Dean Oliver | Box scores agregados por partido |

Temporadas: la última completa y la que está en curso (hoy, 2025-26 y 2026-27).

## Cómo está hecho

```
sportsdataverse (ESPN)  ──>  pipeline/descargar.py   play-by-play y box scores (valida columnas antes de reemplazar)
                             pipeline/tiros.py        tiros de campo con sus variables
                             pipeline/modelo_tiro.py  xPTS: prueba temporal y predicciones fuera de muestra
                             pipeline/alineaciones.py quién estaba en cancha y tramos sin cambios
                             pipeline/rapm.py         RAPM con ridge (prior: la temporada anterior)
                             pipeline/perfiles.py     perfil avanzado y cuatro factores
                             pipeline/publicar.py     archivos de la app ──> release «datos»
app.py + laboratorio/   ──>  Shiny for Python (en local), lee el release
```

GitHub Actions corre todo cada día a las 6:37 a. m. de Bogotá (`.github/workflows/diario.yml`): pruebas, pipeline, prueba de arranque de la app y publicación de los datos.

### Lo que se comprueba

- El modelo de tiro se entrena con la temporada anterior y se evalúa en la actual, que no vio. Se compara contra el acierto medio y contra un modelo que solo usa la distancia y si el tiro es triple, con intervalo por remuestreo de partidos (`publicado/modelo_tiro.json`).
- La reconstrucción de alineaciones cubre más del 99,8 % de las posesiones, y el autor de cada tiro figura en el quinteto reconstruido en más del 99,9 % de los casos.
- Los puntos de los tramos suman el marcador final de cada partido.
- Las pruebas (`tests/`) cubren la geometría de la cancha, la inferencia de quintetos, que la ridge recupere un efecto conocido en datos simulados y las fórmulas de los perfiles (uso, asistencias, rebotes, robos, tapones, cuatro factores, ritmo y ratings) en un partido sintético calculado a mano, incluida la ponderación por minutos en cancha; y, en tiros simulados con probabilidad conocida, las piezas del modelo de tiro: métricas, la diferencia de log loss con remuestreo por partido, la calibración, que la referencia por ubicación aprenda la distancia y que el GBM aproveche el tipo de tiro y le gane a esa referencia sin pasar a la probabilidad verdadera.

## Correrlo

Requiere Python 3.12 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run pytest -q
for paso in descargar tiros modelo_tiro alineaciones rapm perfiles publicar; do uv run python -m pipeline.$paso; done
uv run shiny run app.py
uv run --with playwright python tests/humo_app.py   # recorre cada pestaña en un navegador sin pantalla
```

La app lee `publicado/` si existe; si no, descarga los archivos del release `datos`. La prueba de humo falla si una pestaña muestra un error, si una gráfica no se dibuja o si el servidor escribe un Traceback; la corrida diaria la pasa antes de publicar el release.

## Limitaciones

- Sin datos de tracking: el modelo no sabe dónde estaba el defensor más cercano, que es lo que más explica un tiro.
- El RAPM es ruidoso con pocas posesiones y con jugadores que casi siempre comparten cancha.
- RAPM, perfiles y equipos usan solo la temporada regular.
- ESPN no registra quién empieza cada periodo; se infiere, y los pocos tramos sin quinteto completo se descartan.

## Datos y licencia

Play-by-play y box scores de ESPN publicados por [sportsdataverse / hoopR-nba-data](https://github.com/sportsdataverse/hoopR-nba-data) bajo licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Este repositorio los transforma (tiros, alineaciones, métricas) y publica los resultados con la misma atribución.

José Nicolás Forero Urrego · [nicolasforero.pages.dev](https://nicolasforero.pages.dev)
