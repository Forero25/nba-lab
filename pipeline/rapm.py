"""RAPM: plus-minus ajustado y regularizado, ofensivo y defensivo, por 100 posesiones.

Cada tramo sin cambios da dos filas, una por cada equipo en ataque. La variable es lo que anotó
ese ataque por 100 posesiones; las columnas dicen qué cinco jugadores atacaban (+1) y qué cinco
defendían (+1, en otra columna). Una regresión ridge ponderada por posesiones reparte el resultado
entre los diez jugadores y encoge hacia cero a los que jugaron poco. Así se separa el aporte de
cada uno del de sus compañeros y rivales.

- Temporada anterior: ridge hacia cero, con la penalización elegida por validación cruzada por
  partidos.
- Temporada en curso: ridge hacia el RAPM de la temporada anterior (cero para los nuevos), para
  que pocas semanas de datos no produzcan valores extremos.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from pipeline.comun import CRUDO, DERIVADO, PUBLICADO, etiqueta, temporadas

ALFAS = [500, 1000, 2000, 3000, 5000, 8000, 12000]
MIN_POS = 0.5  # tramos con menos posesiones no aportan información


def diseno(tr: pd.DataFrame, jugadores: list[int]):
    """Matriz dispersa (ataque | defensa | local) y resultado por 100 posesiones."""
    idx = {p: i for i, p in enumerate(jugadores)}
    n = len(jugadores)
    filas, cols, vals, y, w, grupos = [], [], [], [], [], []
    r = 0
    for f in tr.itertuples(index=False):
        pos = (f.pos_local + f.pos_visita) / 2
        for ataque, defensa, pts, local in ((f.local_ids, f.visita_ids, f.pts_local, 1), (f.visita_ids, f.local_ids, f.pts_visita, 0)):
            for p in ataque:
                filas.append(r); cols.append(idx[p]); vals.append(1.0)
            for p in defensa:
                filas.append(r); cols.append(n + idx[p]); vals.append(1.0)
            filas.append(r); cols.append(2 * n); vals.append(float(local))
            y.append(100 * pts / pos); w.append(pos); grupos.append(f.partido)
            r += 1
    X = sparse.csr_matrix((vals, (filas, cols)), shape=(r, 2 * n + 1))
    return X, np.array(y), np.array(w), np.array(grupos)


def elegir_alfa(X, y, w, grupos) -> tuple[float, list[dict]]:
    curva = []
    for a in ALFAS:
        err, peso = 0.0, 0.0
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups=grupos):
            m = Ridge(alpha=a).fit(X[tr], y[tr], sample_weight=w[tr])
            err += float(np.sum(w[te] * (y[te] - m.predict(X[te])) ** 2)); peso += float(w[te].sum())
        curva.append({"alfa": a, "error": round(err / peso, 3)})
    mejor = min(curva, key=lambda c: c["error"])["alfa"]
    return mejor, curva


def ajustar(tr: pd.DataFrame, alfa: float | None = None, previo: pd.Series | None = None):
    tr = tr[tr["valido"] & ((tr.pos_local + tr.pos_visita) / 2 >= MIN_POS)]
    jugadores = sorted({p for col in ("local_ids", "visita_ids") for q in tr[col] for p in q})
    X, y, w, grupos = diseno(tr, jugadores)
    n = len(jugadores)
    curva = None
    if alfa is None:
        alfa, curva = elegir_alfa(X, y, w, grupos)
    # Prior: el RAPM de la temporada anterior (cero para quien no jugó). La ridge encoge hacia él.
    b0 = np.zeros(2 * n + 1)
    if previo is not None:
        pr = previo.reindex(jugadores).fillna(0)
        b0[:n] = pr["orapm"].to_numpy()
        b0[n:2 * n] = -pr["drapm"].to_numpy()
    m = Ridge(alpha=alfa).fit(X, y - X @ b0, sample_weight=w)
    coef = m.coef_ + b0
    pos_jugador = np.asarray(X[:, :n].T @ w).ravel()        # posesiones en ataque
    pos_def = np.asarray(X[:, n:2 * n].T @ w).ravel()       # posesiones en defensa
    res = pd.DataFrame({
        "jugador_id": jugadores,
        "orapm": coef[:n], "drapm": -coef[n:2 * n],
        "posesiones": (pos_jugador + pos_def) / 2,
    })
    res["rapm"] = res["orapm"] + res["drapm"]
    info = {"alfa": alfa, "curva": curva, "filas": int(X.shape[0]), "jugadores": n,
            "media_liga": round(float(m.intercept_), 2), "ventaja_local": round(float(coef[2 * n]), 2)}
    return res, info


def nombres(temporada: int) -> pd.DataFrame:
    b = pd.read_parquet(CRUDO / f"box_{temporada}.parquet", columns=["athlete_id", "athlete_display_name", "team_abbreviation", "game_date", "minutes", "season_type"])
    b = b[b["season_type"] == 2].sort_values("game_date")
    ult = b.groupby("athlete_id").agg(jugador=("athlete_display_name", "last"), equipo=("team_abbreviation", "last"),
                                      minutos=("minutes", "sum"), partidos=("minutes", lambda m: int((m > 0).sum())))
    ult = ult.reset_index().rename(columns={"athlete_id": "jugador_id"})
    ult["jugador_id"] = ult["jugador_id"].astype("int64")
    return ult


def main() -> None:
    previa, actual = temporadas()
    tramos = pd.read_parquet(DERIVADO / "tramos.parquet")
    salida, info = [], {}
    res_prev, i_prev = ajustar(tramos[tramos.temporada == previa])
    res_act, i_act = ajustar(tramos[tramos.temporada == actual], alfa=i_prev["alfa"], previo=res_prev.set_index("jugador_id"))
    for t, res, i in ((previa, res_prev, i_prev), (actual, res_act, i_act)):
        r = res.merge(nombres(t), on="jugador_id", how="left")
        r["temporada"] = t
        salida.append(r)
        info[etiqueta(t)] = i
        top = r[r.minutos >= (1000 if t == previa else 150)].nlargest(8, "rapm")[["jugador", "equipo", "orapm", "drapm", "rapm", "minutos"]]
        print(etiqueta(t), "alfa", i["alfa"], "ventaja local", i["ventaja_local"])
        print(top.round(2).to_string(index=False))
    pd.concat(salida, ignore_index=True).to_parquet(DERIVADO / "rapm.parquet", index=False)
    PUBLICADO.mkdir(exist_ok=True)
    (PUBLICADO / "rapm.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
