"""NBA Lab: métricas avanzadas de la NBA en Shiny for Python.

Puntos esperados por tiro (modelo propio), RAPM ofensivo y defensivo, perfiles avanzados y los
cuatro factores de cada equipo. Datos: play-by-play y box scores de ESPN vía sportsdataverse
(CC BY 4.0), procesados cada madrugada por el pipeline de este repositorio.
José Nicolás Forero Urrego · https://nicolasforero.pages.dev
"""
from __future__ import annotations

import pandas as pd
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_plotly

from laboratorio import graficos as G
from laboratorio.datos import datos

D0 = datos()
TEMPORADAS = {str(k): v for k, v in D0.resumen["temporadas"].items()}
ACTUAL = str(D0.resumen["actual"])


# ---- Formato ------------------------------------------------------------------------------------
def num(x, d=0):
    if x is None or x != x:
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d=1):
    return "–" if x is None or x != x else num(100 * x, d) + " %"


def signo(x, d=1):
    return "–" if x is None or x != x else ("+" if x > 0 else "") + num(x, d)


def etiqueta_jugador(df: pd.DataFrame) -> pd.Series:
    return df["jugador"] + " · " + df["equipo"]


# ---- Interfaz -----------------------------------------------------------------------------------
CSS = """
:root { --bs-body-bg: #F6F4EF; --bs-body-color: #1F2430; --bs-primary: #4F6BD8; --bs-border-color: #ECE8E0;
        --bs-body-font-family: Inter, system-ui, -apple-system, 'Segoe UI', sans-serif; }
body { background: #F6F4EF; }
.navbar { background: #F6F4EF !important; border-bottom: 1px solid #ECE8E0; }
.navbar-brand { font-family: Georgia, serif; font-size: 1.35rem; }
.card { border: 1px solid #ECE8E0; box-shadow: none; border-radius: 14px; }
.card-header { background: transparent; font-weight: 600; border-bottom: 1px solid #ECE8E0; }
.bslib-value-box { border: 1px solid #ECE8E0 !important; border-radius: 14px; }
.bslib-value-box .value-box-title { color: #6B7280; font-size: .85rem; }
.bslib-value-box .value-box-value { font-family: Georgia, serif; font-size: 2rem; }
.lead { font-size: 1.05rem; max-width: 62rem; color: #374151; }
.nota { color: #6B7280; font-size: .85rem; }
.ficha h2 { font-family: Georgia, serif; margin: 0; }
.ficha .meta { color: #6B7280; font-family: ui-monospace, 'JetBrains Mono', monospace; font-size: .85rem; }
table.tabla { width: 100%; font-size: .9rem; }
table.tabla td, table.tabla th { padding: .38rem .5rem; border-bottom: 1px solid #ECE8E0; }
table.tabla th { color: #6B7280; font-weight: 600; font-size: .8rem; }
table.tabla td.n, table.tabla th.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pos { color: #4F6BD8; font-weight: 600; } .neg { color: #D9667B; font-weight: 600; }
footer.pie { color: #6B7280; font-size: .8rem; margin: 1.5rem 0 1rem; }
"""

pie = ui.tags.footer(
    {"class": "pie"},
    "Datos: ESPN vía ", ui.a("sportsdataverse", href="https://github.com/sportsdataverse/hoopR-nba-data"), " (CC BY 4.0). ",
    "Código: ", ui.a("github.com/Forero25/nba-lab", href="https://github.com/Forero25/nba-lab"), " · ",
    ui.a("José Nicolás Forero Urrego", href="https://nicolasforero.pages.dev"),
)


def tarjeta(titulo, *contenido, **kw):
    return ui.card(ui.card_header(titulo), *contenido, **kw)


app_ui = ui.page_navbar(
    ui.nav_panel(
        "Liga",
        ui.p({"class": "lead mt-3"},
             "Métricas avanzadas de la NBA calculadas desde el play-by-play: cuánto aporta cada jugador a su equipo "
             "por 100 posesiones (RAPM), qué tan buenos son sus tiros y cuánto mejor los convierte que un jugador promedio "
             "(puntos esperados), y los cuatro factores de cada equipo."),
        ui.output_ui("cajas_liga"),
        ui.layout_columns(
            tarjeta("Más impacto por 100 posesiones (RAPM)", ui.output_ui("top_rapm")),
            tarjeta("Mejor conversión sobre lo esperado", ui.output_ui("top_definicion")),
            col_widths=(6, 6)),
        tarjeta("Ataque y defensa de cada jugador", output_widget("g_liga_rapm"),
                ui.p({"class": "nota"}, "RAPM ofensivo contra defensivo. Arriba a la derecha, los que ayudan en los dos lados. "
                                        "Tamaño: posesiones jugadas. Color: RAPM total.")),
        pie,
    ),
    ui.nav_panel(
        "Jugador",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_selectize("jugador", "Jugador", choices=[], options={"placeholder": "Escribe un nombre"}),
                ui.input_checkbox("solo_calificados", "Solo jugadores con minutos suficientes", value=True),
                ui.output_ui("similares"),
                width=300, open="desktop",
            ),
            ui.output_ui("ficha"),
            ui.output_ui("cajas_jugador"),
            ui.layout_columns(
                tarjeta("Percentiles", output_widget("g_percentiles")),
                tarjeta("Mapa de tiros", output_widget("g_mapa")),
                col_widths=(6, 6)),
            tarjeta("Por zona: él contra la liga", ui.output_ui("zonas_jugador")),
        ),
        pie,
    ),
    ui.nav_panel(
        "Tiro",
        ui.p({"class": "lead mt-3"},
             "Cada tiro de campo tiene una probabilidad de entrar según dónde, cómo y cuándo se lanza. "
             "Multiplicada por su valor da los puntos esperados (xPTS). La calidad de tiro es cuántos puntos "
             "esperados genera un jugador por tiro; la conversión, cuántos puntos anota de más o de menos frente a eso."),
        ui.layout_columns(
            tarjeta("Calidad de tiro contra conversión", output_widget("g_tiro"),
                    ui.p({"class": "nota"}, "Cada punto es un jugador calificado; tamaño según sus tiros. "
                                            "Arriba: convierte por encima de lo esperado. A la derecha: elige tiros más valiosos.")),
            tarjeta("Dónde entra el balón en la NBA", output_widget("g_calor"),
                    ui.p({"class": "nota"}, "Probabilidad media de anotar que asigna el modelo, en celdas de 2 × 2 pies.")),
            col_widths=(7, 5)),
        tarjeta("Tiros por zona en la liga", ui.output_ui("zonas_liga")),
        tarjeta("Tabla de tiradores", ui.output_data_frame("tabla_tiro")),
        pie,
    ),
    ui.nav_panel(
        "Impacto",
        ui.p({"class": "lead mt-3"},
             "El RAPM reparte el resultado de cada tramo de partido entre los diez jugadores en cancha y separa el aporte "
             "de cada uno del de sus compañeros y rivales. Se expresa en puntos por 100 posesiones frente a un jugador promedio: "
             "+3 quiere decir que, con él en cancha, su equipo gana 3 puntos más cada 100 posesiones."),
        ui.layout_columns(
            ui.input_select("equipo_impacto", "Equipo", choices=[]),
            ui.input_slider("min_pos", "Posesiones mínimas", min=0, max=5000, value=1500, step=100),
            col_widths=(4, 8)),
        tarjeta("RAPM ofensivo y defensivo", output_widget("g_impacto")),
        tarjeta("Tabla de impacto", ui.output_data_frame("tabla_impacto")),
        pie,
    ),
    ui.nav_panel(
        "Equipos",
        ui.layout_columns(
            tarjeta("Rating ofensivo y defensivo", output_widget("g_ratings"),
                    ui.p({"class": "nota"}, "Puntos por 100 posesiones. El eje defensivo está invertido: arriba, las mejores defensas.")),
            tarjeta("Calidad de tiro generada y permitida", output_widget("g_calidad_equipos"),
                    ui.p({"class": "nota"}, "Puntos esperados por tiro que crea cada equipo y los que le concede al rival.")),
            col_widths=(6, 6)),
        tarjeta("Los cuatro factores", ui.output_data_frame("tabla_equipos"),
                ui.p({"class": "nota"}, "Dean Oliver: tiro (eFG%), pérdidas (TOV%), rebote ofensivo (OREB%) y tiros libres (FT/FGA), en ataque y en defensa.")),
        pie,
    ),
    ui.nav_panel("Método", ui.output_ui("metodo"), pie),
    ui.nav_spacer(),
    ui.nav_control(ui.input_radio_buttons("temporada", None, choices=TEMPORADAS, selected=ACTUAL, inline=True)),
    title="NBA Lab",
    header=ui.tags.head(ui.tags.style(CSS), ui.tags.title("NBA Lab · métricas avanzadas")),
    fillable=False,
    id="pagina",
)


# ---- Servidor -----------------------------------------------------------------------------------
def server(input, output, session):
    D = datos()

    @reactive.calc
    def temporada() -> int:
        return int(input.temporada())

    @reactive.calc
    def jug() -> pd.DataFrame:
        return D.jugadores[D.jugadores["temporada"] == temporada()].copy()

    @reactive.calc
    def calif() -> pd.DataFrame:
        j = jug()
        return j[j["calificado"]]

    @reactive.calc
    def tiros() -> pd.DataFrame:
        t = D.tiros
        return t[(t["temporada"] == temporada()) & (t["fase"] == "Regular")]

    @reactive.calc
    def eqs() -> pd.DataFrame:
        return D.equipos[D.equipos["temporada"] == temporada()].copy()

    # Selectores que dependen de la temporada.
    @reactive.effect
    def _jugadores():
        j = jug()
        if input.solo_calificados():
            j = j[j["calificado"]]
        j = j.sort_values("min", ascending=False)
        opciones = dict(zip(j["jugador_id"].astype(str), etiqueta_jugador(j)))
        actual = input.jugador()
        sel = actual if actual in opciones else (str(calif().nlargest(1, "rapm")["jugador_id"].iloc[0]) if len(calif()) else None)
        ui.update_selectize("jugador", choices=opciones, selected=sel)

    @reactive.effect
    def _equipos():
        e = sorted(eqs()["equipo"].unique())
        ui.update_select("equipo_impacto", choices={"": "Todos", **{x: x for x in e}}, selected="")
        tope = int(jug()["posesiones"].max() or 1000)
        ui.update_slider("min_pos", max=max(1000, int(round(tope, -2))), value=min(1500, int(tope * 0.25)))

    # ---- Liga ----
    @render.ui
    def cajas_liga():
        r = D.resumen
        et = TEMPORADAS[str(temporada())]
        t = tiros()
        caja = lambda titulo, valor, nota: ui.value_box(titulo, valor, ui.p({"class": "nota m-0"}, nota))
        return ui.layout_columns(
            caja("Partidos", num(r["partidos"][et]), f"temporada {et}"),
            caja("Puntos por tiro de campo", num(t["puntos"].mean(), 3), f"{num(len(t))} tiros en temporada regular"),
            caja("Jugadores calificados", num(r["calificados"][et]), f"al menos {num(r['minimo_minutos'][et])} minutos"),
            caja("Último partido", r["ultimo_partido"] if str(temporada()) == ACTUAL else "temporada cerrada", "se actualiza cada madrugada"),
            col_widths=(3, 3, 3, 3))

    def tabla_html(df, cols):
        cab = ui.tags.tr(*[ui.tags.th({"class": "n"} if n else {}, t) for t, _, n in cols])
        filas = [ui.tags.tr(*[ui.tags.td({"class": "n"} if n else {}, f(r)) for _, f, n in cols]) for _, r in df.iterrows()]
        return ui.tags.table({"class": "tabla"}, ui.tags.thead(cab), ui.tags.tbody(*filas))

    def clase(x):
        return ui.tags.span({"class": "pos" if x > 0 else "neg"}, signo(x))

    @render.ui
    def top_rapm():
        c = calif().nlargest(10, "rapm")
        return tabla_html(c, [("Jugador", lambda r: f"{r.jugador} · {r.equipo}", False), ("Ataque", lambda r: clase(r.orapm), True),
                              ("Defensa", lambda r: clase(r.drapm), True), ("RAPM", lambda r: ui.tags.b(signo(r.rapm)), True)])

    @render.ui
    def top_definicion():
        c = calif()
        c = c[c["tiros"] >= c["tiros"].quantile(0.4)].nlargest(10, "anotacion_sobre_esperado")
        return tabla_html(c, [("Jugador", lambda r: f"{r.jugador} · {r.equipo}", False), ("Tiros", lambda r: num(r.tiros), True),
                              ("xPTS/tiro", lambda r: num(r.xpts_tiro, 2), True), ("PTS/tiro", lambda r: num(r.pts_tiro, 2), True),
                              ("Sobre lo esperado", lambda r: ui.tags.b(signo(r.anotacion_sobre_esperado)), True)])

    @render_plotly
    def g_liga_rapm():
        c = calif().dropna(subset=["orapm", "drapm"])
        top = set(etiqueta_jugador(c.nlargest(8, "rapm")))
        return G.dispersion(c, "orapm", "drapm", "RAPM ofensivo", "RAPM defensivo", "rapm", etiqueta_jugador(c),
                            tamano=c["posesiones"], resaltar=top, cuadrantes="cero", alto=540)

    # ---- Jugador ----
    @reactive.calc
    def fila():
        j = jug()
        sel = input.jugador()
        if not sel or int(sel) not in set(j["jugador_id"]):
            return None
        return j[j["jugador_id"] == int(sel)].iloc[0]

    @render.ui
    def ficha():
        r = fila()
        if r is None:
            return ui.p("Elige un jugador.")
        aviso = "" if r["calificado"] else " · pocos minutos: sin percentiles"
        return ui.div({"class": "ficha mb-3"}, ui.h2(r["jugador"]),
                      ui.div({"class": "meta"}, f"{r['equipo']} · {r['posicion']} · {num(r['partidos'])} partidos · "
                                                f"{num(r['min_partido'], 1)} min por partido · {TEMPORADAS[str(temporada())]}{aviso}"))

    @render.ui
    def cajas_jugador():
        r = fila()
        if r is None:
            return None
        caja = lambda titulo, valor, nota: ui.value_box(titulo, valor, ui.p({"class": "nota m-0"}, nota))
        return ui.layout_columns(
            caja("RAPM", signo(r["rapm"]), f"ataque {signo(r['orapm'])} · defensa {signo(r['drapm'])}"),
            caja("Tiro verdadero (TS%)", pct(r["ts"]), f"{num(r['pts_36'], 1)} puntos por 36 minutos"),
            caja("Uso", pct(r["usg"]), f"{pct(r['ast_pct'])} de asistencias"),
            caja("Conversión sobre lo esperado", signo(r["anotacion_sobre_esperado"]),
                 f"puntos cada 100 tiros · calidad {num(r['xpts_tiro'], 2)} xPTS/tiro"),
            col_widths=(3, 3, 3, 3))

    @render_plotly
    def g_percentiles():
        r = fila()
        if r is None or not r["calificado"]:
            return G.vacio("Este jugador no tiene minutos suficientes para compararlo con la liga.")
        fmt = {"rapm": signo, "orapm": signo, "drapm": signo, "pts_36": lambda v: num(v, 1), "anotacion_sobre_esperado": signo,
               "xpts_tiro": lambda v: num(v, 2)}
        filas = [(nombre, r.get(f"pct_{c}"), fmt.get(c, pct)(r[c])) for c, nombre in D.resumen["percentiles"].items()]
        return G.barras_percentiles(filas)

    @render_plotly
    def g_mapa():
        r = fila()
        t = tiros()
        t = t[t["jugador_id"] == (int(r["jugador_id"]) if r is not None else -1)]
        return G.mapa_tiros(t)

    @render.ui
    def zonas_jugador():
        r = fila()
        if r is None:
            return None
        t = tiros()
        liga = t.groupby("zona").agg(fg_liga=("anotado", "mean"), pts_liga=("puntos", "mean"))
        p = t[t["jugador_id"] == int(r["jugador_id"])].groupby("zona").agg(
            tiros=("anotado", "size"), fg=("anotado", "mean"), xfg=("xfg", "mean"), pts=("puntos", "sum"), xpts=("xpts", "sum"))
        p = p.join(liga)
        p["parte"] = p["tiros"] / p["tiros"].sum()
        p["sobre"] = 100 * (p["pts"] - p["xpts"]) / p["tiros"]
        orden = ["Zona restringida", "Pintura", "Media distancia", "Triple de esquina", "Triple frontal"]
        p = p.reindex([o for o in orden if o in p.index]).reset_index()
        return tabla_html(p, [("Zona", lambda x: x.zona, False), ("Tiros", lambda x: num(x.tiros), True),
                              ("De sus tiros", lambda x: pct(x.parte, 0), True), ("Acierto", lambda x: pct(x.fg), True),
                              ("Liga", lambda x: pct(x.fg_liga), True), ("Esperado (xFG)", lambda x: pct(x.xfg), True),
                              ("Sobre lo esperado, por 100 tiros", lambda x: clase(x.sobre), True)])

    @render.ui
    def similares():
        r = fila()
        if r is None or not r["similares"]:
            return None
        items = [ui.tags.li(f"{s['jugador']} · {s['equipo']} ({TEMPORADAS.get(str(s['temporada']), s['temporada'])})") for s in r["similares"]]
        return ui.div(ui.h6({"class": "mt-3"}, "Perfil estadístico parecido"), ui.tags.ol({"class": "small ps-3"}, *items),
                      ui.p({"class": "nota"}, "Uso, creación, rebote, defensa, pérdidas, tipo de tiro y eficiencia, en ambas temporadas."))

    # ---- Tiro ----
    @render_plotly
    def g_tiro():
        c = calif().dropna(subset=["xpts_tiro", "anotacion_sobre_esperado"])
        c = c[c["tiros"] >= c["tiros"].quantile(0.25)]
        extremos = set(etiqueta_jugador(pd.concat([c.nlargest(6, "anotacion_sobre_esperado"), c.nlargest(4, "xpts_tiro"),
                                                   c.nsmallest(3, "anotacion_sobre_esperado")])))
        return G.dispersion(c, "xpts_tiro", "anotacion_sobre_esperado", "Calidad de tiro (xPTS por tiro)",
                            "Puntos sobre lo esperado cada 100 tiros", "anotacion_sobre_esperado", etiqueta_jugador(c),
                            tamano=c["tiros"], resaltar=extremos, alto=520, formato_y="+.1f")

    @render_plotly
    def g_calor():
        return G.calor_liga(tiros())

    @render.ui
    def zonas_liga():
        t = tiros()
        z = t.groupby("zona").agg(tiros=("anotado", "size"), fg=("anotado", "mean"), pts=("puntos", "mean"), xfg=("xfg", "mean"))
        z["parte"] = z["tiros"] / z["tiros"].sum()
        orden = ["Zona restringida", "Pintura", "Media distancia", "Triple de esquina", "Triple frontal"]
        z = z.reindex([o for o in orden if o in z.index]).reset_index()
        return tabla_html(z, [("Zona", lambda x: x.zona, False), ("Tiros", lambda x: num(x.tiros), True),
                              ("Parte del total", lambda x: pct(x.parte), True), ("Acierto", lambda x: pct(x.fg), True),
                              ("Puntos por tiro", lambda x: num(x.pts, 2), True), ("Esperado (xFG)", lambda x: pct(x.xfg), True)])

    @render.data_frame
    def tabla_tiro():
        c = calif().dropna(subset=["xpts_tiro"]).sort_values("anotacion_sobre_esperado", ascending=False)
        t = pd.DataFrame({"Jugador": c["jugador"], "Equipo": c["equipo"], "Tiros": c["tiros"].astype(int),
                          "Distancia media (pies)": c["dist_media"].round(1), "xPTS por tiro": c["xpts_tiro"].round(3),
                          "PTS por tiro": c["pts_tiro"].round(3), "Sobre lo esperado (por 100)": c["anotacion_sobre_esperado"].round(1),
                          "TS%": (100 * c["ts"]).round(1)})
        return render.DataGrid(t, height="420px", width="100%", filters=False)

    # ---- Impacto ----
    @reactive.calc
    def impacto():
        j = jug().dropna(subset=["rapm"])
        j = j[j["posesiones"] >= input.min_pos()]
        if input.equipo_impacto():
            j = j[j["equipo"] == input.equipo_impacto()]
        return j

    @render_plotly
    def g_impacto():
        j = impacto()
        top = set(etiqueta_jugador(pd.concat([j.nlargest(7, "rapm"), j.nlargest(2, "drapm"), j.nlargest(2, "orapm")]))) if len(j) else set()
        return G.dispersion(j, "orapm", "drapm", "RAPM ofensivo", "RAPM defensivo", "rapm", etiqueta_jugador(j),
                            tamano=j["posesiones"], resaltar=top, cuadrantes="cero", alto=560)

    @render.data_frame
    def tabla_impacto():
        j = impacto().sort_values("rapm", ascending=False)
        t = pd.DataFrame({"Jugador": j["jugador"], "Equipo": j["equipo"], "RAPM": j["rapm"].round(2), "Ataque": j["orapm"].round(2),
                          "Defensa": j["drapm"].round(2), "Posesiones": j["posesiones"].round(0).astype(int),
                          "Minutos": j["min"].round(0).astype(int)})
        return render.DataGrid(t, height="420px", width="100%")

    # ---- Equipos ----
    @render_plotly
    def g_ratings():
        e = eqs()
        fig = G.dispersion(e, "ortg", "drtg", "Rating ofensivo", "Rating defensivo", "net", e["equipo"] + " · " + e["nombre"],
                           resaltar=set(e["equipo"] + " · " + e["nombre"]), alto=520, formato_x=".1f", formato_y=".1f")
        fig.update_yaxes(autorange="reversed")
        return fig

    @render_plotly
    def g_calidad_equipos():
        e = eqs()
        fig = G.dispersion(e, "xpts_tiro", "opp_xpts_tiro", "xPTS por tiro generados", "xPTS por tiro permitidos",
                           "net", e["equipo"] + " · " + e["nombre"], resaltar=set(e["equipo"] + " · " + e["nombre"]),
                           alto=520, formato_x=".3f", formato_y=".3f")
        fig.update_yaxes(autorange="reversed")
        return fig

    @render.data_frame
    def tabla_equipos():
        e = eqs().sort_values("net", ascending=False)
        t = pd.DataFrame({
            "Equipo": e["nombre"], "G-P": e["ganados"].astype(int).astype(str) + "-" + (e["partidos"] - e["ganados"]).astype(int).astype(str),
            "Neto": e["net"].round(1), "Ataque": e["ortg"].round(1), "Defensa": e["drtg"].round(1), "Ritmo": e["ritmo"].round(1),
            "eFG%": (100 * e["efg"]).round(1), "TOV%": (100 * e["tov_pct"]).round(1), "OREB%": (100 * e["oreb_pct"]).round(1),
            "FT/FGA": e["ft_rate"].round(3), "eFG% rival": (100 * e["opp_efg"]).round(1), "TOV% rival": (100 * e["opp_tov_pct"]).round(1),
            "DREB%": (100 * e["dreb_pct"]).round(1), "FT/FGA rival": e["opp_ft_rate"].round(3)})
        return render.DataGrid(t, height="560px", width="100%")

    # ---- Método ----
    @render.ui
    def metodo():
        m, rp = D.modelo, D.rapm
        mp = m["metricas_prueba"]
        nombres = {"tasa_base": "Acierto medio de la liga (2 o 3 puntos)", "solo_ubicacion": "Solo distancia y si es triple",
                   "xpts": "Modelo completo (xPTS)"}
        filas = [ui.tags.tr(ui.tags.td(nombres[k]), ui.tags.td({"class": "n"}, num(v["log_loss"], 4)),
                            ui.tags.td({"class": "n"}, num(v["brier"], 4)), ui.tags.td({"class": "n"}, num(v["auc"], 3))) for k, v in mp.items()]
        imp = [ui.tags.li(f"{i['variable']}: {num(i['aporte'], 4)}") for i in m["importancia"][:6]]
        c = m["xpts_menos_ubicacion"]
        prev = list(rp.keys())[0]
        return ui.div(
            {"class": "lead mt-3"},
            ui.h4("Puntos esperados por tiro (xPTS)"),
            ui.p(f"Un gradient boosting estima la probabilidad de que cada tiro de campo entre. Usa solo lo que se sabe al lanzar: "
                 f"distancia y ángulo al aro, si es triple, el tipo de tiro que registra ESPN ({m['tipos_de_tiro']} categorías: tras bote, "
                 f"en carrera, bandeja, mate, flotadora...), los segundos desde que el equipo recuperó el balón, si viene de un rebote "
                 f"ofensivo, el marcador, el periodo y el tiempo restante. Quedan fuera la asistencia, el tapón y la falta, que se "
                 f"conocen después."),
            ui.p(f"Prueba honesta: entrenado con {m['entrenamiento']} ({num(m['tiros_entrenamiento'])} tiros) y evaluado en "
                 f"{m['prueba']} ({num(m['tiros_prueba'])} tiros de {num(m['partidos_prueba'])} partidos), que no vio."),
            ui.tags.table({"class": "tabla mb-3", "style": "max-width: 46rem"},
                          ui.tags.thead(ui.tags.tr(ui.tags.th("Modelo"), ui.tags.th({"class": "n"}, "Log loss"),
                                                   ui.tags.th({"class": "n"}, "Brier"), ui.tags.th({"class": "n"}, "AUC"))),
                          ui.tags.tbody(*filas)),
            ui.p(f"El modelo completo mejora el log loss frente a usar solo la ubicación en {num(-c['diferencia'], 4)} "
                 f"(intervalo del 95 % por remuestreo de partidos: {num(-c['ic95'][1], 4)} a {num(-c['ic95'][0], 4)}). "
                 f"Lo que más pesa, medido por cuánto empeora el modelo al desordenar cada variable:"),
            ui.tags.ul(*imp),
            ui.p("Para las tablas de jugadores, cada partido lo predice un modelo entrenado sin ese partido (validación cruzada "
                 "en 5 grupos de partidos). La conversión sobre lo esperado es (puntos anotados − xPTS) por cada 100 tiros: "
                 "mezcla habilidad de tiro, defensa rival y azar, y se estabiliza con cientos de tiros."),
            ui.h4("RAPM"),
            ui.p("Los cambios del play-by-play permiten saber quién estaba en cancha en cada jugada. ESPN no registra quién empieza "
                 "cada periodo: se infiere de quién aparece en una jugada antes de entrar por un cambio. Así se reconstruyó más del 99,8 % "
                 "de las posesiones, y el autor de cada tiro figura en el quinteto reconstruido en más del 99,9 % de los casos."),
            ui.p(f"Cada tramo sin cambios aporta dos filas: lo que anotó cada ataque por 100 posesiones, con los cinco atacantes y "
                 f"los cinco defensores como variables. Una regresión ridge ponderada por posesiones estima el aporte de cada jugador "
                 f"en ataque y en defensa, y encoge hacia cero a quien jugó poco. La penalización se eligió por validación cruzada por "
                 f"partidos ({num(rp[prev]['alfa'])}). La ventaja de jugar en casa, estimada en el mismo modelo, es de "
                 f"{num(rp[prev]['ventaja_local'], 1)} puntos por 100 posesiones."),
            ui.p("En la temporada en curso, la ridge encoge hacia el RAPM de la temporada anterior en lugar de hacia cero: pocas "
                 "semanas de datos no alcanzan para estimar a 500 jugadores, y lo de la temporada pasada es la mejor información previa."),
            ui.h4("Perfil y equipos"),
            ui.p("Las tasas (uso, asistencias, rebotes, robos, tapones, pérdidas) siguen las definiciones de Basketball-Reference, "
                 "con los totales del equipo y del rival en los partidos de cada jugador. Las posesiones se estiman como "
                 "FGA + 0,44 × FTA − OREB + TOV. Los percentiles comparan contra jugadores con 1.000 minutos en una temporada completa, "
                 "o la parte proporcional en la temporada en curso. Los similares buscan el estilo estadístico más parecido en ambas temporadas."),
            ui.h4("Lo que no hace"),
            ui.tags.ul(
                ui.tags.li("No usa datos de tracking: no sabe dónde estaba el defensor más cercano, que es lo que más explica un tiro."),
                ui.tags.li("El RAPM es ruidoso, sobre todo con pocas posesiones o en jugadores que siempre comparten cancha."),
                ui.tags.li("Solo temporada regular para el RAPM, los perfiles y los equipos."),
            ),
        )


app = App(app_ui, server)
