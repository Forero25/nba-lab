"""Gráficos de la app (plotly), con la paleta y el estilo del portafolio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TINTA, TENUE, LINEA, FONDO = "#1F2430", "#6B7280", "#ECE8E0", "#F6F4EF"
AZUL, AZUL_SUAVE, AZUL_FUERTE = "#7C93E8", "#DCE3F9", "#4F6BD8"
AMBAR, AMBAR_FUERTE, LAVANDA, MENTA, ROSA, ROSA_FUERTE = "#F5B482", "#E08A4B", "#B9A7E8", "#8CCFB8", "#EBA3B0", "#D9667B"
DIVERGENTE = [[0, ROSA_FUERTE], [0.5, "#F3EFE8"], [1, AZUL_FUERTE]]
FUENTE = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


def estilo(fig: go.Figure, alto: int = 420, leyenda: bool = True) -> go.Figure:
    fig.update_layout(
        height=alto, template="plotly_white", font=dict(family=FUENTE, color=TINTA, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
        margin=dict(l=10, r=10, t=34, b=10), showlegend=leyenda,
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#C9C3B8", activecolor=AZUL_FUERTE),
        legend=dict(orientation="h", x=0, y=-0.15, yanchor="top"),
        hoverlabel=dict(bgcolor="white", font=dict(family=FUENTE, color=TINTA)),
    )
    fig.update_xaxes(gridcolor=LINEA, zerolinecolor=LINEA)
    fig.update_yaxes(gridcolor=LINEA, zerolinecolor=LINEA)
    return fig


# ---- Cancha ------------------------------------------------------------------------------------
# Coordenadas de ESPN en pies: x de 0 a 50, y desde la línea de fondo; el aro está en (25, 1).
ARO = (25.0, 1.0)
FONDO_Y = -4.25


def _arco(cx, cy, r, a0, a1, n=80):
    t = np.linspace(np.radians(a0), np.radians(a1), n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def cancha(fig: go.Figure, color: str = "#C9C3B8") -> go.Figure:
    linea = dict(color=color, width=1.3)
    formas = [
        dict(type="rect", x0=0, x1=50, y0=FONDO_Y, y1=42.75, line=linea),
        dict(type="rect", x0=17, x1=33, y0=FONDO_Y, y1=14.75, line=linea),
        dict(type="line", x0=22, x1=28, y0=-3, y1=-3, line=linea),
        dict(type="circle", x0=ARO[0] - 0.75, x1=ARO[0] + 0.75, y0=ARO[1] - 0.75, y1=ARO[1] + 0.75, line=linea),
        dict(type="line", x0=3, x1=3, y0=FONDO_Y, y1=9.95, line=linea),
        dict(type="line", x0=47, x1=47, y0=FONDO_Y, y1=9.95, line=linea),
    ]
    for f in formas:
        fig.add_shape(**f, layer="below")
    for (cx, cy, r, a0, a1, dash) in [(25, 14.75, 6, 0, 180, None), (25, 14.75, 6, 180, 360, "dot"),
                                      (ARO[0], ARO[1], 4, 0, 180, None), (ARO[0], ARO[1], 23.75, 22.2, 157.8, None),
                                      (25, 42.75, 6, 180, 360, None)]:
        x, y = _arco(cx, cy, r, a0, a1)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=1.3, dash=dash), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(range=[-1, 51], visible=False, fixedrange=True)
    fig.update_yaxes(range=[FONDO_Y - 1, 36], visible=False, scaleanchor="x", scaleratio=1, fixedrange=True)
    return fig


def mapa_tiros(t: pd.DataFrame, alto: int = 470) -> go.Figure:
    fig = go.Figure()
    cancha(fig)
    for anot, nombre, color, simbolo in ((0, "Fallado", ROSA_FUERTE, "x-thin"), (1, "Anotado", AZUL_FUERTE, "circle")):
        s = t[t["anotado"] == anot]
        fig.add_trace(go.Scatter(
            x=s["x"], y=s["y"].clip(upper=35), mode="markers", name=nombre,
            marker=dict(color=color, size=6 if anot else 6, symbol=simbolo, opacity=0.55 if anot else 0.6,
                        line=dict(width=1.3 if not anot else 0, color=color)),
            customdata=np.stack([s["tipo_tiro"], s["distancia"].round(0), s["xfg"], s["rival"], s["fecha"]], axis=1),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]} pies · xFG %{customdata[2]:.0%}<br>vs %{customdata[3]} · %{customdata[4]}<extra>" + nombre + "</extra>",
        ))
    return estilo(fig, alto)


def calor_liga(t: pd.DataFrame, valor: str = "xfg", alto: int = 470) -> go.Figure:
    """Probabilidad media de anotar según la ubicación, en celdas de 2 × 2 pies."""
    s = t[t["y"] <= 35].copy()
    s["cx"] = (s["x"] // 2) * 2 + 1
    s["cy"] = (s["y"] // 2) * 2 + 1
    g = s.groupby(["cx", "cy"]).agg(v=(valor, "mean"), n=(valor, "size")).reset_index()
    g = g[g["n"] >= 30]
    fig = go.Figure()
    cancha(fig, color="#9C968C")
    fig.add_trace(go.Scatter(
        x=g["cx"], y=g["cy"], mode="markers", showlegend=False,
        marker=dict(symbol="square", size=11, color=g["v"], colorscale=[[0, "#F3EFE8"], [0.5, AZUL], [1, "#2A2F45"]],
                    cmin=0.3, cmax=0.7, colorbar=dict(title="xFG", tickformat=".0%", thickness=10, len=0.6)),
        customdata=np.stack([g["n"]], axis=1),
        hovertemplate="xFG %{marker.color:.1%}<br>%{customdata[0]:,} tiros<extra></extra>"))
    return estilo(fig, alto, leyenda=False)


def barras_percentiles(filas: list[tuple[str, float, str]], alto: int = 430) -> go.Figure:
    """filas: (etiqueta, percentil 0-1, valor formateado)."""
    filas = [f for f in filas if f[1] == f[1]][::-1]
    pct = [f[1] for f in filas]
    colores = [AZUL_FUERTE if p >= 0.8 else AZUL if p >= 0.6 else "#CBD2DC" if p >= 0.4 else ROSA if p >= 0.2 else ROSA_FUERTE for p in pct]
    fig = go.Figure(go.Bar(
        x=[100 * p for p in pct], y=[f[0] for f in filas], orientation="h", marker_color=colores,
        text=[f"{f[2]}  ·  {round(100 * f[1])}" for f in filas], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: percentil %{x:.0f}<extra></extra>"))
    fig.add_vline(x=50, line=dict(color=TENUE, dash="dot", width=1))
    fig.update_xaxes(range=[0, 150], tickvals=[0, 25, 50, 75, 100], title="Percentil entre jugadores calificados")
    return estilo(fig, alto, leyenda=False)


def dispersion(df: pd.DataFrame, x: str, y: str, tx: str, ty: str, color: str, etiquetas: pd.Series,
               tamano: pd.Series | None = None, resaltar: set | None = None, alto: int = 520,
               formato_x: str = ".2f", formato_y: str = ".2f", cuadrantes: str | None = "mediana") -> go.Figure:
    """Dispersión con cuadrantes en la mediana o en cero, tamaño opcional y nombres resaltados."""
    fig = go.Figure()
    if cuadrantes:
        cx, cy = (0, 0) if cuadrantes == "cero" else (df[x].median(), df[y].median())
        fig.add_hline(y=cy, line=dict(color="#D8D2C6", width=1, dash="dot"))
        fig.add_vline(x=cx, line=dict(color="#D8D2C6", width=1, dash="dot"))
    t = tamano if tamano is not None else pd.Series(8, index=df.index)
    t = 6 + 14 * (t - t.min()) / max(t.max() - t.min(), 1e-9)
    fig.add_trace(go.Scatter(
        x=df[x], y=df[y], mode="markers", showlegend=False,
        marker=dict(size=t, color=df[color], colorscale=DIVERGENTE, cmid=0, opacity=0.85, line=dict(width=0.6, color="white"),
                    colorbar=dict(thickness=10, len=0.6, title="")),
        text=etiquetas, hovertemplate="<b>%{text}</b><br>" + tx + ": %{x:" + formato_x + "}<br>" + ty + ": %{y:" + formato_y + "}<extra></extra>"))
    if resaltar:
        r = df[etiquetas.isin(resaltar)]
        fig.add_trace(go.Scatter(x=r[x], y=r[y], mode="text", text=etiquetas[r.index].str.split(" · ").str[0],
                                 textposition="top center", textfont=dict(size=11, color=TINTA), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title=tx)
    fig.update_yaxes(title=ty)
    return estilo(fig, alto, leyenda=False)


def vacio(mensaje: str, alto: int = 220) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=mensaje, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(color=TENUE, size=13))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return estilo(fig, alto, leyenda=False)
