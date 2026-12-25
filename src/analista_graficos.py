"""Gráficos Plotly de la app del analista (sin Streamlit, para poder probarlos).

Cada función recibe el payload de un activo-día (ver ``src/analista_vista.py``) y devuelve una figura, o
``None`` cuando la rama no tiene datos para dibujar: la app muestra entonces "sin cobertura" en vez del gráfico.

Las unidades se convierten SOLO para dibujar: precios en USD, retornos y volatilidades en %. Ningún valor
del grafo se modifica.
"""
from __future__ import annotations

import plotly.graph_objects as go

from src.analista_vista import (HORIZONTES_VOL, NOMBRE_CORTO, benchmark_de, campeon, pct, pct_dec,
                                retorno_ref_pct, usd)

# Paleta apta para daltonismo (Okabe-Ito). El significado nunca depende solo del color:
# cada serie tiene además símbolo distinto, leyenda y etiqueta de texto.
AZUL, NARANJA, VERDE, BERMELLON, GRIS, CELESTE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#888888", "#56B4E9"
_ALTO = 260


def _layout(fig: go.Figure, titulo_x: str, alto: int = _ALTO) -> go.Figure:
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=30, b=10), xaxis_title=titulo_x,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="closest")
    return fig


def fig_ml(dia: dict) -> go.Figure | None:
    """Banda q05–q95 del campeón de ML con cierre previo, pronóstico, cierre real y random walk."""
    reg = campeon(dia, "ml")
    if reg is None or reg["f"].get("lower") is None:
        return None
    f = reg["f"]
    real = (dia.get("day") or {}).get("close") if f.get("is_evaluated") else None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[f["lower"], f["upper"]], y=["ML h=1"] * 2, mode="lines",
                             line=dict(color=CELESTE, width=18), name="banda q05–q95",
                             hovertemplate="%{x:.2f} USD<extra>banda</extra>"))
    # Etiquetas alternadas arriba/abajo: el cierre previo y el pronóstico suelen estar muy cerca.
    puntos = [("cierre previo", f.get("close_t"), "circle-open", GRIS, "bottom center"),
              ("pronóstico", f.get("value"), "diamond", AZUL, "top center"),
              ("cierre real", real, "x", BERMELLON, "top center" if real is None or f.get("exceeded")
               else "bottom center")]
    for nombre, x, simbolo, color, posicion in puntos:
        if x is None:
            continue
        fig.add_trace(go.Scatter(x=[x], y=["ML h=1"], mode="markers+text", name=nombre,
                                 marker=dict(symbol=simbolo, size=16, color=color, line=dict(width=2, color=color)),
                                 text=[f"{x:.2f}"], textposition=posicion,
                                 hovertemplate=f"{nombre}: %{{x:.2f}} USD<extra></extra>"))
    fig.update_yaxes(showticklabels=False)
    return _layout(fig, "precio (USD)", 220)


def fig_retorno_vs_bandas(dia: dict) -> go.Figure | None:
    """Retorno realizado del día contra la banda de cada rama, todo en % de retorno (solo para comparar).

    ML: banda de precio → % respecto del cierre previo. Markov vol.: ±1.96σ en % de log-retorno.
    Volatilidad h=1: banda de retorno simple acumulado (decimal → %).
    """
    r = retorno_ref_pct(dia)
    filas = []
    ml = campeon(dia, "ml")
    if ml and ml["f"].get("lower") is not None and ml["f"].get("close_t"):
        c = ml["f"]["close_t"]
        filas.append((NOMBRE_CORTO["ml"], (ml["f"]["lower"] / c - 1) * 100, (ml["f"]["upper"] / c - 1) * 100))
    mv = campeon(dia, "markov_vol")
    if mv and mv["f"].get("lower") is not None:
        filas.append((NOMBRE_CORTO["markov_vol"], mv["f"]["lower"], mv["f"]["upper"]))
    vol = campeon(dia, "volatility", 1)
    if vol and vol["f"].get("lower") is not None:
        filas.append((NOMBRE_CORTO["volatility"] + " h=1", vol["f"]["lower"] * 100, vol["f"]["upper"] * 100))
    if not filas:
        return None
    fig = go.Figure()
    en_leyenda: set[bool] = set()
    for nombre, lo, hi in filas:
        dentro = r is None or lo <= r <= hi
        fig.add_trace(go.Scatter(x=[lo, hi], y=[nombre] * 2, mode="lines", showlegend=dentro not in en_leyenda,
                                 name="banda (retorno dentro)" if dentro else "banda (retorno fuera)",
                                 legendgroup=str(dentro), line=dict(color=CELESTE if dentro else NARANJA, width=16),
                                 hovertemplate=f"{nombre}: %{{x:.2f}} %<extra>banda</extra>"))
        en_leyenda.add(dentro)
    if r is not None:
        fig.add_trace(go.Scatter(x=[r] * len(filas), y=[n for n, _, _ in filas], mode="markers", name="retorno real",
                                 marker=dict(symbol="x", size=14, color=BERMELLON),
                                 hovertemplate="retorno real %{x:.2f} %<extra></extra>"))
        fig.add_vline(x=r, line=dict(color=BERMELLON, dash="dot", width=1))
    return _layout(fig, "retorno del día (%)", 90 + 55 * len(filas))


def fig_volatilidad(dia: dict) -> go.Figure | None:
    """σ anualizada del campeón por horizonte, EWMA de referencia y realizado donde ya está evaluado."""
    regs = [(h, campeon(dia, "volatility", h)) for h in HORIZONTES_VOL]
    regs = [(h, r) for h, r in regs if r is not None]
    if not regs:
        return None
    # El estado va en la categoría del eje (no en una anotación que se superpone con las etiquetas).
    xs = [f"h={h}" if r["f"].get("is_evaluated") else f"h={h} (pendiente)" for h, r in regs]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=[(r["f"].get("value") or 0) * 100 for _, r in regs], name="campeón (σ anual)",
                         marker_color=AZUL, text=[pct_dec(r["f"].get("value"), 1) for _, r in regs],
                         textposition="inside", insidetextanchor="start", textfont=dict(color="white"),
                         customdata=[f"{r['f'].get('model')} · {r['f'].get('window_years')}a" for _, r in regs],
                         hovertemplate="%{x}: %{y:.2f} %<br>%{customdata}<extra>campeón</extra>"))
    bench = [(x, benchmark_de(dia, r)) for x, (_, r) in zip(xs, regs)]
    bench = [(x, b) for x, b in bench if b is not None and b["f"].get("value") is not None]
    if bench:
        fig.add_trace(go.Scatter(x=[x for x, _ in bench], y=[b["f"]["value"] * 100 for _, b in bench],
                                 mode="markers", name="EWMA(0.94)",
                                 marker=dict(symbol="diamond", size=12, color=NARANJA,
                                             line=dict(width=1.5, color="white")),
                                 hovertemplate="%{x}: %{y:.2f} %<extra>EWMA</extra>"))
    evaluados = [(x, r) for x, (_, r) in zip(xs, regs) if r["f"].get("realized_ann_vol") is not None]
    if evaluados:
        fig.add_trace(go.Scatter(x=[x for x, _ in evaluados], y=[r["f"]["realized_ann_vol"] * 100 for _, r in evaluados],
                                 mode="markers+text", name="realizado (anual)",
                                 marker=dict(symbol="x", size=15, color=BERMELLON),
                                 text=[pct_dec(r["f"]["realized_ann_vol"], 1) for _, r in evaluados],
                                 textposition="middle right",
                                 hovertemplate="%{x}: realizado %{y:.2f} %<extra></extra>"))
    fig.update_yaxes(title_text="volatilidad anualizada (%)", rangemode="tozero")
    return _layout(fig, "horizonte (sesiones)", 300)


def fig_regimen(dia: dict) -> go.Figure | None:
    """Probabilidades BEAR/NORMAL/BULL (régimen de precio) o LOW_VOL/HIGH_VOL si solo hay Markov vol."""
    mr = campeon(dia, "markov_regime")
    if mr is not None and mr["f"].get("forecast_prob_normal") is not None:
        f = mr["f"]
        clases = ["BEAR", "NORMAL", "BULL"]
        probs = [f.get("forecast_prob_bear"), f.get("forecast_prob_normal"), f.get("forecast_prob_bull")]
        realizado, titulo = f.get("next_filtered_regime"), "régimen de precio"
    else:
        mv = campeon(dia, "markov_vol")
        if mv is None or mv["f"].get("forecast_prob_high") is None:
            return None
        f = mv["f"]
        clases = ["LOW_VOL", "HIGH_VOL"]
        probs = [1 - f["forecast_prob_high"], f["forecast_prob_high"]]
        realizado, titulo = f.get("realized_filtered_regime"), "régimen de volatilidad"
    probs = [(p or 0) * 100 for p in probs]
    etiquetas = [f"{c} ✓ realizado" if c == realizado else c for c in clases]
    fig = go.Figure(go.Bar(x=etiquetas, y=probs, marker_color=[VERDE if c == realizado else AZUL for c in clases],
                           text=[f"{p:.1f} %" for p in probs], textposition="outside",
                           hovertemplate="%{x}: %{y:.1f} %<extra></extra>", name="probabilidad"))
    fig.update_yaxes(title_text="probabilidad (%)", range=[0, 110])
    fig.update_layout(title=dict(text=titulo, x=0, font=dict(size=13)))
    return _layout(fig, "", 260)


def descripcion_ml(dia: dict) -> str:
    """Texto alternativo del gráfico de ML (la conclusión, no el tipo de gráfico)."""
    reg = campeon(dia, "ml")
    if reg is None:
        return "Sin pronóstico de ML"
    f = reg["f"]
    real = (dia.get("day") or {}).get("close")
    estado = "fuera de la banda" if f.get("exceeded") else "dentro de la banda" if f.get("is_evaluated") else "pendiente"
    return f"Cierre real {usd(real)} {estado} q05–q95 {usd(f.get('lower'))}–{usd(f.get('upper'))}"


def descripcion_retorno(dia: dict) -> str:
    return f"Retorno del día {pct(retorno_ref_pct(dia), signo=True)} comparado con la banda de cada rama"
