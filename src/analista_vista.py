"""Lógica de presentación de la app del analista: semáforos, alertas, resumen en texto y tabla.

Funciones puras (sin Streamlit ni Neo4j): reciben el payload de un activo-día tal como lo devuelve
``src/analista_datos.py`` (``FuenteNeo4j.activo_dia`` o el JSON de demo) y devuelven texto o estructuras
simples. Así se prueban con pytest sin levantar nada.

Payload de un activo-día::

    {"ticker", "fecha",
     "day": propiedades de :AssetDay (close, close_source, return_log_pct, return_log_vol),
     "alcance": [{branch, benchmark, first_target, last_target, n_forecasts}],   # IN_SCOPE del activo
     "forecasts": [{"f": propiedades de :Forecast, "labels", "model", "edge": EVALUATED_AGAINST | None,
                    "bench_id": id del benchmark | None}]}

Unidades tal como están en el grafo (solo se convierten para mostrar):
ML en USD · markov_vol σ diaria en % y banda en % de log-retorno · markov_regime probabilidad 0–1 ·
Volatilidad σ anualizada en decimal y banda en retorno simple acumulado en decimal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable

RAMAS = ("ml", "markov_vol", "markov_regime", "volatility")
NOMBRE_RAMA = {
    "ml": "ML",
    "markov_vol": "Markov volatilidad (MSGARCH)",
    "markov_regime": "Markov régimen de precio",
    "volatility": "Volatilidad (GARCH/EGARCH)",
}
NOMBRE_CORTO = {"ml": "ML", "markov_vol": "Markov vol.", "markov_regime": "Régimen", "volatility": "Volatilidad"}
NOMBRE_BENCH = {"ml": "random walk", "markov_vol": "vol. histórica 20d", "markov_regime": "persistencia",
                "volatility": "EWMA(0.94)"}
HORIZONTES_VOL = (1, 5, 10, 20)
ORDEN_ROL = {"champion": 0, "challenger": 1, "benchmark": 2}
NOMBRE_ROL = {"champion": "campeón", "challenger": "retador", "benchmark": "benchmark"}

V7_UMBRAL = 0.0005              # 5 pb, el mismo umbral que queries/validations/v7.cypher
JORNADA_CALMA_PCT = 1.0         # |log-retorno| < 1 %  → calma
JORNADA_MODERADA_PCT = 2.5      # |log-retorno| < 2.5 % → moderada; si no, fuerte

# Estados del semáforo (el color lo decide la app; acá solo la severidad)
OK, ATENCION, PROBLEMA, SIN_DATO, PENDIENTE = "ok", "atencion", "problema", "sin_dato", "pendiente"

TEXTO_OUTCOME = {"WIN": "le gana", "TIE": "empata", "LOSS": "pierde", "PENDING": "pendiente"}
TEXTO_FLAG = {
    "REPORTED_MISMATCH": "la fecha destino que reporta la fuente no coincide con la canónica (siguiente sesión hábil)",
    "REPORTED_END_MISMATCH": "el fin de ventana que reporta la fuente no coincide con el canónico",
    "REPORTED_MISSING": "la fuente no reporta fecha destino (se usa la canónica)",
}


# ═════════════════════════════════════════════════════════════════════════════
# Formato ("—" para nulos)
# ═════════════════════════════════════════════════════════════════════════════
GUION = "—"


def num(x: Any, dec: int = 2, sufijo: str = "", signo: bool = False) -> str:
    """Número con ``dec`` decimales; ``—`` si es nulo."""
    if x is None:
        return GUION
    return f"{x:{'+' if signo else ''}.{dec}f}{sufijo}"


def pct(x: Any, dec: int = 2, signo: bool = False) -> str:
    """Valor que YA está en %."""
    return num(x, dec, " %", signo)


def pct_dec(x: Any, dec: int = 2, signo: bool = False) -> str:
    """Decimal → %."""
    return GUION if x is None else pct(x * 100, dec, signo)


def usd(x: Any, dec: int = 2, signo: bool = False) -> str:
    return num(x, dec, " USD", signo)


def outcome_txt(outcome: str | None) -> str:
    return GUION if outcome is None else f"{outcome} ({TEXTO_OUTCOME.get(outcome, outcome)})"


# ═════════════════════════════════════════════════════════════════════════════
# Acceso al payload
# ═════════════════════════════════════════════════════════════════════════════
def pronosticos(dia: dict, rama: str | None = None, rol: str | None = None, h: int | None = None) -> list[dict]:
    """Registros ``{"f", "edge", ...}`` filtrados, ordenados por rama, horizonte y rol."""
    out = [r for r in dia.get("forecasts") or []
           if (rama is None or r["f"].get("branch") == rama) and (rol is None or r["f"].get("role") == rol)
           and (h is None or r["f"].get("horizon_sessions") == h)]
    return sorted(out, key=lambda r: (RAMAS.index(r["f"]["branch"]) if r["f"].get("branch") in RAMAS else 99,
                                      r["f"].get("horizon_sessions") or 0, ORDEN_ROL.get(r["f"].get("role"), 9),
                                      r["f"].get("model_id") or ""))


def campeon(dia: dict, rama: str, h: int = 1) -> dict | None:
    regs = pronosticos(dia, rama, "champion", h)
    return regs[0] if regs else None


def benchmark_de(dia: dict, reg: dict | None) -> dict | None:
    """El pronóstico benchmark contra el que se evaluó ``reg`` (por ``bench_id``)."""
    if reg is None or not reg.get("bench_id"):
        return None
    if reg["bench_id"] == reg["f"].get("id"):      # Volatilidad: campeón EWMA, arista consigo mismo
        return reg
    return next((r for r in dia.get("forecasts") or [] if r["f"].get("id") == reg["bench_id"]), None)


def alcance_de(dia: dict, rama: str) -> dict | None:
    return next((a for a in dia.get("alcance") or [] if a.get("branch") == rama), None)


def ramas_presentes(dia: dict) -> list[str]:
    presentes = {r["f"].get("branch") for r in dia.get("forecasts") or []}
    return [r for r in RAMAS if r in presentes]


def motivo_sin_cobertura(dia: dict, rama: str) -> str | None:
    """``None`` si la rama tiene campeón ese día; si no, por qué falta (texto para el analista)."""
    if campeon(dia, rama) is not None:
        return None
    alc = alcance_de(dia, rama)
    ticker, fecha = dia.get("ticker", ""), dia.get("fecha", "")
    if alc is None:
        return f"{ticker} no está en el alcance de esta rama (por diseño, ver config/graph_scope.toml)"
    if pronosticos(dia, rama):
        return "hay pronósticos de la rama para este día pero ninguno es campeón"
    first, last = alc.get("first_target"), alc.get("last_target")
    if first and fecha < first:
        return f"fecha anterior al inicio de la rama para {ticker} (primer destino {first})"
    if last and fecha > last:
        return f"fecha posterior al último dato de la rama para {ticker} (último destino {last})"
    return "hueco de pipeline: la rama no tiene pronóstico para este día"


def retorno_ref_pct(dia: dict) -> float | None:
    """Log-retorno del día en %: el de Markov si está; si no, el de Volatilidad (decimal → %)."""
    d = dia.get("day") or {}
    if d.get("return_log_pct") is not None:
        return d["return_log_pct"]
    if d.get("return_log_vol") is not None:
        return d["return_log_vol"] * 100
    return None


def diferencia_v7(dia: dict) -> float | None:
    """|return_log_pct/100 − return_log_vol| (decimal), o ``None`` si falta alguno de los dos."""
    d = dia.get("day") or {}
    if d.get("return_log_pct") is None or d.get("return_log_vol") is None:
        return None
    return abs(d["return_log_pct"] / 100 - d["return_log_vol"])


def jornada(r_pct: float | None) -> str | None:
    if r_pct is None:
        return None
    a = abs(r_pct)
    return "calma" if a < JORNADA_CALMA_PCT else "moderada" if a < JORNADA_MODERADA_PCT else "fuerte"


def flags_del_dia(dia: dict) -> list[tuple[str, str, dict]]:
    """(rama, flag, forecast) de cada ``date_flag`` en campeones y benchmarks, sin repetir (rama, flag)."""
    vistos, out = set(), []
    for reg in pronosticos(dia):
        f = reg["f"]
        for flag in f.get("date_flags") or []:
            if (f["branch"], flag) not in vistos:
                vistos.add((f["branch"], flag))
                out.append((f["branch"], flag, f))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Semáforo por rama
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Veredicto:
    rama: str
    estado: str                    # OK | ATENCION | PROBLEMA | SIN_DATO | PENDIENTE
    etiqueta: str                  # texto corto del chip (nunca solo color)
    lineas: list[str] = field(default_factory=list)


def _peor(*estados: str) -> str:
    orden = [OK, ATENCION, PROBLEMA]
    return max(estados, key=orden.index)


def _estado_outcome(edge: dict | None) -> str:
    return ATENCION if edge and edge.get("outcome") == "LOSS" else OK


def _vs_bench(rama: str, edge: dict | None, evaluado: bool) -> str:
    if edge is None:
        return f"vs {NOMBRE_BENCH[rama]}: NOT_COMPARABLE" if evaluado else f"vs {NOMBRE_BENCH[rama]}: {GUION}"
    extra = " · baseline" if edge.get("outcome_reason") == "BASELINE_MODEL" else ""
    return f"vs {NOMBRE_BENCH[rama]}: {edge.get('outcome')}{extra}"


def veredictos(dia: dict) -> list[Veredicto]:
    """Un chip por rama, en el orden de ``RAMAS``."""
    out = []
    for rama in RAMAS:
        motivo = motivo_sin_cobertura(dia, rama)
        if motivo is not None:
            out.append(Veredicto(rama, SIN_DATO, "Sin cobertura", [motivo]))
            continue
        reg = campeon(dia, rama)
        f, e = reg["f"], reg.get("edge")
        if not f.get("is_evaluated"):
            fin = f.get("target_end_date")
            out.append(Veredicto(rama, PENDIENTE, "Pendiente", [f"se evalúa al cierre del {fin}" if fin else
                                                               "todavía sin dato realizado"]))
            continue
        if rama == "ml":
            estado = _peor(PROBLEMA if f.get("exceeded") else OK, _estado_outcome(e))
            out.append(Veredicto(rama, estado, "Fuera de banda" if f.get("exceeded") else "Dentro de banda",
                                 [f"APE {pct(f.get('loss'))}", _vs_bench(rama, e, True)]))
        elif rama == "markov_vol":
            hit = f.get("regime_hit")
            estado = _peor(PROBLEMA if f.get("exceeded") else OK, _estado_outcome(e),
                           ATENCION if hit is False else OK)
            reg_txt = f"régimen {f.get('forecast_regime') or GUION} → {f.get('realized_filtered_regime') or GUION}"
            out.append(Veredicto(rama, estado, "Fuera de banda" if f.get("exceeded") else "Dentro de banda",
                                 [f"QLIKE {num(f.get('loss'), 3)}", reg_txt, _vs_bench(rama, e, True)]))
        elif rama == "markov_regime":
            acierto = f.get("loss") == 0.0
            estado = _peor(OK if acierto else PROBLEMA, _estado_outcome(e))
            out.append(Veredicto(rama, estado, "Acierto" if acierto else "No acertó",
                                 [f"{f.get('value_label') or GUION} {pct_dec(f.get('value'), 1)}",
                                  f"filtrado: {f.get('next_filtered_regime') or GUION}", _vs_bench(rama, e, True)]))
        else:   # volatility h=1
            err = f.get("error_pp")
            sesgo = "" if err is None else (" (subestima)" if err < 0 else " (sobreestima)")
            estado = _peor(PROBLEMA if f.get("exceeded") else OK, _estado_outcome(e))
            out.append(Veredicto(rama, estado, "Excedió banda" if f.get("exceeded") else "Dentro de banda",
                                 [f"error {num(err, 1, ' pp', signo=True)}{sesgo}", f"QLIKE {num(f.get('loss'), 3)}",
                                  _vs_bench(rama, e, True)]))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Alertas
# ═════════════════════════════════════════════════════════════════════════════
ORDEN_SEVERIDAD = {"error": 0, "warning": 1, "info": 2}


@dataclass
class Alerta:
    severidad: str                 # "error" | "warning" | "info"
    titulo: str
    detalle: str
    rama: str | None = None


def alertas(dia: dict) -> list[Alerta]:
    """Alertas priorizadas (error → warning → info) del activo-día."""
    out: list[Alerta] = []
    r_pct = retorno_ref_pct(dia)

    # — Excedencias (retorno fuera de la banda del campeón) —
    ml = campeon(dia, "ml")
    if ml and ml["f"].get("exceeded"):
        f = ml["f"]
        out.append(Alerta("error", "ML: cierre fuera de la banda q05–q95",
                          f"Cierre real {usd((dia.get('day') or {}).get('close'))} fuera de "
                          f"[{usd(f.get('lower'))}, {usd(f.get('upper'))}].", "ml"))
    mv = campeon(dia, "markov_vol")
    if mv and mv["f"].get("exceeded"):
        f = mv["f"]
        out.append(Alerta("error", "Markov vol.: retorno fuera de ±1.96σ",
                          f"Retorno {pct(r_pct, signo=True)} vs banda ±{pct(f.get('upper'))} "
                          f"(σ diaria {pct(f.get('value'))}).", "markov_vol"))
    vol = campeon(dia, "volatility", 1)
    if vol and vol["f"].get("exceeded"):
        f = vol["f"]
        out.append(Alerta("error", "Volatilidad h=1: retorno fuera de la banda",
                          f"Banda ±{pct_dec(f.get('upper'))} (σ anualizada {pct_dec(f.get('value'))}); "
                          f"realizado anualizado {pct_dec(f.get('realized_ann_vol'))}.", "volatility"))
    for h in HORIZONTES_VOL[1:]:            # horizontes largos ya evaluados: menos severo que h=1
        reg = campeon(dia, "volatility", h)
        if reg and reg["f"].get("exceeded"):
            f = reg["f"]
            out.append(Alerta("warning", f"Volatilidad h={h}: retorno acumulado fuera de la banda",
                              f"Banda ±{pct_dec(f.get('upper'))} hasta el {f.get('target_end_date')}; "
                              f"realizado anualizado {pct_dec(f.get('realized_ann_vol'))}.", "volatility"))

    # — Régimen de precio errado —
    mr = campeon(dia, "markov_regime")
    if mr and mr["f"].get("is_evaluated") and mr["f"].get("loss") == 1.0:
        f = mr["f"]
        out.append(Alerta("warning", "Régimen de precio: no acertó",
                          f"Pronóstico {f.get('value_label')} ({pct_dec(f.get('value'), 1)}); "
                          f"régimen filtrado {f.get('next_filtered_regime') or GUION}.", "markov_regime"))

    # — LOSS contra el benchmark (campeones; en Volatilidad, cualquier horizonte evaluado) —
    for reg in pronosticos(dia, rol="champion"):
        e, f = reg.get("edge"), reg["f"]
        if e and e.get("outcome") == "LOSS":
            h = f.get("horizon_sessions")
            h_txt = f" h={h}" if f["branch"] == "volatility" else ""
            out.append(Alerta("warning", f"{NOMBRE_CORTO[f['branch']]}{h_txt}: pierde contra {NOMBRE_BENCH[f['branch']]}",
                              f"{f.get('loss_metric')}: modelo {num(e.get('loss_model'), 3)} vs benchmark "
                              f"{num(e.get('loss_bench'), 3)} (Δ {num(e.get('delta'), 3, signo=True)}).", f["branch"]))

    # — Fechas reportadas por la fuente —
    for rama, flag, f in flags_del_dia(dia):
        sev = "info" if flag == "REPORTED_MISSING" else "warning"
        rep = f.get("target_reported")
        out.append(Alerta(sev, f"{NOMBRE_CORTO[rama]}: {flag}",
                          TEXTO_FLAG.get(flag, flag) + (f" (reportada {rep}, canónica {f.get('target_date')})."
                                                        if rep else "."), rama))

    # — V7: retornos de las dos fuentes no coinciden —
    diff = diferencia_v7(dia)
    if diff is not None and diff > V7_UMBRAL:
        d = dia["day"]
        out.append(Alerta("warning", "V7: los retornos de Markov y Volatilidad difieren",
                          f"Markov {num(d['return_log_pct'] / 100, 5)} vs Volatilidad {num(d['return_log_vol'], 5)} "
                          f"(log, decimal): diferencia {num(diff * 10000, 1)} pb > 5 pb. "
                          "Es una diferencia real entre las fuentes, no del grafo.", None))

    # — Comparaciones especiales —
    if mv and mv["f"].get("is_evaluated") and mv.get("edge") is None:
        out.append(Alerta("info", "Markov vol.: sin benchmark comparable (NOT_COMPARABLE)",
                          "No hay vol. histórica 20d para ese día: no se puede decir si el campeón le ganó.",
                          "markov_vol"))
    for reg in pronosticos(dia, rol="champion"):
        e = reg.get("edge")
        if e and e.get("outcome_reason") == "BASELINE_MODEL":
            out.append(Alerta("info", f"{NOMBRE_CORTO[reg['f']['branch']]}: el campeón es un modelo baseline",
                              f"El resultado se fuerza a TIE (BASELINE_MODEL); el crudo es {e.get('outcome_raw')}.",
                              reg["f"]["branch"]))

    # — Pendientes —
    for rama in ("ml", "markov_vol", "markov_regime"):
        reg = campeon(dia, rama)
        if reg and not reg["f"].get("is_evaluated"):
            out.append(Alerta("info", f"{NOMBRE_CORTO[rama]}: pronóstico pendiente",
                              f"Todavía no hay dato realizado (vence {reg['f'].get('target_end_date')}).", rama))
    pend_vol = [campeon(dia, "volatility", h) for h in HORIZONTES_VOL]
    pend_vol = [r for r in pend_vol if r and not r["f"].get("is_evaluated")]
    if pend_vol:
        partes = [f"h={r['f']['horizon_sessions']} vence {r['f'].get('target_end_date')} "
                  f"(cobertura {pct_dec(r['f'].get('coverage'), 0)})" for r in pend_vol]
        out.append(Alerta("info", "Volatilidad: horizontes pendientes", "; ".join(partes) + ".", "volatility"))

    return sorted(out, key=lambda a: ORDEN_SEVERIDAD[a.severidad])


# ═════════════════════════════════════════════════════════════════════════════
# Resumen en texto (markdown)
# ═════════════════════════════════════════════════════════════════════════════
def _linea_vs(rama: str, reg: dict, bench: dict | None, valor_bench: str) -> str:
    e = reg.get("edge")
    f = reg["f"]
    if e is None:
        if f.get("is_evaluated"):
            return f"- Contra {NOMBRE_BENCH[rama]}: **NOT_COMPARABLE** (no hay benchmark para ese día)."
        return f"- Contra {NOMBRE_BENCH[rama]}: {GUION}."
    if e.get("outcome") == "PENDING":
        return f"- Contra {NOMBRE_BENCH[rama]}: **PENDING** (se decide al evaluarse)."
    linea = (f"- Contra {NOMBRE_BENCH[rama]}{valor_bench}: **{e.get('outcome')}** — {e.get('loss_metric')} modelo "
             f"{num(e.get('loss_model'), 3)} vs benchmark {num(e.get('loss_bench'), 3)} "
             f"(Δ {num(e.get('delta'), 3, signo=True)}; menor es mejor).")
    if e.get("outcome_reason") == "BASELINE_MODEL":
        linea += (f" El campeón es un **modelo baseline**, así que el resultado se fuerza a TIE "
                  f"(resultado crudo: {e.get('outcome_raw')}).")
    elif e.get("outcome_reason") == "CHAMPION_IS_BENCHMARK":
        linea += " El campeón es el propio benchmark: el resultado se fuerza a TIE."
    return linea


def _seccion_realizado(dia: dict) -> list[str]:
    d = dia.get("day") or {}
    r_pct = retorno_ref_pct(dia)
    lineas = ["#### Realizado"]
    if d.get("close") is not None:
        fuente = ("reconstruido: sin evaluación oficial, es el cierre que usó el pronóstico siguiente"
                  if d.get("close_source") == "reconstruido" else "evaluación oficial de ML")
        lineas.append(f"- Cierre real: **{usd(d['close'])}** ({fuente}).")
    else:
        lineas.append("- Cierre real: — (solo lo aporta la rama ML).")
    lineas.append(f"- Log-retorno del día: Markov **{pct(d.get('return_log_pct'), signo=True)}** · "
                  f"Volatilidad **{num(d.get('return_log_vol'), 5)}** (decimal).")
    tipo = jornada(r_pct)
    if tipo:
        mv = campeon(dia, "markov_vol")
        sigma = mv["f"].get("value") if mv else None
        en_sigmas = f", ≈ {num(abs(r_pct) / sigma, 1)} σ del MSGARCH" if sigma else ""
        lineas.append(f"- Jornada **{tipo}** (|retorno| {pct(abs(r_pct))}{en_sigmas}).")
    else:
        lineas.append("- Sin retorno realizado todavía.")
    return lineas


def _seccion_ml(dia: dict) -> list[str]:
    reg = campeon(dia, "ml")
    f, bench = reg["f"], benchmark_de(dia, reg)
    nombre = f.get("model_label") or f.get("model_id")
    lineas = [f"#### {NOMBRE_RAMA['ml']} (h=1)",
              f"- Campeón: **{nombre}** (`{f.get('model_id')}`), pronóstico hecho el {f.get('made_on')}.",
              f"- Precio pronosticado: **{usd(f.get('value'))}**; banda q05–q95: {usd(f.get('lower'))} – "
              f"{usd(f.get('upper'))} (ancho {pct(f.get('interval_width_pct'))}). Cierre previo: {usd(f.get('close_t'))}."]
    if not f.get("is_evaluated"):
        lineas.append(f"- **Pendiente**: se evalúa con el cierre del {f.get('target_end_date')}.")
        return lineas
    err = f.get("error")
    sentido = "" if err is None else (" (el real quedó por debajo: sobreestimó)" if err < 0
                                      else " (el real quedó por encima: subestimó)")
    lineas.append(f"- Cierre real {usd((dia.get('day') or {}).get('close'))} → error **{usd(err, signo=True)}**"
                  f"{sentido}, APE **{pct(f.get('loss'))}**.")
    lineas.append("- **Excedió la banda.**" if f.get("exceeded") else "- Quedó dentro de la banda.")
    rw = f" (APE {pct(bench['f'].get('loss'))})" if bench and bench["f"].get("loss") is not None else ""
    lineas.append(_linea_vs("ml", reg, bench, rw))
    return lineas


def _seccion_markov_vol(dia: dict) -> list[str]:
    reg = campeon(dia, "markov_vol")
    f, bench = reg["f"], benchmark_de(dia, reg)
    r_pct = (dia.get("day") or {}).get("return_log_pct")
    spec = " · ".join(x for x in (f.get("model_spec"), f.get("distribution")) if x)
    lineas = [f"#### {NOMBRE_RAMA['markov_vol']}",
              f"- Modelo: **{f.get('model_id')}**{f' ({spec})' if spec else ''}.",
              f"- σ diaria pronosticada: **{pct(f.get('value'))}**; banda ±1.96σ: ±{pct(f.get('upper'))}.",
              f"- Régimen al pronosticar: {f.get('current_regime') or GUION}; régimen predicho: "
              f"**{f.get('forecast_regime') or GUION}** (P(HIGH_VOL) = {pct_dec(f.get('forecast_prob_high'), 1)})."]
    if not f.get("is_evaluated"):
        lineas.append(f"- **Pendiente**: se evalúa con el retorno del {f.get('target_end_date')}.")
        return lineas
    if r_pct is not None:
        dentro = "**fuera de banda**" if f.get("exceeded") else "dentro de la banda"
        lineas.append(f"- Retorno realizado {pct(r_pct, signo=True)} → {dentro}.")
    else:
        lineas.append(f"- {'**Excedió la banda.**' if f.get('exceeded') else 'Quedó dentro de la banda.'}")
    ratio = f.get("calib_ratio")
    lectura = "" if ratio is None else (" (> 1: el retorno fue más grande que lo esperado)" if ratio > 1
                                        else " (≤ 1: dentro de lo esperado)")
    lineas.append(f"- QLIKE **{num(f.get('loss'), 3)}**; r²/σ² = {num(ratio, 2)}{lectura}.")
    hit = f.get("regime_hit")
    acierto = "acertó" if hit else "no acertó" if hit is False else GUION
    lineas.append(f"- Régimen filtrado realizado: **{f.get('realized_filtered_regime') or GUION}** → {acierto}.")
    vb = f" (σ {pct(bench['f'].get('value'))})" if bench and bench is not reg else ""
    lineas.append(_linea_vs("markov_vol", reg, bench, vb))
    return lineas


def _seccion_markov_regime(dia: dict) -> list[str]:
    reg = campeon(dia, "markov_regime")
    f = reg["f"]
    probs = " · ".join(f"{k} {pct_dec(f.get(p), 1)}" for k, p in
                       (("BEAR", "forecast_prob_bear"), ("NORMAL", "forecast_prob_normal"), ("BULL", "forecast_prob_bull")))
    lineas = [f"#### {NOMBRE_RAMA['markov_regime']}",
              f"- Pronóstico: **{f.get('value_label') or GUION}** con {pct_dec(f.get('value'), 1)} "
              f"(modelo `{f.get('model_id')}`).",
              f"- Probabilidades: {probs}.",
              f"- Régimen actual al pronosticar: {f.get('current_regime') or GUION}."]
    if not f.get("is_evaluated"):
        lineas.append("- **Pendiente**: todavía no hay régimen filtrado para el día destino.")
        return lineas
    acierto = f.get("loss") == 0.0
    lineas.append(f"- Régimen siguiente filtrado: **{f.get('next_filtered_regime') or GUION}** → "
                  f"{'**acierto**' if acierto else '**no acertó**'}.")
    lineas.append(f"- Brier {num(f.get('brier_score'), 4)} · log-loss {num(f.get('log_loss'), 4)}.")
    if f.get("is_valid_for_metrics") is False:
        lineas.append("- Este pronóstico está marcado como **no válido para métricas** en la fuente.")
    e = reg.get("edge")
    lineas.append(_linea_vs("markov_regime", reg, benchmark_de(dia, reg), ""))
    if e and f.get("value_label") and f.get("value_label") == f.get("current_regime"):
        lineas.append("- El pronóstico **coincide con el régimen actual**, que es justo lo que predice la persistencia: "
                      "por eso empatan.")
    return lineas


def _seccion_volatilidad(dia: dict) -> list[str]:
    lineas = [f"#### {NOMBRE_RAMA['volatility']}"]
    regs = {h: campeon(dia, "volatility", h) for h in HORIZONTES_VOL}
    modelos = {(r["f"].get("model"), r["f"].get("window_years")) for r in regs.values() if r}
    if len(modelos) > 1:
        lineas.append("- El campeón **cambia según el horizonte** (ver abajo).")
    r1 = regs[1]
    if r1:
        f = r1["f"]
        lineas.append(f"- Campeón h=1: **{f.get('model')}**, ventana {f.get('window_years')} años.")
        lineas.append(f"- σ anualizada pronosticada: **{pct_dec(f.get('value'))}**; banda acumulada "
                      f"±{pct_dec(f.get('upper'))} (retorno simple).")
        if f.get("is_evaluated"):
            err = f.get("error_pp")
            sesgo = "" if err is None else (" (subestima)" if err < 0 else " (sobreestima)")
            lineas.append(f"- Realizado anualizado: {pct_dec(f.get('realized_ann_vol'))} → error "
                          f"**{num(err, 2, ' pp', signo=True)}**{sesgo}.")
            lineas.append("- **Excedió la banda.**" if f.get("exceeded") else "- Quedó dentro de la banda.")
            lineas.append(f"- QLIKE {num(f.get('loss'), 3)}.")
        else:
            lineas.append(f"- **Pendiente** (vence {f.get('target_end_date')}).")
        bench = benchmark_de(dia, r1)
        vb = f" (σ {pct_dec(bench['f'].get('value'))})" if bench and bench is not r1 else ""
        lineas.append(_linea_vs("volatility", r1, bench, vb))
    else:
        lineas.append("- Sin campeón a h=1 para este día.")
    for h in HORIZONTES_VOL[1:]:
        r = regs[h]
        if r is None:
            lineas.append(f"- h={h}: sin pronóstico.")
            continue
        f, e = r["f"], r.get("edge")
        modelo = f" · {f.get('model')} {f.get('window_years')}a" if len(modelos) > 1 else ""
        if f.get("is_evaluated"):
            estado = (f"evaluado: realizado {pct_dec(f.get('realized_ann_vol'))}, error "
                      f"{num(f.get('error_pp'), 2, ' pp', signo=True)}, "
                      f"{'excedió' if f.get('exceeded') else 'dentro de banda'}, vs EWMA {e.get('outcome') if e else GUION}")
        else:
            estado = f"**pendiente**, vence {f.get('target_end_date')} (cobertura {pct_dec(f.get('coverage'), 0)})"
        lineas.append(f"- h={h}{modelo}: σ {pct_dec(f.get('value'))} — {estado}.")
    return lineas


def _seccion_consistencia(dia: dict) -> list[str]:
    d = dia.get("day") or {}
    diff = diferencia_v7(dia)
    lineas = ["#### Consistencia de retornos (V7)"]
    if diff is None:
        falta = [n for n, k in (("Markov", "return_log_pct"), ("Volatilidad", "return_log_vol")) if d.get(k) is None]
        lineas.append(f"- No se puede comparar: falta el retorno de {' y '.join(falta)}.")
    elif diff > V7_UMBRAL:
        lineas.append(f"- ⚠️ **Difieren {num(diff * 10000, 1)} pb** (> 5 pb): Markov {num(d['return_log_pct'] / 100, 5)} "
                      f"vs Volatilidad {num(d['return_log_vol'], 5)}. Es una diferencia real entre las fuentes.")
    else:
        lineas.append(f"- Consistentes: diferencia {num(diff * 10000, 2)} pb (umbral 5 pb).")
    return lineas


def resumen_markdown(dia: dict) -> str:
    """Resumen legible del activo-día, por secciones; dice explícitamente qué rama no tiene cobertura."""
    lineas = _seccion_realizado(dia)
    secciones = {"ml": _seccion_ml, "markov_vol": _seccion_markov_vol, "markov_regime": _seccion_markov_regime,
                 "volatility": _seccion_volatilidad}
    for rama in RAMAS:
        motivo = motivo_sin_cobertura(dia, rama)
        lineas.append("")
        if motivo is None:
            lineas.extend(secciones[rama](dia))
        else:
            lineas.extend([f"#### {NOMBRE_RAMA[rama]}", f"- **Sin cobertura**: {motivo}."])
    lineas.append("")
    lineas.extend(_seccion_consistencia(dia))
    flags = flags_del_dia(dia)
    if flags:
        lineas.extend(["", "#### Avisos de fecha"])
        for rama, flag, f in flags:
            rep = f" (reportada {f['target_reported']})" if f.get("target_reported") else ""
            lineas.append(f"- {NOMBRE_CORTO[rama]}: `{flag}` — {TEXTO_FLAG.get(flag, flag)}{rep}.")
    return "\n".join(lineas)


# ═════════════════════════════════════════════════════════════════════════════
# Tabla detallada
# ═════════════════════════════════════════════════════════════════════════════
COLUMNAS_TABLA = ("Rama", "h", "Rol", "Modelo", "Pronóstico", "Banda", "Evaluado", "Métrica", "Pérdida",
                  "Excedencia", "vs Benchmark", "Motivo", "Avisos")


def _valor_y_banda(f: dict) -> tuple[str, str]:
    unidad, lo, hi = f.get("unit"), f.get("lower"), f.get("upper")
    if unidad == "USD":
        valor = usd(f.get("value"))
        banda = f"{num(lo)} – {num(hi)} USD" if lo is not None else GUION
    elif unidad == "pct_daily_sigma":
        valor = f"σ {pct(f.get('value'))} diaria"
        banda = f"±{pct(hi)} (log)" if hi is not None else GUION
    elif unidad == "probability":
        valor = f"{f.get('value_label') or GUION} {pct_dec(f.get('value'), 1)}"
        banda = GUION
    elif unidad == "ann_vol_decimal":
        valor = f"σ {pct_dec(f.get('value'))} anual"
        banda = f"±{pct_dec(hi)} (acum.)" if hi is not None else GUION
    else:
        valor, banda = num(f.get("value"), 4), GUION
    return valor, banda


def _modelo(reg: dict) -> str:
    f = reg["f"]
    if f.get("role") == "benchmark":
        return NOMBRE_BENCH.get(f["branch"], f.get("model_id") or GUION)
    if f["branch"] == "ml":
        return f.get("model_label") or f.get("model_id") or GUION
    if f["branch"] == "volatility":
        return f"{f.get('model') or GUION} · {f.get('window_years')}a"
    return f.get("model_id") or GUION


def tabla_detalle(dia: dict, incluir_retadores: bool = False) -> list[dict]:
    """Filas (una por pronóstico) ordenadas por rama, horizonte y rol, con todo ya formateado."""
    filas = []
    for reg in pronosticos(dia):
        f, e = reg["f"], reg.get("edge")
        if f.get("role") == "challenger" and not incluir_retadores:
            continue
        valor, banda = _valor_y_banda(f)
        exceso = GUION if f.get("exceeded") is None else ("Sí" if f["exceeded"] else "No")
        if f.get("role") == "benchmark":
            vs = GUION
        elif e is None:
            vs = "NOT_COMPARABLE" if f.get("is_evaluated") else GUION
        else:
            vs = e.get("outcome") or GUION
        filas.append({
            "Rama": NOMBRE_CORTO.get(f["branch"], f["branch"]),
            "h": f.get("horizon_sessions"),
            "Rol": NOMBRE_ROL.get(f.get("role"), f.get("role")),
            "Modelo": _modelo(reg),
            "Pronóstico": valor,
            "Banda": banda,
            "Evaluado": "Sí" if f.get("is_evaluated") else "No",
            "Métrica": f.get("loss_metric") or GUION,
            "Pérdida": num(f.get("loss"), 3),
            "Excedencia": exceso,
            "vs Benchmark": vs,
            "Motivo": (e or {}).get("outcome_reason") or GUION,
            "Avisos": ", ".join(f.get("date_flags") or []) or GUION,
        })
    return filas


# ═════════════════════════════════════════════════════════════════════════════
# Selección de fechas
# ═════════════════════════════════════════════════════════════════════════════
def etiqueta_fecha(info: dict) -> str:
    """Texto del dropdown: fecha, día de la semana y cuántos campeones están evaluados."""
    dias = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
    try:
        dsem = dias[date.fromisoformat(info["date"]).weekday()]
    except (KeyError, ValueError):
        dsem = ""
    n, ev = info.get("n_campeones", 0), info.get("n_evaluados", 0)
    estado = "pendiente" if ev == 0 else "evaluado" if ev == n else f"{ev}/{n} evaluados"
    return f"{info['date']} ({dsem}) · {estado}"


def fecha_por_defecto(fechas: Iterable[dict]) -> str | None:
    """La fecha más reciente con al menos un campeón evaluado; si no hay, la más reciente."""
    fechas = sorted(fechas, key=lambda f: f["date"], reverse=True)
    evaluada = next((f["date"] for f in fechas if f.get("n_evaluados")), None)
    return evaluada or (fechas[0]["date"] if fechas else None)


def fechas_cercanas(fechas: Iterable[dict], fecha: str, n: int = 3) -> list[str]:
    """Las ``n`` fechas disponibles más cercanas a ``fecha`` (para sugerir cuando no hay datos)."""
    try:
        objetivo = date.fromisoformat(fecha)
    except ValueError:
        return [f["date"] for f in list(fechas)[:n]]
    return sorted((f["date"] for f in fechas), key=lambda d: abs((date.fromisoformat(d) - objetivo).days))[:n]
