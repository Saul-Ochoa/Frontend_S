"""Rama Volatilidad del grafo: :Model, :AssetDay (return_log_vol), :VolatilityForecast y EVALUATED_AGAINST.

Fuente: ``volatility_reporting.run_analysis()`` → ``a.forecasts`` (columna ``serie`` de
``label_series()``) y ``a.returns``. No escribe :Asset, :Session, :Branch, :Run ni IN_SCOPE.

* Rol en el grafo según ``serie``: Campeón → champion · Retador 3a/5a → challenger · EWMA(0.94) →
  benchmark · None → excluida (igual que ``role = LONG_HISTORY_REFERENCE_IF_AVAILABLE``).
* Cuatro horizontes por (ticker, origen): todos cuelgan del mismo :AssetDay (target_start canónico);
  ``target_end_date`` = ``fin_de_ventana()``.
* Aristas por (ticker, origen, h): campeón y retadores contra el EWMA. Si el campeón es el EWMA,
  el campeón es la referencia: self-loop con ``CHAMPION_IS_BENCHMARK`` y retadores contra él.
Orden: :Model → :AssetDay → :VolatilityForecast → estructura → EVALUATED_AGAINST.
"""
from __future__ import annotations

import logging
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from .graph_common import (
    CalendarError,
    GraphRunReport,
    Issue,
    ScopeConfig,
    TradingCalendar,
    as_bool,
    as_date,
    as_float,
    as_int,
    as_str,
    assetday_key,
    benchmark_clave,
    check_prerequisites,
    comparar,
    derivar_destino,
    drop_nulls,
    fin_de_ventana,
    forecast_id,
    read_query,
    validate_columns,
    validate_contract,
    validate_volatility_row,
    volatility_clave,
    volatility_model_id,
    write_batches,
)
from .volatility_reporting import BENCH_MODEL, SCHEMA, SERIES_BENCH, SERIES_CHAMP, TABLE, Z_95

log = logging.getLogger(__name__)

BRANCH = "volatility"
LABEL = "VolatilityForecast"
LOSS_METRIC = "QLIKE"
ROLE_LONG_HISTORY = "LONG_HISTORY_REFERENCE_IF_AVAILABLE"
SERIES_CHALLENGERS = ("Retador 3a", "Retador 5a")
OWN_RETURN_SOURCE = f"{SCHEMA}.{TABLE}"          # 'volatility.forecast_history'
EXPLOSIVE_VARIANCE = 1.0                         # varianza acumulada > 1 (σ del horizonte > 100 %): se avisa
EXCLUSION_REASONS = ("TICKER_EXCLUDED", "UNKNOWN_TICKER", "LONG_HISTORY_EXCLUDED", "SERIE_NONE_EXCLUDED",
                     "CALENDAR_ERROR", "CONTRACT_ERROR")

# Columnas que se leen de VolatilityAnalysis (verificadas contra run_analysis() el 2026-12-24)
FORECAST_COLUMNS = ["ticker", "forecast_origin", "target_start_date", "target_end_date", "window_years", "role",
                    "model", "distribution", "horizon_days", "forecast_variance", "forecast_daily_volatility",
                    "forecast_annualized_volatility", "current_regime", "is_evaluable", "qlike", "ratio", "exceed",
                    "error_pp", "abs_error_pp", "realized_ann_vol", "coverage", "serie"]
RETURN_COLUMNS = ["ticker", "date", "ret", "source"]

# ═════════════════════════════════════════════════════════════════════════════
# Cypher
# ═════════════════════════════════════════════════════════════════════════════
CYPHER_MODELS = """// graph_volatility:models
UNWIND $rows AS r
MERGE (m:Model {model_id: r.model_id})
SET m += r.props
WITH m, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (m)-[:FOR_ASSET]->(a)"""

CYPHER_ASSETDAYS = """// graph_volatility:assetdays
UNWIND $rows AS r
MERGE (d:AssetDay {key: r.key})
SET d += r.props
WITH d, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (a)-[:HAS_DAY]->(d)"""

CYPHER_FORECASTS = """// graph_volatility:forecasts
UNWIND $rows AS r
MERGE (f:Forecast {id: r.id})
SET f += r.props, f:VolatilityForecast"""

CYPHER_STRUCTURE = """// graph_volatility:structure
UNWIND $rows AS r
MATCH (f:Forecast {id: r.id})
MATCH (d:AssetDay {key: r.assetday_key})
MATCH (m:Model {model_id: r.model_id})
MATCH (sm:Session {date: r.made_on})
MATCH (st:Session {date: r.target_date})
MERGE (d)-[:HAS_FORECAST]->(f)
MERGE (f)-[:MADE_ON]->(sm)
MERGE (f)-[:PRODUCED_BY]->(m)
MERGE (d)-[:TARGETS_SESSION]->(st)"""

CYPHER_EDGES = """// graph_volatility:edges
UNWIND $rows AS r
MATCH (f:Forecast {id: r.from_id})
MATCH (b:Forecast {id: r.to_id})
MERGE (f)-[e:EVALUATED_AGAINST]->(b)
SET e += r.props"""

CYPHER_SANITY = """// graph_volatility:sanity
MATCH (f:VolatilityForecast)
WITH f, COUNT { (f)<-[:HAS_FORECAST]-(:AssetDay) } AS n_day,
        COUNT { (f)-[:PRODUCED_BY]->(:Model) } AS n_model,
        COUNT { (f)-[:MADE_ON]->(:Session) } AS n_made
WHERE n_day <> 1 OR n_model <> 1 OR n_made <> 1
RETURN count(f) AS n"""


# ═════════════════════════════════════════════════════════════════════════════
# Filas a escribir
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class VolatilityRows:
    models: list[dict] = field(default_factory=list)      # {"model_id", "ticker", "props"}
    assetdays: list[dict] = field(default_factory=list)   # {"key", "ticker", "props"}
    forecasts: list[dict] = field(default_factory=list)   # {"id", "props"}
    structure: list[dict] = field(default_factory=list)   # {"id", "assetday_key", "model_id", "made_on", "target_date"}
    edges: list[dict] = field(default_factory=list)       # {"from_id", "to_id", "props"}

    def forecast_props(self) -> list[dict]:
        return [r["props"] for r in self.forecasts]


def _new_report(run_id: str, n_source: int) -> GraphRunReport:
    return GraphRunReport(run_id=run_id, branch=BRANCH, rows_source={BRANCH: n_source},
                          rows_excluded={r: 0 for r in EXCLUSION_REASONS}, expected={}, forecasts_written=0,
                          edges_evaluated_against=0, assetdays_merged=0, data_as_of={})


def _errors(issues: list[Issue]) -> bool:
    return any(i.severity == "ERROR" for i in issues)


def _graph_role(serie: Any) -> str | None:
    if serie == SERIES_CHAMP:
        return "champion"
    if serie in SERIES_CHALLENGERS:
        return "challenger"
    if serie == SERIES_BENCH:
        return "benchmark"
    return None


def _apply_filters(fc: pd.DataFrame, scope: ScopeConfig, report: GraphRunReport) -> pd.DataFrame:
    """Alcance → LONG_HISTORY → serie nula, en ese orden; un Issue por motivo (no por fila)."""
    status = fc["ticker"].map(lambda t: scope.classify(t, BRANCH))
    for ticker, n in fc.loc[status == "EXCLUDED", "ticker"].value_counts().items():
        report.exclude("TICKER_EXCLUDED", n)
        report.issues.append(Issue("INFO", "TICKER_EXCLUDED", BRANCH, ticker, None, f"{n} filas excluidas por config"))
    for ticker, n in fc.loc[status == "UNKNOWN", "ticker"].value_counts().items():
        report.exclude("UNKNOWN_TICKER", n)
        report.issues.append(Issue("ERROR", "UNKNOWN_TICKER", BRANCH, ticker, None,
                                   f"{n} filas de un ticker que no está en config/graph_scope.toml"))
    fc = fc[status == "IN_SCOPE"]
    long_hist = fc["role"] == ROLE_LONG_HISTORY
    no_serie = ~long_hist & fc["serie"].isna()
    for reason, mask, why in (("LONG_HISTORY_EXCLUDED", long_hist, f"role = {ROLE_LONG_HISTORY}"),
                              ("SERIE_NONE_EXCLUDED", no_serie, "modelos de la corrida que no son campeón, "
                                                               "retador ni EWMA (serie nula)")):
        n = int(mask.sum())
        if n:
            report.exclude(reason, n)
            report.issues.append(Issue("INFO", reason, BRANCH, None, None, f"{n} filas excluidas: {why}"))
    fc = fc[~long_hist & ~no_serie]
    unknown = fc["serie"].map(_graph_role).isna()
    if unknown.any():
        report.exclude("CONTRACT_ERROR", int(unknown.sum()))
        report.issues.append(Issue("ERROR", "UNKNOWN_SERIE", BRANCH, None, None,
                                   f"{int(unknown.sum())} filas con serie desconocida: "
                                   f"{sorted(fc.loc[unknown, 'serie'].astype(str).unique())}"))
    return fc[~unknown]


def _props(rec: dict, role: str, made_on: date, destino, end: date, flags: list[str], run_id: str) -> dict:
    ticker, model = rec["ticker"], as_str(rec["model"])
    w, h = as_int(rec["window_years"]), as_int(rec["horizon_days"])
    run_role = as_str(rec["role"])
    var = as_float(rec["forecast_variance"])
    band = Z_95 * math.sqrt(var) if var is not None and var > 0 else None
    ev = bool(rec["is_evaluable"])
    clave = benchmark_clave(BENCH_MODEL) if role == "benchmark" else volatility_clave(run_role, w, model)
    return {
        # núcleo común (§1.3)
        "id": forecast_id(BRANCH, ticker, made_on, h, clave),
        "branch": BRANCH,
        "ticker": ticker,
        "model_id": volatility_model_id(ticker, w, model),
        "made_on": made_on,
        "target_date": destino.target_canonico,
        "target_end_date": end,
        "target_reported": destino.target_reported,
        "target_reported_source": "target_start_date",
        "date_flags": flags,
        "horizon_sessions": h,
        "role": role,
        "is_baseline_model": model == BENCH_MODEL,
        "record_origin": None,
        "value": as_float(rec["forecast_annualized_volatility"]),
        "value_label": None,
        "unit": "ann_vol_decimal",
        "lower": -band if band is not None else None,
        "upper": band,
        "band_unit": "cum_simple_return_decimal",
        "is_evaluated": ev,
        "loss": as_float(rec["qlike"]) if ev else None,
        "loss_metric": LOSS_METRIC,
        "exceeded": as_bool(rec["exceed"]) if ev else None,
        "calib_ratio": as_float(rec["ratio"]) if ev else None,
        "last_run_id": run_id,
        # propias de :VolatilityForecast (§1.4)
        "run_role": run_role,
        "window_years": w,
        "model": model,
        "distribution": as_str(rec["distribution"]),
        "forecast_variance": var,
        "forecast_daily_volatility": as_float(rec["forecast_daily_volatility"]),
        "current_regime": as_str(rec["current_regime"]),
        "error_pp": as_float(rec["error_pp"]) if ev else None,
        "abs_error_pp": as_float(rec["abs_error_pp"]) if ev else None,
        "realized_ann_vol": as_float(rec["realized_ann_vol"]) if ev else None,
        "coverage": as_float(rec["coverage"]),
    }


def _edge(model: dict, ref: dict, forzar: str | None = None) -> dict:
    outcome, raw, reason = comparar(model["loss"], ref["loss"], forzar_empate=forzar)
    delta = model["loss"] - ref["loss"] if model["loss"] is not None and ref["loss"] is not None else None
    return {"loss_metric": LOSS_METRIC, "loss_model": model["loss"], "loss_bench": ref["loss"], "delta": delta,
            "outcome": outcome, "outcome_raw": raw, "outcome_reason": reason}


def build_rows(analysis, calendar: TradingCalendar, scope: ScopeConfig, run_id: str) -> tuple[VolatilityRows, GraphRunReport]:
    """Arma (sin escribir) todas las filas de la rama Volatilidad y el reporte con lo esperado para V1."""
    report = _new_report(run_id, len(analysis.forecasts))
    rows = VolatilityRows()
    col_issues = (validate_columns(analysis.forecasts, FORECAST_COLUMNS, "VolatilityAnalysis.forecasts", BRANCH)
                  + validate_columns(analysis.returns, RETURN_COLUMNS, "VolatilityAnalysis.returns", BRANCH))
    if col_issues:
        report.issues.extend(col_issues)
        return rows, report

    fc = _apply_filters(analysis.forecasts[FORECAST_COLUMNS], scope, report)

    # — pronósticos —
    destinos: dict[tuple[str, date, date | None], Any] = {}
    ends: dict[tuple[str, date, int], date] = {}
    groups: dict[tuple[str, date, int], dict[str, Any]] = defaultdict(lambda: {"champion": None, "benchmark": None,
                                                                             "challengers": []})
    all_props: list[dict] = []
    n_explosive = 0
    for rec in fc.to_dict("records"):
        ticker, made_on = rec["ticker"], as_date(rec["forecast_origin"])
        start_rep, end_rep = as_date(rec["target_start_date"]), as_date(rec["target_end_date"])
        h = as_int(rec["horizon_days"])
        try:
            dkey = (ticker, made_on, start_rep)
            if dkey not in destinos:
                destinos[dkey] = derivar_destino(ticker, made_on, calendar, start_rep)
            destino = destinos[dkey]
            ekey = (ticker, destino.target_canonico, h)
            if ekey not in ends:
                ends[ekey] = fin_de_ventana(ticker, destino.target_canonico, h, calendar)
            end = ends[ekey]
        except CalendarError as exc:
            report.issues.append(exc.to_issue(BRANCH))
            report.exclude("CALENDAR_ERROR")
            continue
        flags = [destino.flag_anomalia] if destino.flag_anomalia else []
        if destino.flag_anomalia:
            report.issues.append(Issue("WARNING" if destino.flag_anomalia == "REPORTED_MISMATCH" else "INFO",
                                       destino.flag_anomalia, BRANCH, ticker, made_on,
                                       f"reportada {destino.target_reported} · canónica {destino.target_canonico}"))
        if end_rep != end:
            flags.append("REPORTED_END_MISMATCH")
            report.issues.append(Issue("WARNING", "REPORTED_END_MISMATCH", BRANCH, ticker, made_on,
                                       f"h={h}: target_end_date reportada {end_rep} · fin_de_ventana {end}"))
        role = _graph_role(rec["serie"])
        props = _props(rec, role, made_on, destino, end, flags, run_id)
        issues = validate_contract([props], LABEL, branch=BRANCH) + validate_volatility_row(props, z=Z_95)
        report.issues.extend(issues)
        if _errors(issues):
            report.exclude("CONTRACT_ERROR")
            continue
        if props["forecast_variance"] > EXPLOSIVE_VARIANCE:
            n_explosive += 1
        all_props.append(props)
        g = groups[(ticker, made_on, h)]
        if role == "challenger":
            g["challengers"].append(props)
        elif g[role] is not None:
            report.issues.append(Issue("ERROR", "CONTRACT_UNIQUE", BRANCH, ticker, made_on,
                                       f"más de un {role} para h={h}"))
        else:
            g[role] = props

    unique = [i for i in validate_contract(all_props, LABEL, branch=BRANCH) if i.code == "CONTRACT_UNIQUE"]
    if unique or any(i.code == "CONTRACT_UNIQUE" for i in report.issues):
        report.issues.extend(unique)
        return VolatilityRows(), report
    if n_explosive:
        report.issues.append(Issue("INFO", "EXPLOSIVE_VARIANCE", BRANCH, None, None,
                                   f"{n_explosive} pronósticos con forecast_variance > {EXPLOSIVE_VARIANCE} "
                                   "(se cargan tal cual; QLIKE los penaliza)"))

    # — :Model (reales: EWMA incluido; no hay benchmark derivado en esta rama) —
    models: dict[str, dict] = {}
    for p in all_props:
        mid = p["model_id"]
        m = models.setdefault(mid, {"model_id": mid, "ticker": p["ticker"], "branch": BRANCH, "family": p["model"],
                                    "distribution": p["distribution"], "window_years": p["window_years"],
                                    "is_baseline_model": p["is_baseline_model"], "is_derived_benchmark": False})
        if m["distribution"] != p["distribution"]:
            report.issues.append(Issue("WARNING", "MODEL_DISTRIBUTION_CONFLICT", BRANCH, p["ticker"], p["made_on"],
                                       f"{mid}: {m['distribution']} vs {p['distribution']}"))
    model_issues = validate_contract(models.values(), "Model", branch=BRANCH)
    report.issues.extend(model_issues)
    if _errors(model_issues):
        return VolatilityRows(), report
    rows.models = [{"model_id": m["model_id"], "ticker": m["ticker"], "props": m} for m in models.values()]

    # — :AssetDay (uno por ticker × target canónico; return_log_vol solo de la fuente propia) —
    # return_log_vol = log-retorno en decimal de la fuente Volatilidad (ret de forecast_history). NO es retorno
    # simple. La comparación con Markov (return_log_pct, en %) se hace en V7 como return_log_pct/100 == return_log_vol.
    rets = analysis.returns[analysis.returns["source"] == OWN_RETURN_SOURCE]
    own_ret = {(t, as_date(d)): as_float(r) for t, d, r in zip(rets["ticker"], rets["date"], rets["ret"])}
    days: dict[str, dict] = {}
    for p in all_props:
        key = assetday_key(p["ticker"], p["target_date"])
        if key not in days:
            days[key] = {"key": key, "ticker": p["ticker"], "target_date": p["target_date"],
                         "return_log_vol": own_ret.get((p["ticker"], p["target_date"]))}
    day_issues = validate_contract(days.values(), "AssetDay", branch=BRANCH)
    report.issues.extend(day_issues)
    if _errors(day_issues):
        return VolatilityRows(), report
    rows.assetdays = [{"key": d["key"], "ticker": d["ticker"], "props": drop_nulls(d)} for d in days.values()]

    # — :VolatilityForecast + estructura —
    for p in all_props:
        rows.forecasts.append({"id": p["id"], "props": p})
        rows.structure.append({"id": p["id"], "assetday_key": assetday_key(p["ticker"], p["target_date"]),
                               "model_id": p["model_id"], "made_on": p["made_on"], "target_date": p["target_date"]})

    # — EVALUATED_AGAINST por (ticker, origen, h) —
    n_no_bench = n_no_champ = 0
    for g in groups.values():
        champ, bench = g["champion"], g["benchmark"]
        if champ is None:
            n_no_champ += 1
        if champ is not None and champ["model"] == BENCH_MODEL:
            ref = champ
            pending = [(champ, champ, "CHAMPION_IS_BENCHMARK")]
            if bench is not None:
                report.issues.append(Issue("WARNING", "DUPLICATE_EWMA", BRANCH, champ["ticker"], champ["made_on"],
                                           f"h={champ['horizon_sessions']}: campeón EWMA y benchmark EWMA aparte; "
                                           "el benchmark queda sin aristas"))
        else:
            ref = bench
            pending = [(champ, bench, None)] if champ is not None and bench is not None else []
        if ref is None:
            n_no_bench += 1
            continue
        pending += [(c, ref, None) for c in g["challengers"]]
        for src, dst, forzar in pending:
            rows.edges.append({"from_id": src["id"], "to_id": dst["id"], "props": _edge(src, dst, forzar)})
    edge_issues = validate_contract([e["props"] for e in rows.edges], "EVALUATED_AGAINST", branch=BRANCH)
    report.issues.extend(edge_issues)
    if _errors(edge_issues):
        return VolatilityRows(), report
    if n_no_bench:
        report.issues.append(Issue("INFO", "BENCHMARK_NOT_AVAILABLE", BRANCH, None, None,
                                   f"{n_no_bench} grupos (ticker, origen, h) sin EWMA: sin EVALUATED_AGAINST "
                                   "(Q2 → NOT_COMPARABLE)"))
    if n_no_champ:
        report.issues.append(Issue("WARNING", "NO_CHAMPION", BRANCH, None, None,
                                   f"{n_no_champ} grupos (ticker, origen, h) sin campeón"))

    report.expected = dict(Counter((BRANCH, p["ticker"], p["role"]) for p in all_props))
    if all_props:
        report.data_as_of = {BRANCH: max(p["made_on"] for p in all_props)}
    return rows, report


# ═════════════════════════════════════════════════════════════════════════════
# Carga
# ═════════════════════════════════════════════════════════════════════════════
def build_graph(run_id: str, driver, *, engine, calendar: TradingCalendar, scope: ScopeConfig,
                analysis=None, batch_size: int = 1000, database: str = "neo4j") -> GraphRunReport:
    """Carga la rama Volatilidad en Neo4j y devuelve el reporte de la corrida (plan §3.1)."""
    t0 = time.perf_counter()
    if analysis is None:
        from .volatility_reporting import run_analysis

        analysis = run_analysis(engine)
    rows, report = build_rows(analysis, calendar, scope, run_id)
    props = rows.forecast_props()
    if not props:
        if report.ok:
            report.issues.append(Issue("WARNING", "NOTHING_TO_WRITE", BRANCH, None, None, "sin pronósticos para escribir"))
        report.duration_s = time.perf_counter() - t0
        return report

    tickers = sorted({p["ticker"] for p in props})
    dates = sorted({p["made_on"] for p in props} | {p["target_date"] for p in props})
    prereq = check_prerequisites(driver, database, BRANCH, tickers, dates)
    if prereq:
        report.issues.extend(prereq)
        report.duration_s = time.perf_counter() - t0
        return report

    write_batches(driver, database, CYPHER_MODELS, rows.models, batch_size)
    report.assetdays_merged = write_batches(driver, database, CYPHER_ASSETDAYS, rows.assetdays, batch_size)
    report.forecasts_written = write_batches(driver, database, CYPHER_FORECASTS, rows.forecasts, batch_size)
    write_batches(driver, database, CYPHER_STRUCTURE, rows.structure, batch_size)
    report.edges_evaluated_against = write_batches(driver, database, CYPHER_EDGES, rows.edges, batch_size)

    sanity = read_query(driver, database, CYPHER_SANITY)
    n_bad = int(sanity[0]["n"]) if sanity else 0
    if n_bad:
        report.issues.append(Issue("ERROR", "STRUCTURE_INCOMPLETE", BRANCH, None, None,
                                   f"{n_bad} :VolatilityForecast sin exactamente un AssetDay, Model y MADE_ON"))
    report.duration_s = time.perf_counter() - t0
    log.info("Volatilidad: %d modelos · %d AssetDay · %d pronósticos · %d EVALUATED_AGAINST · %d errores · "
             "%d avisos · %.1fs", len(rows.models), report.assetdays_merged, report.forecasts_written,
             report.edges_evaluated_against, report.count("ERROR"), report.count("WARNING"), report.duration_s)
    return report


def summarize(report: GraphRunReport) -> dict[str, Any]:
    """Resumen plano del reporte, para el log del orquestador."""
    return {
        "run_id": report.run_id, "branch": report.branch, "ok": report.ok,
        "rows_source": report.rows_source, "rows_excluded": report.rows_excluded,
        "forecasts_written": report.forecasts_written, "assetdays_merged": report.assetdays_merged,
        "edges_evaluated_against": report.edges_evaluated_against, "data_as_of": report.data_as_of,
        "errors": report.count("ERROR"), "warnings": report.count("WARNING"), "duration_s": round(report.duration_s, 2),
    }
