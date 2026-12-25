"""Rama ML del grafo: :Model, :AssetDay, :MLForecast y EVALUATED_AGAINST.

Fuente: ``ml_reporting.run_analysis()`` (tablas ``ml_shadow_forecasts`` y ``ml_shadow_evaluations``).
No escribe :Asset, :Session, :Branch, :Run ni IN_SCOPE: los escribe el orquestador antes.
Orden de escritura (plan): a) :Model · b) :AssetDay · c) :MLForecast · d) HAS_FORECAST, MADE_ON,
PRODUCED_BY, TARGETS_SESSION · e) EVALUATED_AGAINST contra el random walk.
"""
from __future__ import annotations

import logging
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
    as_str,
    assetday_key,
    benchmark_clave,
    benchmark_model_id,
    check_prerequisites,
    comparar,
    derivar_destino,
    drop_nulls,
    forecast_id,
    is_missing,
    read_query,
    validate_columns,
    validate_contract,
    validate_ml_row,
    write_batches,
)
from .ml_reporting import BASELINE_MODELS, KEYS

log = logging.getLogger(__name__)

BRANCH = "ml"
LABEL = "MLForecast"
RW_METHOD = "random_walk"
HORIZON = 1
UNIT = "USD"
LOSS_METRIC = "APE_pct"
EXCLUSION_REASONS = ("TICKER_EXCLUDED", "UNKNOWN_TICKER", "CALENDAR_ERROR", "CONTRACT_ERROR")

# Columnas que se leen de MLAnalysis (plan §3.2)
FORECAST_COLUMNS = ["ticker", "information_date", "target_date", "model_version", "model_name", "model_label",
                    "close_t", "predicted_price_low", "predicted_price", "predicted_price_high",
                    "predicted_return_q05", "predicted_return_q50", "predicted_return_q95", "interval_width_pct",
                    "record_type"]
PANEL_METRICS = ["actual", "actual_source", "error", "abs_error", "ape", "rw_abs_error", "rw_ape", "in_band"]
PANEL_COLUMNS = [*KEYS, *PANEL_METRICS]
CHAMPION_COLUMNS = ["model_label"]

# ═════════════════════════════════════════════════════════════════════════════
# Cypher (orden a–e)
# ═════════════════════════════════════════════════════════════════════════════
CYPHER_MODELS = """UNWIND $rows AS r
MERGE (m:Model {model_id: r.model_id})
SET m += r.props
WITH m, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (m)-[:FOR_ASSET]->(a)"""

CYPHER_ASSETDAYS = """UNWIND $rows AS r
MERGE (d:AssetDay {key: r.key})
SET d += r.props
WITH d, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (a)-[:HAS_DAY]->(d)"""

CYPHER_FORECASTS = """UNWIND $rows AS r
MERGE (f:Forecast {id: r.id})
SET f += r.props, f:MLForecast"""

CYPHER_STRUCTURE = """UNWIND $rows AS r
MATCH (f:Forecast {id: r.id})
MATCH (d:AssetDay {key: r.assetday_key})
MATCH (m:Model {model_id: r.model_id})
MATCH (sm:Session {date: r.made_on})
MATCH (st:Session {date: r.target_date})
MERGE (d)-[:HAS_FORECAST]->(f)
MERGE (f)-[:MADE_ON]->(sm)
MERGE (f)-[:PRODUCED_BY]->(m)
MERGE (d)-[:TARGETS_SESSION]->(st)"""

CYPHER_EVALUATED_AGAINST = """UNWIND $rows AS r
MATCH (f:Forecast {id: r.from_id})
MATCH (b:Forecast {id: r.to_id})
MERGE (f)-[e:EVALUATED_AGAINST]->(b)
SET e += r.props"""

CYPHER_SANITY = """// graph_ml:sanity
MATCH (f:MLForecast)
WITH f, COUNT { (f)<-[:HAS_FORECAST]-(:AssetDay) } AS n_day,
        COUNT { (f)-[:PRODUCED_BY]->(:Model) } AS n_model,
        COUNT { (f)-[:MADE_ON]->(:Session) } AS n_made
WHERE n_day <> 1 OR n_model <> 1 OR n_made <> 1
RETURN count(f) AS n"""


# ═════════════════════════════════════════════════════════════════════════════
# Filas a escribir
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class MLRows:
    models: list[dict] = field(default_factory=list)      # {"model_id", "ticker", "props"}
    assetdays: list[dict] = field(default_factory=list)   # {"key", "ticker", "props"}
    forecasts: list[dict] = field(default_factory=list)   # {"id", "props"}
    structure: list[dict] = field(default_factory=list)   # {"id", "assetday_key", "model_id", "made_on", "target_date"}
    edges: list[dict] = field(default_factory=list)       # {"from_id", "to_id", "props"}

    def forecast_props(self) -> list[dict]:
        return [r["props"] for r in self.forecasts]


@dataclass
class _ModelRow:
    props: dict
    model_name: str
    actual: float | None
    actual_source: str | None
    rw_ape: float | None
    rw_abs_error: float | None


def _new_report(run_id: str, n_source: int) -> GraphRunReport:
    return GraphRunReport(run_id=run_id, branch=BRANCH, rows_source={BRANCH: n_source},
                          rows_excluded={r: 0 for r in EXCLUSION_REASONS}, expected={}, forecasts_written=0,
                          edges_evaluated_against=0, assetdays_merged=0, data_as_of={})


def _errors(issues: list[Issue]) -> bool:
    return any(i.severity == "ERROR" for i in issues)


def _apply_scope(fc: pd.DataFrame, scope: ScopeConfig, report: GraphRunReport) -> pd.DataFrame:
    status = fc["ticker"].map(lambda t: scope.classify(t, BRANCH))
    for ticker, n in fc.loc[status == "EXCLUDED", "ticker"].value_counts().items():
        report.exclude("TICKER_EXCLUDED", n)
        report.issues.append(Issue("INFO", "TICKER_EXCLUDED", BRANCH, ticker, None, f"{n} filas excluidas por config"))
    for ticker, n in fc.loc[status == "UNKNOWN", "ticker"].value_counts().items():
        report.exclude("UNKNOWN_TICKER", n)
        report.issues.append(Issue("ERROR", "UNKNOWN_TICKER", BRANCH, ticker, None,
                                   f"{n} filas de un ticker que no está en config/graph_scope.toml"))
    return fc[status == "IN_SCOPE"]


def _model_props(rec: dict, destino, made_on: date, role: str, run_id: str) -> dict:
    evaluated = bool(rec["is_evaluated"])
    model_version = as_str(rec["model_version"])
    ticker = rec["ticker"]
    return {
        # núcleo común (§1.3)
        "id": forecast_id(BRANCH, ticker, made_on, HORIZON, model_version),
        "branch": BRANCH,
        "ticker": ticker,
        "model_id": model_version,
        "made_on": made_on,
        "target_date": destino.target_canonico,
        "target_end_date": destino.target_canonico,
        "target_reported": destino.target_reported,
        "target_reported_source": "target_date",
        "date_flags": [destino.flag_anomalia] if destino.flag_anomalia else [],
        "horizon_sessions": HORIZON,
        "role": role,
        "is_baseline_model": rec["model_name"] in BASELINE_MODELS,
        "record_origin": as_str(rec["record_type"]),
        "value": as_float(rec["predicted_price"]),
        "value_label": None,
        "unit": UNIT,
        "lower": as_float(rec["predicted_price_low"]),
        "upper": as_float(rec["predicted_price_high"]),
        "band_unit": UNIT,
        "is_evaluated": evaluated,
        "loss": as_float(rec["ape"]) if evaluated else None,
        "loss_metric": LOSS_METRIC,
        "exceeded": (not as_bool(rec["in_band"])) if evaluated and not is_missing(rec["in_band"]) else None,
        "calib_ratio": None,
        "last_run_id": run_id,
        # propias de :MLForecast (§1.4)
        "model_version": model_version,
        "model_label": as_str(rec["model_label"]),
        "close_t": as_float(rec["close_t"]),
        "predicted_return_q05": as_float(rec["predicted_return_q05"]),
        "predicted_return_q50": as_float(rec["predicted_return_q50"]),
        "predicted_return_q95": as_float(rec["predicted_return_q95"]),
        "interval_width_pct": as_float(rec["interval_width_pct"]),
        "error": as_float(rec["error"]) if evaluated else None,
        "abs_error": as_float(rec["abs_error"]) if evaluated else None,
    }


def _rw_props(group: list[_ModelRow], run_id: str) -> dict:
    first = group[0].props
    ticker, made_on = first["ticker"], first["made_on"]
    evaluated = [g for g in group if g.props["is_evaluated"]]
    ev = evaluated[0] if evaluated else None
    flags = sorted({f for g in group for f in g.props["date_flags"]})
    return {
        "id": forecast_id(BRANCH, ticker, made_on, HORIZON, benchmark_clave(RW_METHOD)),
        "branch": BRANCH,
        "ticker": ticker,
        "model_id": benchmark_model_id(BRANCH, ticker, RW_METHOD),
        "made_on": made_on,
        "target_date": first["target_date"],
        "target_end_date": first["target_end_date"],
        "target_reported": first["target_reported"],
        "target_reported_source": "target_date",
        "date_flags": flags,
        "horizon_sessions": HORIZON,
        "role": "benchmark",
        "is_baseline_model": True,
        "record_origin": None,
        "value": first["close_t"],
        "value_label": None,
        "unit": UNIT,
        "lower": None,
        "upper": None,
        "band_unit": None,
        "is_evaluated": ev is not None,
        "loss": ev.rw_ape if ev else None,
        "loss_metric": LOSS_METRIC,
        "exceeded": None,
        "calib_ratio": None,
        "last_run_id": run_id,
        "model_version": None,
        "model_label": None,
        "close_t": first["close_t"],
        "predicted_return_q05": None,
        "predicted_return_q50": None,
        "predicted_return_q95": None,
        "interval_width_pct": None,
        "error": None,
        "abs_error": ev.rw_abs_error if ev else None,
    }


def _check_forecast(props: dict, report: GraphRunReport) -> bool:
    issues = validate_contract([props], LABEL, branch=BRANCH) + validate_ml_row(props)
    report.issues.extend(issues)
    if _errors(issues):
        report.exclude("CONTRACT_ERROR")
        return False
    return True


def build_rows(analysis, calendar: TradingCalendar, scope: ScopeConfig, run_id: str) -> tuple[MLRows, GraphRunReport]:
    """Arma (sin escribir) todas las filas de la rama ML y el reporte con lo esperado para V1."""
    report = _new_report(run_id, len(analysis.forecasts))
    rows = MLRows()
    col_issues = (validate_columns(analysis.forecasts, FORECAST_COLUMNS, "MLAnalysis.forecasts", BRANCH)
                  + validate_columns(analysis.panel, PANEL_COLUMNS, "MLAnalysis.panel", BRANCH)
                  + validate_columns(analysis.champion, CHAMPION_COLUMNS, "MLAnalysis.champion", BRANCH))
    if col_issues:
        report.issues.extend(col_issues)
        return rows, report

    fc = _apply_scope(analysis.forecasts[FORECAST_COLUMNS].copy(), scope, report)
    metrics = analysis.panel[PANEL_COLUMNS]
    n_dup = int(metrics.duplicated(KEYS).sum())
    if n_dup:
        report.issues.append(Issue("ERROR", "PANEL_DUPLICATE_KEYS", BRANCH, None, None,
                                   f"MLAnalysis.panel tiene {n_dup} claves repetidas; se conserva la primera"))
        metrics = metrics.drop_duplicates(KEYS)
    fc = fc.merge(metrics, on=KEYS, how="left")
    fc["is_evaluated"] = fc["actual"].notna()

    champions = analysis.champion["model_label"]
    for ticker in sorted(fc["ticker"].unique()):
        if is_missing(champions.get(ticker)):
            report.issues.append(Issue("WARNING", "NO_CHAMPION", BRANCH, ticker, None,
                                       "select_champions no eligió modelo: todas sus filas quedan como challenger"))

    # — pronósticos de modelo —
    groups: dict[tuple[str, date], list[_ModelRow]] = defaultdict(list)
    for rec in fc.to_dict("records"):
        ticker = rec["ticker"]
        made_on = as_date(rec["information_date"])
        try:
            destino = derivar_destino(ticker, made_on, calendar, rec["target_date"])
        except CalendarError as exc:
            report.issues.append(exc.to_issue(BRANCH))
            report.exclude("CALENDAR_ERROR")
            continue
        if destino.flag_anomalia:
            report.issues.append(Issue("WARNING" if destino.flag_anomalia == "REPORTED_MISMATCH" else "INFO",
                                       destino.flag_anomalia, BRANCH, ticker, made_on,
                                       f"reportada {destino.target_reported} · canónica {destino.target_canonico}"))
        champ = champions.get(ticker)
        role = "champion" if not is_missing(champ) and rec["model_label"] == champ else "challenger"
        props = _model_props(rec, destino, made_on, role, run_id)
        if not _check_forecast(props, report):
            continue
        groups[(ticker, made_on)].append(_ModelRow(
            props=props,
            model_name=as_str(rec["model_name"]) or "desconocido",
            actual=as_float(rec["actual"]),
            actual_source=as_str(rec["actual_source"]),
            rw_ape=as_float(rec["rw_ape"]),
            rw_abs_error=as_float(rec["rw_abs_error"]),
        ))

    # — benchmark random walk: uno por (ticker, made_on) —
    rw_by_group: dict[tuple[str, date], dict] = {}
    for key, group in groups.items():
        closes = {g.props["close_t"] for g in group}
        if len(closes) > 1:
            report.issues.append(Issue("WARNING", "RW_CLOSE_MISMATCH", BRANCH, key[0], key[1],
                                       f"close_t distinto entre versiones del mismo día: {sorted(closes)}"))
        props = _rw_props(group, run_id)
        if _check_forecast(props, report):
            rw_by_group[key] = props

    model_props = [g.props for group in groups.values() for g in group]
    all_props = model_props + list(rw_by_group.values())
    unique = [i for i in validate_contract(all_props, LABEL, branch=BRANCH) if i.code == "CONTRACT_UNIQUE"]
    if unique:
        report.issues.extend(unique)
        return MLRows(), report

    # — :Model —
    models: dict[str, dict] = {}
    for g in (g for group in groups.values() for g in group):
        p = g.props
        mid = p["model_id"]
        if mid in models and models[mid]["ticker"] != p["ticker"]:
            report.issues.append(Issue("ERROR", "MODEL_TICKER_CONFLICT", BRANCH, p["ticker"], None,
                                       f"{mid} aparece en {models[mid]['ticker']} y {p['ticker']}"))
            continue
        models.setdefault(mid, {"model_id": mid, "ticker": p["ticker"], "branch": BRANCH,
                                "family": g.model_name,
                                "distribution": None, "window_years": None,
                                "is_baseline_model": p["is_baseline_model"], "is_derived_benchmark": False})
    for ticker in sorted({k[0] for k in rw_by_group}):
        mid = benchmark_model_id(BRANCH, ticker, RW_METHOD)
        models[mid] = {"model_id": mid, "ticker": ticker, "branch": BRANCH, "family": RW_METHOD,
                       "distribution": None, "window_years": None,
                       "is_baseline_model": True, "is_derived_benchmark": True}
    model_issues = validate_contract(models.values(), "Model", branch=BRANCH)
    report.issues.extend(model_issues)
    if _errors(model_issues):
        return MLRows(), report
    rows.models = [{"model_id": m["model_id"], "ticker": m["ticker"], "props": m} for m in models.values()]

    # — :AssetDay (con el cierre real de ML) —
    days: dict[str, dict] = {}
    for g in (g for group in groups.values() for g in group):
        p = g.props
        key = assetday_key(p["ticker"], p["target_date"])
        day = days.setdefault(key, {"key": key, "ticker": p["ticker"], "target_date": p["target_date"],
                                    "close": None, "close_source": None})
        if day["close"] is None and g.actual is not None:
            day["close"], day["close_source"] = g.actual, g.actual_source
    day_issues = validate_contract(days.values(), "AssetDay", branch=BRANCH)
    report.issues.extend(day_issues)
    if _errors(day_issues):
        return MLRows(), report
    rows.assetdays = [{"key": d["key"], "ticker": d["ticker"], "props": drop_nulls(d)} for d in days.values()]

    # — :MLForecast + estructura —
    for p in all_props:
        rows.forecasts.append({"id": p["id"], "props": p})
        rows.structure.append({"id": p["id"], "assetday_key": assetday_key(p["ticker"], p["target_date"]),
                               "model_id": p["model_id"], "made_on": p["made_on"], "target_date": p["target_date"]})

    # — EVALUATED_AGAINST: cada pronóstico de modelo contra el random walk de su (ticker, made_on) —
    for key, group in groups.items():
        rw = rw_by_group.get(key)
        if rw is None:
            continue
        for g in group:
            p = g.props
            forzar = "BASELINE_MODEL" if p["is_baseline_model"] and p["role"] == "champion" else None
            outcome, raw, reason = comparar(p["loss"], rw["loss"], forzar_empate=forzar)
            delta = p["loss"] - rw["loss"] if p["loss"] is not None and rw["loss"] is not None else None
            edge = {"loss_metric": LOSS_METRIC, "loss_model": p["loss"], "loss_bench": rw["loss"], "delta": delta,
                    "outcome": outcome, "outcome_raw": raw, "outcome_reason": reason}
            edge_issues = validate_contract([edge], "EVALUATED_AGAINST", branch=BRANCH)
            report.issues.extend(edge_issues)
            if not _errors(edge_issues):
                rows.edges.append({"from_id": p["id"], "to_id": rw["id"], "props": edge})

    report.expected = dict(Counter((BRANCH, p["ticker"], p["role"]) for p in all_props))
    if all_props:
        report.data_as_of = {BRANCH: max(p["made_on"] for p in all_props)}
    return rows, report


# ═════════════════════════════════════════════════════════════════════════════
# Carga
# ═════════════════════════════════════════════════════════════════════════════
def build_graph(run_id: str, driver, *, engine, calendar: TradingCalendar, scope: ScopeConfig,
                analysis=None, batch_size: int = 1000, database: str = "neo4j") -> GraphRunReport:
    """Carga la rama ML en Neo4j y devuelve el reporte de la corrida (plan §3.1)."""
    t0 = time.perf_counter()
    if analysis is None:
        from .ml_reporting import run_analysis

        analysis = run_analysis(engine)
    rows, report = build_rows(analysis, calendar, scope, run_id)
    if not rows.forecasts:
        if report.ok:
            report.issues.append(Issue("WARNING", "NOTHING_TO_WRITE", BRANCH, None, None, "sin pronósticos para escribir"))
        report.duration_s = time.perf_counter() - t0
        return report

    props = rows.forecast_props()
    tickers = sorted({p["ticker"] for p in props})
    dates = sorted({p["made_on"] for p in props} | {p["target_date"] for p in props})
    prereq = check_prerequisites(driver, database, BRANCH, tickers, dates)
    if prereq:
        report.issues.extend(prereq)
        report.duration_s = time.perf_counter() - t0
        return report

    write_batches(driver, database, CYPHER_MODELS, rows.models, batch_size)                          # a
    report.assetdays_merged = write_batches(driver, database, CYPHER_ASSETDAYS, rows.assetdays, batch_size)  # b
    report.forecasts_written = write_batches(driver, database, CYPHER_FORECASTS, rows.forecasts, batch_size)  # c
    write_batches(driver, database, CYPHER_STRUCTURE, rows.structure, batch_size)                    # d
    report.edges_evaluated_against = write_batches(driver, database, CYPHER_EVALUATED_AGAINST, rows.edges,
                                                   batch_size)                                       # e

    sanity = read_query(driver, database, CYPHER_SANITY)
    n_bad = int(sanity[0]["n"]) if sanity else 0
    if n_bad:
        report.issues.append(Issue("ERROR", "STRUCTURE_INCOMPLETE", BRANCH, None, None,
                                   f"{n_bad} :MLForecast sin exactamente un AssetDay, Model y MADE_ON"))
    report.duration_s = time.perf_counter() - t0
    log.info("ML: %d modelos · %d AssetDay · %d MLForecast · %d EVALUATED_AGAINST · %d errores · %d avisos · %.1fs",
             len(rows.models), report.assetdays_merged, report.forecasts_written, report.edges_evaluated_against,
             report.count("ERROR"), report.count("WARNING"), report.duration_s)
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
