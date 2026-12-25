"""Rama Markov del grafo: sub-ramas ``markov_vol`` (MSGARCH) y ``markov_regime`` (régimen de precio).

Fuente: ``markov_reporting.run_analysis()`` → ``a.vol`` y ``a.price``.
No escribe :Asset, :Session, :Branch, :Run ni IN_SCOPE: los escribe el orquestador antes.
Orden: :Model (todos) → :AssetDay (fusionado) → :MarkovVolForecast + estructura →
:MarkovRegimeForecast + estructura → EVALUATED_AGAINST (vol, luego régimen).

Fechas (trampa 1): en ``a.vol`` la fecha reportada es solo ``forecast_for_date``; la
``evaluation_date`` de msgarch es de procesamiento y no llega al DataFrame. En ``a.price`` se usa
``forecast_for_date`` y, si es nula, ``evaluation_date`` (sesión de destino real). El destino
canónico siempre sale de ``derivar_destino()``.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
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
    validate_markov_regime_row,
    validate_markov_vol_row,
    write_batches,
)
from .markov_reporting import Z_95

log = logging.getLogger(__name__)

BRANCH = "markov"
VOL, REGIME = "markov_vol", "markov_regime"
SUB_BRANCHES = (VOL, REGIME)
LABELS = {VOL: "MarkovVolForecast", REGIME: "MarkovRegimeForecast"}
BENCH_METHOD = {VOL: "hist_vol_20d", REGIME: "persistence"}
HORIZON = 1
REGIME_FAMILY = "price_regime_markov"
EXCLUSION_REASONS = ("TICKER_EXCLUDED", "UNKNOWN_TICKER", "CALENDAR_ERROR", "CONTRACT_ERROR")

# Columnas que se leen de MarkovAnalysis (verificadas contra run_analysis() el 2026-12-24)
VOL_COLUMNS = ["ticker", "information_date", "forecast_for_date", "model_version", "model", "distribution",
               "record_origin", "forecast_vol_daily", "forecast_regime", "forecast_prob_high", "current_regime",
               "realized_filtered_regime", "regime_hit", "realized_return", "is_evaluated", "exceed", "z2",
               "qlike_model", "bench_vol", "qlike_bench"]
PRICE_COLUMNS = ["ticker", "run_id", "information_date", "forecast_for_date", "evaluation_date", "pipeline_version",
                 "record_origin", "current_regime", "forecast_regime", "forecast_confidence", "forecast_prob_bear",
                 "forecast_prob_normal", "forecast_prob_bull", "next_filtered_regime", "log_loss", "brier_score",
                 "correct", "is_evaluated", "is_valid", "persistence_hit"]

# ═════════════════════════════════════════════════════════════════════════════
# Cypher (cada plantilla lleva un comentario que la identifica en logs y tests)
# ═════════════════════════════════════════════════════════════════════════════
CYPHER_MODELS = """// graph_markov:models
UNWIND $rows AS r
MERGE (m:Model {model_id: r.model_id})
SET m += r.props
WITH m, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (m)-[:FOR_ASSET]->(a)"""

CYPHER_ASSETDAYS = """// graph_markov:assetdays
UNWIND $rows AS r
MERGE (d:AssetDay {key: r.key})
SET d += r.props
WITH d, r
MATCH (a:Asset {ticker: r.ticker})
MERGE (a)-[:HAS_DAY]->(d)"""


def _forecasts_cypher(sub: str) -> str:
    return f"""// graph_markov:forecasts:{sub}
UNWIND $rows AS r
MERGE (f:Forecast {{id: r.id}})
SET f += r.props, f:{LABELS[sub]}"""


def _structure_cypher(sub: str) -> str:
    return f"""// graph_markov:structure:{sub}
UNWIND $rows AS r
MATCH (f:Forecast {{id: r.id}})
MATCH (d:AssetDay {{key: r.assetday_key}})
MATCH (m:Model {{model_id: r.model_id}})
MATCH (sm:Session {{date: r.made_on}})
MATCH (st:Session {{date: r.target_date}})
MERGE (d)-[:HAS_FORECAST]->(f)
MERGE (f)-[:MADE_ON]->(sm)
MERGE (f)-[:PRODUCED_BY]->(m)
MERGE (d)-[:TARGETS_SESSION]->(st)"""


def _edges_cypher(sub: str) -> str:
    return f"""// graph_markov:edges:{sub}
UNWIND $rows AS r
MATCH (f:Forecast {{id: r.from_id}})
MATCH (b:Forecast {{id: r.to_id}})
MERGE (f)-[e:EVALUATED_AGAINST]->(b)
SET e += r.props"""


CYPHER_FORECASTS = {sub: _forecasts_cypher(sub) for sub in SUB_BRANCHES}
CYPHER_STRUCTURE = {sub: _structure_cypher(sub) for sub in SUB_BRANCHES}
CYPHER_EDGES = {sub: _edges_cypher(sub) for sub in SUB_BRANCHES}

CYPHER_SANITY = """// graph_markov:sanity
MATCH (f:Forecast) WHERE f:MarkovVolForecast OR f:MarkovRegimeForecast
WITH f, COUNT { (f)<-[:HAS_FORECAST]-(:AssetDay) } AS n_day,
        COUNT { (f)-[:PRODUCED_BY]->(:Model) } AS n_model,
        COUNT { (f)-[:MADE_ON]->(:Session) } AS n_made
WHERE n_day <> 1 OR n_model <> 1 OR n_made <> 1
RETURN count(f) AS n"""


# ═════════════════════════════════════════════════════════════════════════════
# Filas a escribir
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class _SubRows:
    models: list[dict] = field(default_factory=list)      # {"model_id", "ticker", "props"}
    forecasts: list[dict] = field(default_factory=list)   # {"id", "props"}
    structure: list[dict] = field(default_factory=list)   # {"id", "assetday_key", "model_id", "made_on", "target_date"}
    edges: list[dict] = field(default_factory=list)       # {"from_id", "to_id", "props"}
    days: list[dict] = field(default_factory=list)        # {"key", "ticker", "target_date", "return_log_pct"}


VolRows = RegimeRows = _SubRows


@dataclass
class MarkovRows:
    vol_models: list[dict] = field(default_factory=list)
    vol_forecasts: list[dict] = field(default_factory=list)
    vol_structure: list[dict] = field(default_factory=list)
    vol_edges: list[dict] = field(default_factory=list)
    regime_models: list[dict] = field(default_factory=list)
    regime_forecasts: list[dict] = field(default_factory=list)
    regime_structure: list[dict] = field(default_factory=list)
    regime_edges: list[dict] = field(default_factory=list)
    assetdays: list[dict] = field(default_factory=list)   # {"key", "ticker", "props"} — compartido

    def forecast_props(self, sub: str | None = None) -> list[dict]:
        out = []
        if sub in (None, VOL):
            out += [r["props"] for r in self.vol_forecasts]
        if sub in (None, REGIME):
            out += [r["props"] for r in self.regime_forecasts]
        return out

    @property
    def models(self) -> list[dict]:
        return self.vol_models + self.regime_models


def _new_report(run_id: str, n_vol: int, n_regime: int) -> GraphRunReport:
    return GraphRunReport(run_id=run_id, branch=BRANCH, rows_source={VOL: n_vol, REGIME: n_regime},
                          rows_excluded={r: 0 for r in EXCLUSION_REASONS}, expected={}, forecasts_written=0,
                          edges_evaluated_against=0, assetdays_merged=0, data_as_of={})


def _errors(issues: list[Issue]) -> bool:
    return any(i.severity == "ERROR" for i in issues)


def _apply_scope(df: pd.DataFrame, sub: str, scope: ScopeConfig, report: GraphRunReport) -> pd.DataFrame:
    status = df["ticker"].map(lambda t: scope.classify(t, sub))
    for ticker, n in df.loc[status == "EXCLUDED", "ticker"].value_counts().items():
        report.exclude("TICKER_EXCLUDED", n)
        report.issues.append(Issue("INFO", "TICKER_EXCLUDED", sub, ticker, None, f"{n} filas excluidas por config"))
    for ticker, n in df.loc[status == "UNKNOWN", "ticker"].value_counts().items():
        report.exclude("UNKNOWN_TICKER", n)
        report.issues.append(Issue("ERROR", "UNKNOWN_TICKER", sub, ticker, None,
                                   f"{n} filas de un ticker que no está en config/graph_scope.toml ({sub})"))
    return df[status == "IN_SCOPE"]


def _destino(sub: str, ticker: str, made_on: date, reported: Any, calendar: TradingCalendar,
             report: GraphRunReport):
    """derivar_destino + Issue por anomalía (REPORTED_MISMATCH → WARNING, REPORTED_MISSING → INFO)."""
    try:
        destino = derivar_destino(ticker, made_on, calendar, reported)
    except CalendarError as exc:
        report.issues.append(exc.to_issue(sub))
        report.exclude("CALENDAR_ERROR")
        return None
    if destino.flag_anomalia:
        report.issues.append(Issue("WARNING" if destino.flag_anomalia == "REPORTED_MISMATCH" else "INFO",
                                   destino.flag_anomalia, sub, ticker, made_on,
                                   f"reportada {destino.target_reported} · canónica {destino.target_canonico}"))
    return destino


def _date_props(sub: str, ticker: str, made_on: date, destino, source: str, clave: str, model_id: str,
                role: str, run_id: str) -> dict:
    return {
        "id": forecast_id(sub, ticker, made_on, HORIZON, clave),
        "branch": sub,
        "ticker": ticker,
        "model_id": model_id,
        "made_on": made_on,
        "target_date": destino.target_canonico,
        "target_end_date": destino.target_canonico,
        "target_reported": destino.target_reported,
        "target_reported_source": source if destino.target_reported is not None else "none",
        "date_flags": [destino.flag_anomalia] if destino.flag_anomalia else [],
        "horizon_sessions": HORIZON,
        "role": role,
        "last_run_id": run_id,
    }


def _check(props: dict, sub: str, report: GraphRunReport) -> bool:
    validator = validate_markov_vol_row if sub == VOL else validate_markov_regime_row
    issues = validate_contract([props], LABELS[sub], branch=sub) + validator(props)
    report.issues.extend(issues)
    if _errors(issues):
        report.exclude("CONTRACT_ERROR")
        return False
    return True


def _edge(model: dict, bench: dict, metric: str) -> dict:
    outcome, raw, reason = comparar(model["loss"], bench["loss"])
    delta = model["loss"] - bench["loss"] if model["loss"] is not None and bench["loss"] is not None else None
    return {"loss_metric": metric, "loss_model": model["loss"], "loss_bench": bench["loss"], "delta": delta,
            "outcome": outcome, "outcome_raw": raw, "outcome_reason": reason}


def _finish(sub: str, pairs: list[tuple[dict, dict | None]], models: dict[str, dict], days: list[dict],
            report: GraphRunReport) -> _SubRows:
    """Unicidad, contratos de :Model y aristas de una sub-rama ya validada fila a fila."""
    out = _SubRows()
    all_props = [m for m, _ in pairs] + [b for _, b in pairs if b is not None]
    unique = [i for i in validate_contract(all_props, LABELS[sub], branch=sub) if i.code == "CONTRACT_UNIQUE"]
    model_issues = validate_contract(models.values(), "Model", branch=sub)
    report.issues.extend(unique + model_issues)
    if unique or _errors(model_issues):
        return out
    out.models = [{"model_id": m["model_id"], "ticker": m["ticker"], "props": m} for m in models.values()]
    for p in all_props:
        out.forecasts.append({"id": p["id"], "props": p})
        out.structure.append({"id": p["id"], "assetday_key": assetday_key(p["ticker"], p["target_date"]),
                              "model_id": p["model_id"], "made_on": p["made_on"], "target_date": p["target_date"]})
    for model, bench in pairs:
        if bench is None:
            continue
        edge = _edge(model, bench, model["loss_metric"])
        edge_issues = validate_contract([edge], "EVALUATED_AGAINST", branch=sub)
        report.issues.extend(edge_issues)
        if not _errors(edge_issues):
            out.edges.append({"from_id": model["id"], "to_id": bench["id"], "props": edge})
    out.days = days
    for (s, t, role), n in Counter((sub, p["ticker"], p["role"]) for p in all_props).items():
        report.expected[(s, t, role)] = n
    if all_props:
        report.data_as_of[sub] = max(p["made_on"] for p in all_props)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# markov_vol (MSGARCH + hist_vol_20d)
# ═════════════════════════════════════════════════════════════════════════════
def _vol_model_props(rec: dict, base: dict) -> dict:
    sigma = as_float(rec["forecast_vol_daily"])
    ev = bool(rec["is_evaluated"])
    return {**base,
            "is_baseline_model": False,
            "record_origin": as_str(rec["record_origin"]),
            "value": sigma, "value_label": None, "unit": "pct_daily_sigma",
            "lower": -Z_95 * sigma if sigma is not None else None,
            "upper": Z_95 * sigma if sigma is not None else None,
            "band_unit": "pct_log_return",
            "is_evaluated": ev,
            "loss": as_float(rec["qlike_model"]) if ev else None,
            "loss_metric": "QLIKE",
            "exceeded": as_bool(rec["exceed"]) if ev else None,
            "calib_ratio": as_float(rec["z2"]) if ev else None,
            "model_version": as_str(rec["model_version"]),
            "model_spec": as_str(rec["model"]),
            "distribution": as_str(rec["distribution"]),
            "forecast_regime": as_str(rec["forecast_regime"]),
            "forecast_prob_high": as_float(rec["forecast_prob_high"]),
            "current_regime": as_str(rec["current_regime"]),
            "realized_filtered_regime": as_str(rec["realized_filtered_regime"]) if ev else None,
            "regime_hit": as_bool(rec["regime_hit"]) if ev else None}


def _vol_bench_props(rec: dict, base: dict, model_evaluated: bool) -> dict:
    bench = as_float(rec["bench_vol"])
    r = as_float(rec["realized_return"])
    loss = as_float(rec["qlike_bench"]) if model_evaluated else None
    ev = loss is not None and r is not None
    return {**base,
            "is_baseline_model": True,
            "record_origin": None,
            "value": bench, "value_label": None, "unit": "pct_daily_sigma",
            "lower": -Z_95 * bench, "upper": Z_95 * bench, "band_unit": "pct_log_return",
            "is_evaluated": ev,
            "loss": loss if ev else None,
            "loss_metric": "QLIKE",
            "exceeded": abs(r) > Z_95 * bench if ev else None,
            "calib_ratio": r ** 2 / bench ** 2 if ev else None,
            "model_version": None, "model_spec": None, "distribution": None, "forecast_regime": None,
            "forecast_prob_high": None, "current_regime": None, "realized_filtered_regime": None,
            "regime_hit": None}


def _vol_models(pairs: list[tuple[dict, dict | None]], report: GraphRunReport) -> dict[str, dict]:
    models: dict[str, dict] = {}
    specs: dict[str, Counter] = {}
    dists: dict[str, set] = {}
    for model, bench in pairs:
        mid = model["model_id"]
        if mid in models and models[mid]["ticker"] != model["ticker"]:
            report.issues.append(Issue("ERROR", "MODEL_TICKER_CONFLICT", VOL, model["ticker"], None,
                                       f"{mid} aparece en {models[mid]['ticker']} y {model['ticker']}"))
            continue
        models.setdefault(mid, {"model_id": mid, "ticker": model["ticker"], "branch": VOL, "family": None,
                                "distribution": None, "window_years": None,
                                "is_baseline_model": False, "is_derived_benchmark": False})
        specs.setdefault(mid, Counter())[model["model_spec"]] += 1
        dists.setdefault(mid, set()).add(model["distribution"])
        if bench is not None:
            bid = bench["model_id"]
            models.setdefault(bid, {"model_id": bid, "ticker": bench["ticker"], "branch": VOL,
                                    "family": BENCH_METHOD[VOL], "distribution": None, "window_years": None,
                                    "is_baseline_model": True, "is_derived_benchmark": True})
    for mid, counter in specs.items():
        families = {str(s).split()[0] for s in counter if s}
        models[mid]["family"] = families.pop() if len(families) == 1 else counter.most_common(1)[0][0]
        if len(dists[mid]) == 1:
            models[mid]["distribution"] = next(iter(dists[mid]))
        if len(counter) > 1 or len(dists[mid]) > 1:
            report.issues.append(Issue("INFO", "MODEL_SPEC_VARIES", VOL, models[mid]["ticker"], None,
                                       f"{mid}: especificaciones {dict(counter)} · distribuciones "
                                       f"{sorted(d for d in dists[mid] if d)}; quedan en cada pronóstico"))
    return models


def _build_vol(analysis, calendar: TradingCalendar, scope: ScopeConfig, run_id: str,
               report: GraphRunReport) -> VolRows:
    df = _apply_scope(analysis.vol[VOL_COLUMNS].copy(), VOL, scope, report)
    pairs: list[tuple[dict, dict | None]] = []
    days: list[dict] = []
    n_no_bench = 0
    for rec in df.to_dict("records"):
        ticker, made_on = rec["ticker"], as_date(rec["information_date"])
        destino = _destino(VOL, ticker, made_on, rec["forecast_for_date"], calendar, report)
        if destino is None:
            continue
        mv = as_str(rec["model_version"])
        model = _vol_model_props(rec, _date_props(VOL, ticker, made_on, destino, "forecast_for_date", mv, mv,
                                                  "champion", run_id))
        if not _check(model, VOL, report):
            continue
        bench = None
        if not is_missing(rec["bench_vol"]):
            method = BENCH_METHOD[VOL]
            bench = _vol_bench_props(rec, _date_props(VOL, ticker, made_on, destino, "forecast_for_date",
                                                      benchmark_clave(method), benchmark_model_id(VOL, ticker, method),
                                                      "benchmark", run_id), model["is_evaluated"])
            if not _check(bench, VOL, report):
                bench = None
        else:
            n_no_bench += 1
        pairs.append((model, bench))
        # el retorno realizado es el de forecast_for_date: solo se asigna al AssetDay si coincide con la canónica
        ret = as_float(rec["realized_return"]) if model["is_evaluated"] and not destino.flag_anomalia else None
        days.append({"key": assetday_key(ticker, destino.target_canonico), "ticker": ticker,
                     "target_date": destino.target_canonico, "return_log_pct": ret})
    if n_no_bench:
        report.issues.append(Issue("INFO", "BENCHMARK_NOT_AVAILABLE", VOL, None, None,
                                   f"{n_no_bench} pronósticos sin bench_vol: sin benchmark ni EVALUATED_AGAINST "
                                   "(Q2 → NOT_COMPARABLE)"))
    return _finish(VOL, pairs, _vol_models(pairs, report), days, report)


# ═════════════════════════════════════════════════════════════════════════════
# markov_regime (régimen de precio + persistence)
# ═════════════════════════════════════════════════════════════════════════════
def _regime_model_props(rec: dict, base: dict) -> dict:
    ev = bool(rec["is_evaluated"])
    correct = as_bool(rec["correct"]) if ev else None
    return {**base,
            "is_baseline_model": False,
            "record_origin": as_str(rec["record_origin"]),
            "value": as_float(rec["forecast_confidence"]),
            "value_label": as_str(rec["forecast_regime"]),
            "unit": "probability",
            "lower": None, "upper": None, "band_unit": None,
            "is_evaluated": ev,
            "loss": (0.0 if correct else 1.0) if correct is not None else None,
            "loss_metric": "ZERO_ONE",
            "exceeded": None, "calib_ratio": None,
            "run_id": as_str(rec["run_id"]),
            "pipeline_version": as_str(rec["pipeline_version"]),
            "current_regime": as_str(rec["current_regime"]),
            "forecast_prob_bear": as_float(rec["forecast_prob_bear"]),
            "forecast_prob_normal": as_float(rec["forecast_prob_normal"]),
            "forecast_prob_bull": as_float(rec["forecast_prob_bull"]),
            "next_filtered_regime": as_str(rec["next_filtered_regime"]) if ev else None,
            "log_loss": as_float(rec["log_loss"]) if ev else None,
            "brier_score": as_float(rec["brier_score"]) if ev else None,
            "is_valid_for_metrics": bool(as_bool(rec["is_valid"]))}


def _regime_bench_props(rec: dict, base: dict, model_evaluated: bool) -> dict:
    hit = as_float(rec["persistence_hit"]) if model_evaluated else None
    return {**base,
            "is_baseline_model": True,
            "record_origin": None,
            "value": 1.0,
            "value_label": as_str(rec["current_regime"]),
            "unit": "probability",
            "lower": None, "upper": None, "band_unit": None,
            "is_evaluated": hit is not None,
            "loss": 1.0 - hit if hit is not None else None,
            "loss_metric": "ZERO_ONE",
            "exceeded": None, "calib_ratio": None,
            "run_id": None, "pipeline_version": None,
            "current_regime": as_str(rec["current_regime"]),
            "forecast_prob_bear": None, "forecast_prob_normal": None, "forecast_prob_bull": None,
            "next_filtered_regime": None, "log_loss": None, "brier_score": None, "is_valid_for_metrics": None}


def _regime_models(pairs: list[tuple[dict, dict | None]], report: GraphRunReport) -> dict[str, dict]:
    models: dict[str, dict] = {}
    for model, bench in pairs:
        mid = model["model_id"]
        if mid in models and models[mid]["ticker"] != model["ticker"]:
            report.issues.append(Issue("ERROR", "MODEL_TICKER_CONFLICT", REGIME, model["ticker"], None,
                                       f"{mid} aparece en {models[mid]['ticker']} y {model['ticker']}"))
            continue
        models.setdefault(mid, {"model_id": mid, "ticker": model["ticker"], "branch": REGIME,
                                "family": REGIME_FAMILY, "distribution": None, "window_years": None,
                                "is_baseline_model": False, "is_derived_benchmark": False})
        if bench is not None:
            bid = bench["model_id"]
            models.setdefault(bid, {"model_id": bid, "ticker": bench["ticker"], "branch": REGIME,
                                    "family": BENCH_METHOD[REGIME], "distribution": None, "window_years": None,
                                    "is_baseline_model": True, "is_derived_benchmark": True})
    return models


def _build_regime(analysis, calendar: TradingCalendar, scope: ScopeConfig, run_id: str,
                  report: GraphRunReport) -> RegimeRows:
    df = _apply_scope(analysis.price[PRICE_COLUMNS].copy(), REGIME, scope, report)
    pairs: list[tuple[dict, dict | None]] = []
    days: list[dict] = []
    for rec in df.to_dict("records"):
        ticker, made_on = rec["ticker"], as_date(rec["information_date"])
        ffd, evd = as_date(rec["forecast_for_date"]), as_date(rec["evaluation_date"])
        reported, source = (ffd, "forecast_for_date") if ffd is not None else (evd, "evaluation_date")
        destino = _destino(REGIME, ticker, made_on, reported, calendar, report)
        if destino is None:
            continue
        pv = as_str(rec["pipeline_version"])
        model = _regime_model_props(rec, _date_props(REGIME, ticker, made_on, destino, source, pv, pv,
                                                     "champion", run_id))
        if not _check(model, REGIME, report):
            continue
        method = BENCH_METHOD[REGIME]
        bench = _regime_bench_props(rec, _date_props(REGIME, ticker, made_on, destino, source,
                                                     benchmark_clave(method), benchmark_model_id(REGIME, ticker, method),
                                                     "benchmark", run_id), model["is_evaluated"])
        pairs.append((model, bench if _check(bench, REGIME, report) else None))
        days.append({"key": assetday_key(ticker, destino.target_canonico), "ticker": ticker,
                     "target_date": destino.target_canonico, "return_log_pct": None})
    same = sum(m["value_label"] == m["current_regime"] for m, _ in pairs)
    if pairs and same == len(pairs):
        report.issues.append(Issue("INFO", "MODEL_EQUALS_PERSISTENCE", REGIME, None, None,
                                   f"forecast_regime = current_regime en {same}/{len(pairs)} filas: "
                                   "toda arista evaluada contra persistence da TIE"))
    return _finish(REGIME, pairs, _regime_models(pairs, report), days, report)


# ═════════════════════════════════════════════════════════════════════════════
# API
# ═════════════════════════════════════════════════════════════════════════════
def _merge_assetdays(parts: list[list[dict]], report: GraphRunReport) -> list[dict]:
    days: dict[str, dict] = {}
    for part in parts:
        for d in part:
            cur = days.setdefault(d["key"], {"key": d["key"], "ticker": d["ticker"], "target_date": d["target_date"],
                                             "return_log_pct": None})
            ret = d["return_log_pct"]
            if ret is None:
                continue
            if cur["return_log_pct"] is None:
                cur["return_log_pct"] = ret
            elif abs(cur["return_log_pct"] - ret) > 1e-9:
                report.issues.append(Issue("WARNING", "ASSETDAY_RETURN_CONFLICT", VOL, d["ticker"], None,
                                           f"{d['key']}: return_log_pct {cur['return_log_pct']} vs {ret}; "
                                           "se conserva el primero"))
    issues = validate_contract(days.values(), "AssetDay", branch=BRANCH)
    report.issues.extend(issues)
    if _errors(issues):
        return []
    return [{"key": d["key"], "ticker": d["ticker"], "props": drop_nulls(d)} for d in days.values()]


def build_rows(analysis, calendar: TradingCalendar, scope: ScopeConfig, run_id: str) -> tuple[MarkovRows, GraphRunReport]:
    """Arma (sin escribir) las filas de markov_vol y markov_regime y el reporte con lo esperado para V1."""
    report = _new_report(run_id, len(analysis.vol), len(analysis.price))
    col_issues = (validate_columns(analysis.vol, VOL_COLUMNS, "MarkovAnalysis.vol", VOL)
                  + validate_columns(analysis.price, PRICE_COLUMNS, "MarkovAnalysis.price", REGIME))
    if col_issues:
        report.issues.extend(col_issues)
        return MarkovRows(), report

    vol = _build_vol(analysis, calendar, scope, run_id, report)
    regime = _build_regime(analysis, calendar, scope, run_id, report)
    return MarkovRows(
        vol_models=vol.models, vol_forecasts=vol.forecasts, vol_structure=vol.structure, vol_edges=vol.edges,
        regime_models=regime.models, regime_forecasts=regime.forecasts, regime_structure=regime.structure,
        regime_edges=regime.edges,
        assetdays=_merge_assetdays([vol.days if vol.forecasts else [], regime.days if regime.forecasts else []],
                                   report),
    ), report


def build_graph(run_id: str, driver, *, engine, calendar: TradingCalendar, scope: ScopeConfig,
                analysis=None, batch_size: int = 1000, database: str = "neo4j") -> GraphRunReport:
    """Carga markov_vol + markov_regime en Neo4j; un solo reporte con rows_source por sub-rama."""
    t0 = time.perf_counter()
    if analysis is None:
        from .markov_reporting import run_analysis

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
    for sub, fc, st in ((VOL, rows.vol_forecasts, rows.vol_structure),
                        (REGIME, rows.regime_forecasts, rows.regime_structure)):
        report.forecasts_written += write_batches(driver, database, CYPHER_FORECASTS[sub], fc, batch_size)
        write_batches(driver, database, CYPHER_STRUCTURE[sub], st, batch_size)
    for sub, edges in ((VOL, rows.vol_edges), (REGIME, rows.regime_edges)):
        report.edges_evaluated_against += write_batches(driver, database, CYPHER_EDGES[sub], edges, batch_size)

    sanity = read_query(driver, database, CYPHER_SANITY)
    n_bad = int(sanity[0]["n"]) if sanity else 0
    if n_bad:
        report.issues.append(Issue("ERROR", "STRUCTURE_INCOMPLETE", BRANCH, None, None,
                                   f"{n_bad} pronósticos Markov sin exactamente un AssetDay, Model y MADE_ON"))
    report.duration_s = time.perf_counter() - t0
    log.info("Markov: %d modelos · %d AssetDay · %d pronósticos · %d EVALUATED_AGAINST · %d errores · %d avisos · %.1fs",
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
