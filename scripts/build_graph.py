"""Orquestador del grafo de ontología de Frontend_S (plan §7.1): reconstruye Neo4j desde PostgreSQL y valida.

    python scripts/build_graph.py [--output-dir output/graph] [--env-file RUTA] [--run-id ID]
                                  [--tickers AAPL,MSFT] [--database neo4j] [--quiet]

Lee ``NEO4J_URI``, ``NEO4J_USER``, ``NEO4J_PASSWORD`` (y opcionalmente ``NEO4J_DATABASE``) del entorno o de
``--env-file``. PostgreSQL se lee con ``src.common.get_engine()`` (``.env`` de siempre, solo lectura).

Pasos: run_analysis ×3 → rango de sesiones → esquema → :Run LOADING → borrado de todo salvo :Run →
:Session, :Asset, :Branch → ML → Markov → Volatilidad → IN_SCOPE → validaciones → HTML regenerado en
``<output-dir>/runs/<run_id>/html/<rama>/`` + conciliación Q5 → :Run PUBLISHED/FAILED → validation.json.

Códigos de salida: 0 sin ERROR (PUBLISHED) · 1 configuración, conexión o contrato antes de escribir ·
2 carga completa (o interrumpida) con algún ERROR (FAILED).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import graph_markov, graph_ml, graph_volatility  # noqa: E402
from src.graph_common import (  # noqa: E402
    CalendarError,
    GraphRunReport,
    Issue,
    ScopeConfig,
    TradingCalendar,
    as_date,
    ensure_schema,
    fin_de_ventana,
    load_calendar,
    load_scope,
    read_query,
    write_assets,
    write_batches,
    write_sessions,
)
from src.graph_validation import CheckedIssues, reconcile_kpis, report_json, run_validations  # noqa: E402

log = logging.getLogger("build_graph")

EXIT_OK, EXIT_CONFIG, EXIT_VALIDATION = 0, 1, 2
NEO4J_REQUIRED = ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")
VOL_HORIZON = 5                                   # el del index.html de Volatilidad (plan §3.2)
MODULES = (("ml", graph_ml), ("markov", graph_markov), ("volatility", graph_volatility))
SUB_BRANCHES = ("ml", "markov_vol", "markov_regime", "volatility")
CALENDAR_HELP = ("python scripts/generate_calendar.py --calendar XNYS --start 2026-01-01 --end 2027-12-31 "
                 "(debe cubrir desde el primer made_on hasta el último fin de ventana)")

CYPHER_RUN_EXISTS = "MATCH (r:Run {run_id: $run_id}) RETURN count(r) AS n"
CYPHER_RUN_SET = """MERGE (r:Run {run_id: $run_id})
SET r += $props"""
# Transacción implícita (auto-commit): CALL {} IN TRANSACTIONS no puede ir dentro de execute_query
CYPHER_WIPE = """MATCH (n) WHERE NOT n:Run
CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS"""
CYPHER_BRANCHES = """UNWIND $rows AS r
MERGE (b:Branch {id: r.id})
SET b.schema = r.schema, b.benchmark = r.benchmark"""
CYPHER_IN_SCOPE = """// build_graph:in_scope
MATCH (f:Forecast) WHERE f.role <> 'benchmark'
WITH f.ticker AS ticker, f.branch AS rama, min(f.made_on) AS first_made_on, max(f.made_on) AS last_made_on,
     min(f.target_date) AS first_target, max(f.target_date) AS last_target, count(*) AS n_forecasts
MATCH (a:Asset {ticker: ticker}), (b:Branch {id: rama})
MERGE (a)-[sc:IN_SCOPE]->(b)
SET sc.first_made_on = first_made_on, sc.last_made_on = last_made_on, sc.first_target = first_target,
    sc.last_target = last_target, sc.n_forecasts = n_forecasts
RETURN count(sc) AS n"""
CYPHER_TOTALS = """RETURN COUNT { (:Session) } AS sessions, COUNT { (:Asset) } AS assets, COUNT { (:Branch) } AS branches,
       COUNT { ()-[:IN_SCOPE]->() } AS in_scope, COUNT { (:Forecast) } AS forecasts, COUNT { (:Model) } AS models,
       COUNT { (:AssetDay) } AS assetdays, COUNT { ()-[:EVALUATED_AGAINST]->() } AS evaluated_against,
       COUNT { (:Run) } AS runs, COUNT { (n) WHERE n.ticker IN $excluded } AS excluded_nodes"""


class ConfigError(Exception):
    """Error antes de escribir en Neo4j (código de salida 1)."""


@dataclass
class RunOutcome:
    exit_code: int
    run_id: str
    status: str = "NOT_STARTED"
    reports: list[GraphRunReport] = field(default_factory=list)
    validation_issues: list[Issue] = field(default_factory=CheckedIssues)
    reconcile_issues: list[Issue] = field(default_factory=CheckedIssues)
    analyses: dict[str, Any] = field(default_factory=dict)
    run_dir: Path | None = None
    report_path: Path | None = None
    totals: dict[str, int] = field(default_factory=dict)


# ═════════════════════════════════════════════════════════════════════════════
# Configuración
# ═════════════════════════════════════════════════════════════════════════════
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reconstruye el grafo Neo4j desde PostgreSQL y lo valida.")
    p.add_argument("--output-dir", type=Path, default=ROOT / "output" / "graph",
                   help="raíz de salida; cada corrida escribe en <output-dir>/runs/<run_id>/ (default output/graph)")
    p.add_argument("--env-file", type=Path, default=None, help="archivo con NEO4J_* (si no, se leen del entorno)")
    p.add_argument("--run-id", default=None, help="id de la corrida (default graph_YYYYMMDDTHHMMSSZ, UTC)")
    p.add_argument("--quiet", action="store_true", help="solo advertencias, errores y la tabla final")
    p.add_argument("--tickers", default=None, help="subconjunto de tickers separados por coma (el resto queda excluido)")
    p.add_argument("--database", default=None, help="base de Neo4j (default NEO4J_DATABASE o 'neo4j')")
    return p.parse_args(argv)


def neo4j_settings(env_file: Path | None, database: str | None) -> dict[str, str]:
    """NEO4J_* del entorno; ``--env-file`` (si se pasa) tiene prioridad. No escribe nada en disco."""
    values = {k: v for k, v in os.environ.items() if k.startswith("NEO4J_")}
    if env_file is not None:
        if not env_file.is_file():
            raise ConfigError(f"--env-file {env_file} no existe")
        from dotenv import dotenv_values

        values.update({k: v for k, v in dotenv_values(env_file).items() if k.startswith("NEO4J_") and v})
    missing = [k for k in NEO4J_REQUIRED if not values.get(k)]
    if missing:
        raise ConfigError(f"faltan variables {', '.join(missing)} (entorno o --env-file)")
    values["NEO4J_DATABASE"] = database or values.get("NEO4J_DATABASE") or "neo4j"
    return values


def restrict_scope(scope: ScopeConfig, tickers: str | None) -> ScopeConfig:
    """``--tickers``: los no elegidos pasan a excluidos (TICKER_EXCLUDED en la carga, fuera de V2a y Q5)."""
    if not tickers:
        return scope
    wanted = {t.strip().upper() for t in tickers.split(",") if t.strip()}
    unknown = wanted - set(scope.all_tickers)
    if unknown:
        raise ConfigError(f"--tickers fuera de config/graph_scope.toml: {sorted(unknown)}")
    removed = set(scope.all_tickers) - wanted
    branches = {bid: dataclasses.replace(b, tickers=tuple(t for t in b.tickers if t in wanted))
                for bid, b in scope.branches.items()}
    return dataclasses.replace(scope, branches=branches, excluded_tickers=scope.excluded_tickers | removed)


def code_version() -> str:
    h = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("graph_*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("graph_%Y%m%dT%H%M%SZ")


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


# ═════════════════════════════════════════════════════════════════════════════
# Datos de origen (solo lectura en PostgreSQL)
# ═════════════════════════════════════════════════════════════════════════════
def run_analyses(engine) -> dict[str, Any]:
    from src.markov_reporting import run_analysis as markov_analysis
    from src.ml_reporting import run_analysis as ml_analysis
    from src.volatility_reporting import run_analysis as vol_analysis

    out = {}
    for key, fn, kwargs in (("ml", ml_analysis, {}), ("markov", markov_analysis, {}),
                            ("volatility", vol_analysis, {"horizon": VOL_HORIZON})):
        t0 = time.perf_counter()
        out[key] = fn(engine, **kwargs)
        log.info("run_analysis %-10s %.1fs", key, time.perf_counter() - t0)
    return out


def source_frames(analyses: dict[str, Any], scope: ScopeConfig) -> dict[str, Any]:
    """Filas en alcance de cada sub-rama con (ticker, made_on, h), con los mismos filtros que los módulos."""
    ml, mk, vol = analyses["ml"].forecasts, analyses["markov"], analyses["volatility"].forecasts
    frames = {
        "ml": ml.loc[ml["ticker"].isin(scope.tickers_for("ml")), ["ticker", "information_date"]],
        "markov_vol": mk.vol.loc[mk.vol["ticker"].isin(scope.tickers_for("markov_vol")), ["ticker", "information_date"]],
        "markov_regime": mk.price.loc[mk.price["ticker"].isin(scope.tickers_for("markov_regime")),
                                      ["ticker", "information_date"]],
    }
    keep = (vol["ticker"].isin(scope.tickers_for("volatility")) & vol["serie"].notna()
            & (vol["role"] != graph_volatility.ROLE_LONG_HISTORY))
    frames["volatility"] = vol.loc[keep, ["ticker", "forecast_origin", "horizon_days"]].rename(
        columns={"forecast_origin": "information_date"})
    return frames


def session_range(frames: dict[str, Any], calendar: TradingCalendar) -> tuple[date, date, dict[str, date]]:
    """(min made_on, max target_end_date canónico, data_as_of por sub-rama). CalendarError si no alcanza."""
    first: list[date] = []
    last: list[date] = []
    as_of: dict[str, date] = {}
    for sub, df in frames.items():
        if df.empty:
            continue
        cols = ["ticker", "horizon_days"] if "horizon_days" in df.columns else ["ticker"]
        latest = df.groupby(cols)["information_date"].max()
        first.append(as_date(df["information_date"].min()))
        as_of[sub] = as_date(df["information_date"].max())
        for key, made in latest.items():
            ticker, h = (key if isinstance(key, tuple) else (key, 1))
            target = calendar.for_ticker(ticker).next_session(as_date(made))
            last.append(fin_de_ventana(ticker, target, int(h), calendar))
    if not first:
        raise ConfigError("no hay pronósticos en alcance en ninguna rama")
    start, end = min(first), max(last)
    calendar.days_between(start, end)            # CALENDAR_TOO_SHORT si el CSV no cubre el rango
    return start, end, as_of


def expected_v5(analyses: dict[str, Any], scope: ScopeConfig) -> dict[str, int]:
    """Hueco esperado de V5 en markov_vol: evaluados con bench_vol nulo (plan §5.1)."""
    v = analyses["markov"].vol
    mask = v["ticker"].isin(scope.tickers_for("markov_vol")) & v["is_evaluated"].astype(bool) & v["bench_vol"].isna()
    return {"markov_vol": int(mask.sum())}


# ═════════════════════════════════════════════════════════════════════════════
# Escritura del orquestador
# ═════════════════════════════════════════════════════════════════════════════
def set_run(driver, db: str, run_id: str, props: dict[str, Any]) -> None:
    driver.execute_query(CYPHER_RUN_SET, parameters_={"run_id": run_id,
                                                      "props": {k: v for k, v in props.items() if v is not None}},
                         database_=db)


def wipe_graph(driver, db: str) -> None:
    with driver.session(database=db) as session:
        session.run(CYPHER_WIPE).consume()


def write_branches(driver, db: str, scope: ScopeConfig) -> int:
    rows = [{"id": b.id, "schema": b.schema, "benchmark": b.benchmark} for b in scope.branches.values()]
    return write_batches(driver, db, CYPHER_BRANCHES, rows)


def export_html(analyses: dict[str, Any], scope: ScopeConfig, html_dir: Path) -> list[Issue]:
    """Regenera los HTML con los ``export_reports()`` existentes, sin tocar output/ml|markov|volatility."""
    from src.markov_reporting import export_reports as markov_export
    from src.ml_reporting import export_reports as ml_export
    from src.volatility_reporting import export_reports as vol_export

    plan = (("ml", ml_export, list(scope.tickers_for("ml"))),
            ("markov", markov_export, sorted(set(scope.tickers_for("markov_vol")) | set(scope.tickers_for("markov_regime")))),
            ("volatility", vol_export, list(scope.tickers_for("volatility"))))
    issues: list[Issue] = []
    for key, export, tickers in plan:
        t0 = time.perf_counter()
        if not tickers:
            continue
        _, failed = export(analyses[key], html_dir / key, plotlyjs="cdn", tickers=tickers)
        for name, exc in failed:
            issues.append(Issue("WARNING", "HTML_EXPORT_FAILED", key, None, None, f"{name}: {exc}"))
        log.info("HTML %-10s %d activos · %d fallas · %.1fs", key, len(tickers), len(failed), time.perf_counter() - t0)
    return issues


# ═════════════════════════════════════════════════════════════════════════════
# Corrida
# ═════════════════════════════════════════════════════════════════════════════
def execute(args: argparse.Namespace, *, analyses: dict[str, Any] | None = None, engine=None) -> RunOutcome:
    """Corre el pipeline completo. ``analyses`` permite reutilizar los ``run_analysis()`` (tests)."""
    t_start = time.perf_counter()
    run_id = args.run_id or default_run_id()
    outcome = RunOutcome(EXIT_CONFIG, run_id)

    # — a) a d): configuración, conexión, alcance, calendario y datos de origen —
    try:
        settings = neo4j_settings(args.env_file, args.database)
        db = settings["NEO4J_DATABASE"]
        scope = restrict_scope(load_scope(), args.tickers)
        try:
            calendar = load_calendar(scope.calendar_path(), scope.ticker_calendars())
        except (FileNotFoundError, ValueError) as exc:
            raise ConfigError(f"calendario inválido o ausente ({exc}). Regenerarlo con: {CALENDAR_HELP}") from exc
    except ConfigError as exc:
        log.error("Configuración: %s", exc)
        return outcome

    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(settings["NEO4J_URI"], auth=(settings["NEO4J_USER"], settings["NEO4J_PASSWORD"]))
    try:
        try:
            driver.verify_connectivity()
            if read_query(driver, db, CYPHER_RUN_EXISTS, run_id=run_id)[0]["n"]:
                raise ConfigError(f"ya existe un :Run con run_id={run_id}; los :Run no se reemplazan")
        except ConfigError as exc:
            log.error("%s", exc)
            return outcome
        except Exception as exc:  # noqa: BLE001 - cualquier falla de conexión o autenticación
            log.error("No se pudo conectar a Neo4j (%s, base %s): %s", settings["NEO4J_URI"], db, exc)
            return outcome
        log.info("Neo4j %s · base %s · run_id %s", settings["NEO4J_URI"], db, run_id)

        try:
            if analyses is None:
                from src.common import get_engine

                engine = engine or get_engine()
                analyses = run_analyses(engine)
            outcome.analyses = analyses
            frames = source_frames(analyses, scope)
            start, end, as_of = session_range(frames, calendar)
        except CalendarError as exc:
            log.error("Calendario: %s. Regenerarlo con: %s", exc, CALENDAR_HELP)
            return outcome
        except ConfigError as exc:
            log.error("%s", exc)
            return outcome
        except Exception as exc:  # noqa: BLE001 - PostgreSQL o run_analysis: nada se escribió todavía
            log.exception("Fallo leyendo PostgreSQL / run_analysis: %s", exc)
            return outcome
        log.info("Rango de sesiones %s → %s (%d días)", start, end, (end - start).days + 1)

        run_dir = args.output_dir / "runs" / run_id
        report_path = run_dir / "validation.json"
        outcome.run_dir, outcome.report_path = run_dir, report_path

        # — e) y f): esquema y :Run en LOADING (fallar aquí todavía no tocó los datos) —
        try:
            ensure_schema(driver, db)
            set_run(driver, db, run_id, {
                "status": "LOADING", "started_at": datetime.now(timezone.utc), "code_version": code_version(),
                "calendar_source": calendar.calendar_source, "calendar_generated_at": calendar.calendar_generated_at,
                **{f"data_as_of_{sub}": as_of.get(sub) for sub in SUB_BRANCHES},
                "n_forecasts": 0, "n_errors": 0, "n_warnings": 0, "report_path": _rel(report_path)})
        except Exception as exc:  # noqa: BLE001
            log.exception("No se pudo preparar el esquema o el :Run: %s", exc)
            return outcome

        outcome.exit_code = EXIT_VALIDATION
        outcome.status = "FAILED"
        try:
            _load_and_validate(driver, db, run_id, scope, calendar, analyses, engine, start, end, run_dir, outcome)
        except Exception as exc:  # noqa: BLE001 - la carga quedó a medias: FAILED, código 2
            log.exception("Corrida interrumpida: %s", exc)
            outcome.validation_issues.append(Issue("ERROR", "RUN_ABORTED", "graph", None, None,
                                                   f"{type(exc).__name__}: {exc}"))
        _finish(driver, db, run_id, scope, outcome)
    finally:
        driver.close()
    print_summary(outcome, time.perf_counter() - t_start)
    return outcome


def _load_and_validate(driver, db: str, run_id: str, scope: ScopeConfig, calendar: TradingCalendar,
                       analyses: dict[str, Any], engine, start: date, end: date, run_dir: Path,
                       outcome: RunOutcome) -> None:
    # — g) borrado de todo salvo :Run —
    t0 = time.perf_counter()
    wipe_graph(driver, db)
    log.info("Grafo vaciado (salvo :Run) en %.1fs", time.perf_counter() - t0)

    # — h) a j): :Session, :Asset, :Branch —
    n_ses = write_sessions(driver, db, calendar, start, end)
    n_ast = write_assets(driver, db, scope)
    n_br = write_branches(driver, db, scope)
    log.info("%d :Session · %d :Asset · %d :Branch", n_ses, n_ast, n_br)

    # — k) ramas en orden; un ERROR corta las siguientes —
    for key, module in MODULES:
        report = module.build_graph(run_id, driver, engine=engine, calendar=calendar, scope=scope,
                                    analysis=analyses[key], database=db)
        outcome.reports.append(report)
        log.info("Rama %-10s %d pronósticos · %d aristas · %d errores · %.1fs", key, report.forecasts_written,
                 report.edges_evaluated_against, report.count("ERROR"), report.duration_s)
        if not report.ok:
            log.error("La rama %s terminó con ERROR; no se cargan las siguientes", key)
            return

    # — l) IN_SCOPE desde los pronósticos cargados —
    n_scope = read_query_write(driver, db, CYPHER_IN_SCOPE)
    log.info("%d aristas IN_SCOPE", n_scope)

    # — m) validaciones —
    set_run(driver, db, run_id, {"status": "VALIDATING"})
    outcome.validation_issues = run_validations(driver, db, run_id, outcome.reports, calendar, scope,
                                                expected_v5=expected_v5(analyses, scope))

    # — n) HTML regenerado + conciliación Q5 —
    html_dir = run_dir / "html"
    export_issues = export_html(analyses, scope, html_dir)
    outcome.reconcile_issues = reconcile_kpis(driver, db, run_id, analyses, html_dir, scope, vol_horizon=VOL_HORIZON)
    outcome.reconcile_issues.extend(export_issues)


def read_query_write(driver, db: str, cypher: str) -> int:
    records, _, _ = driver.execute_query(cypher, database_=db)
    return int(records[0]["n"]) if records else 0


def _all_issues(outcome: RunOutcome) -> list[Issue]:
    return ([i for rep in outcome.reports for i in rep.issues] + list(outcome.validation_issues)
            + list(outcome.reconcile_issues))


def _finish(driver, db: str, run_id: str, scope: ScopeConfig, outcome: RunOutcome) -> None:
    """o) y p): :Run final y validation.json (también si la corrida se interrumpió)."""
    issues = _all_issues(outcome)
    n_err = sum(i.severity == "ERROR" for i in issues)
    n_warn = sum(i.severity == "WARNING" for i in issues)
    published = len(outcome.reports) == len(MODULES) and n_err == 0      # RUN_ABORTED es ERROR
    outcome.status = "PUBLISHED" if published else "FAILED"
    outcome.exit_code = EXIT_OK if published else EXIT_VALIDATION
    as_of = {f"data_as_of_{sub}": d for rep in outcome.reports for sub, d in rep.data_as_of.items()}
    try:
        outcome.totals = read_query(driver, db, CYPHER_TOTALS, excluded=sorted(scope.excluded_tickers))[0]
        set_run(driver, db, run_id, {"status": outcome.status, "finished_at": datetime.now(timezone.utc),
                                     "n_forecasts": int(outcome.totals["forecasts"]), "n_errors": n_err,
                                     "n_warnings": n_warn, **as_of})
    except Exception as exc:  # noqa: BLE001 - el JSON se escribe igual
        log.exception("No se pudo actualizar el :Run %s: %s", run_id, exc)
        outcome.status, outcome.exit_code = "FAILED", EXIT_VALIDATION
    if outcome.report_path is not None:
        report_json(run_id, outcome.status, outcome.reports, outcome.validation_issues, outcome.reconcile_issues,
                    outcome.report_path)


# ═════════════════════════════════════════════════════════════════════════════
# q) Tabla final
# ═════════════════════════════════════════════════════════════════════════════
def print_summary(outcome: RunOutcome, elapsed: float) -> None:
    checks = list(getattr(outcome.validation_issues, "checks", [])) + list(getattr(outcome.reconcile_issues, "checks", []))
    lines = ["", f"Corrida {outcome.run_id} · {outcome.status} · código de salida {outcome.exit_code} · {elapsed:.0f}s"]
    if outcome.reports:
        lines.append(f"{'rama':<11}{'ok':<4}{'pronósticos':>12}{'aristas':>9}{'AssetDay':>9}{'errores':>8}"
                     f"{'avisos':>8}{'seg':>7}  data_as_of")
        for rep in outcome.reports:
            lines.append(f"{rep.branch:<11}{'sí' if rep.ok else 'NO':<4}{rep.forecasts_written:>12}"
                         f"{rep.edges_evaluated_against:>9}{rep.assetdays_merged:>9}{rep.count('ERROR'):>8}"
                         f"{rep.count('WARNING'):>8}{rep.duration_s:>7.1f}  "
                         f"{', '.join(f'{k} {v}' for k, v in rep.data_as_of.items())}")
    if checks:
        lines.append(f"{'check':<14}{'severidad':<10}{'pasa':<9}{'filas':>6}  detalle")
        for c in checks:
            passed = "omitido" if c.passed is None else ("sí" if c.passed else "NO")
            lines.append(f"{c.id:<14}{c.severity:<10}{passed:<9}{c.n_rows:>6}  {c.detail}")
    if outcome.totals:
        t = outcome.totals
        lines.append(f"Grafo: {t['sessions']} :Session · {t['assets']} :Asset · {t['branches']} :Branch · "
                     f"{t['in_scope']} IN_SCOPE · {t['forecasts']} :Forecast · {t['models']} :Model · "
                     f"{t['assetdays']} :AssetDay · {t['evaluated_against']} EVALUATED_AGAINST · {t['runs']} :Run · "
                     f"{t['excluded_nodes']} nodos de tickers excluidos")
    issues = _all_issues(outcome)
    lines.append(f"Issues: {sum(i.severity == 'ERROR' for i in issues)} ERROR · "
                 f"{sum(i.severity == 'WARNING' for i in issues)} WARNING · {sum(i.severity == 'INFO' for i in issues)} INFO")
    if outcome.report_path is not None:
        lines.append(f"Reporte: {_rel(outcome.report_path)}")
    print("\n".join(lines), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("neo4j").setLevel(logging.ERROR)          # avisos de deprecación del servidor
    return execute(args).exit_code


if __name__ == "__main__":
    sys.exit(main())
