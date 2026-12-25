"""Tests de la rama ML del grafo (src/graph_ml.py).

* ``build_rows`` contra la base real (solo lectura vía ``run_analysis``); se salta si no hay conexión.
* ``build_graph`` con un driver falso: orden de escritura a–e y conteos, sin Neo4j.
* Carga real en Neo4j: solo si existe ``TEST_NEO4J_URI`` (+ ``TEST_NEO4J_USER``/``TEST_NEO4J_PASSWORD``,
  opcional ``TEST_NEO4J_DATABASE``). Esa base se BORRA entera: nunca apuntarla a la de producción.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import graph_ml  # noqa: E402
from src.graph_common import (  # noqa: E402
    benchmark_model_id,
    ensure_schema,
    load_calendar,
    load_scope,
    write_assets,
    write_sessions,
)

BASELINE_TICKERS = ("BAP", "MSFT", "NVDA")
RUN_ID = "test-ml"


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def scope():
    return load_scope()


@pytest.fixture(scope="module")
def calendario(scope, tmp_path_factory):
    path = scope.calendar_path()
    if not path.is_file():
        pytest.importorskip("exchange_calendars")
        spec = importlib.util.spec_from_file_location("generate_calendar", ROOT / "scripts" / "generate_calendar.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        rows, meta = gen.build_calendar_rows("XNYS", date(2026, 1, 1), date(2027, 12, 31))
        path = tmp_path_factory.mktemp("calendars") / "XNYS.csv"
        gen.write_calendar(rows, meta, path)
    return load_calendar(path, scope.ticker_calendars())


@pytest.fixture(scope="module")
def analysis():
    try:
        from src.common import get_engine
        from src.ml_reporting import run_analysis

        return run_analysis(get_engine())
    except Exception as exc:  # sin .env, sin red o sin base: no es un fallo del grafo
        pytest.skip(f"PostgreSQL no disponible: {type(exc).__name__}: {exc}")


@pytest.fixture(scope="module")
def built(analysis, calendario, scope):
    return graph_ml.build_rows(analysis, calendario, scope, RUN_ID)


def _codes(report):
    return Counter(i.code for i in report.issues)


# ═════════════════════════════════════════════════════════════════════════════
# build_rows (datos reales, sin Neo4j)
# ═════════════════════════════════════════════════════════════════════════════
def test_reporte_sin_errores(built):
    _, report = built
    errores = [i for i in report.issues if i.severity == "ERROR"]
    assert report.ok, errores[:5]
    assert sum(report.rows_excluded.values()) == 0


def test_conteos_de_pronosticos(analysis, built, scope):
    # Contra el run_analysis de la misma corrida, no contra literales: PostgreSQL crece todos los días.
    rows, report = built
    props = rows.forecast_props()
    modelo = [p for p in props if p["role"] != "benchmark"]
    rw = [p for p in props if p["role"] == "benchmark"]
    pares = analysis.forecasts[["ticker", "information_date"]].drop_duplicates()
    assert len(modelo) == len(analysis.forecasts) > 0
    assert len(rw) == len(pares)                                              # un random walk por (ticker, origen)
    assert {p["ticker"] for p in props} == set(scope.tickers_for("ml"))
    assert report.rows_source == {"ml": len(analysis.forecasts)}
    assert sum(report.expected.values()) == len(props)


def test_modelos(built):
    rows, _ = built
    ids = {m["model_id"] for m in rows.models}
    rw_ids = {i for i in ids if i.startswith("benchmark|ml|")}
    assert len(rw_ids) == 7
    assert rw_ids == {benchmark_model_id("ml", t, "random_walk")
                      for t in ("AAPL", "BAP", "GOOGL", "META", "MSFT", "NVDA", "ORCL")}
    assert ids == {p["model_id"] for p in rows.forecast_props()}             # ni modelos huérfanos ni faltantes
    assert len(ids) == len(rows.models)
    assert all(m["props"]["family"] for m in rows.models)


def test_a_lo_sumo_un_campeon(built):
    rows, _ = built
    champ = Counter((p["ticker"], p["made_on"]) for p in rows.forecast_props() if p["role"] == "champion")
    assert max(champ.values()) == 1


def test_campeones_baseline_empatan(built):
    rows, _ = built
    by_id = {p["id"]: p for p in rows.forecast_props()}
    edges = [e for e in rows.edges
             if by_id[e["from_id"]]["role"] == "champion" and by_id[e["from_id"]]["ticker"] in BASELINE_TICKERS
             and by_id[e["from_id"]]["is_evaluated"]]
    assert {by_id[e["from_id"]]["ticker"] for e in edges} == set(BASELINE_TICKERS)
    assert all(e["props"]["outcome"] == "TIE" and e["props"]["outcome_reason"] == "BASELINE_MODEL" for e in edges)
    nvda = [e for e in edges if by_id[e["from_id"]]["ticker"] == "NVDA"]
    assert nvda and all(e["props"]["outcome_raw"] == "TIE" for e in nvda)


def test_aristas_contra_el_random_walk(built):
    rows, _ = built
    by_id = {p["id"]: p for p in rows.forecast_props()}
    n_modelo = sum(p["role"] != "benchmark" for p in by_id.values())
    assert len(rows.edges) == n_modelo
    for e in rows.edges:
        f, b = by_id[e["from_id"]], by_id[e["to_id"]]
        assert b["role"] == "benchmark"
        assert (f["ticker"], f["made_on"], f["target_date"]) == (b["ticker"], b["made_on"], b["target_date"])
        if not f["is_evaluated"]:
            assert e["props"]["outcome"] == "PENDING"


def test_r9_sin_anomalias_de_fecha_en_ml(built):
    rows, report = built
    assert all(p["date_flags"] == [] for p in rows.forecast_props())
    codes = _codes(report)
    assert codes["REPORTED_MISMATCH"] == 0 and codes["REPORTED_MISSING"] == 0


def test_tipos_nativos(built):
    rows, _ = built
    for p in rows.forecast_props():
        assert type(p["made_on"]) is date and type(p["target_date"]) is date
        assert isinstance(p["is_evaluated"], bool) and isinstance(p["is_baseline_model"], bool)
        for k in ("value", "lower", "upper", "loss", "close_t"):
            assert p[k] is None or type(p[k]) is float
    for d in rows.assetdays:
        assert None not in d["props"].values()


def test_assetdays_un_cierre_por_dia(built):
    rows, _ = built
    keys = [d["key"] for d in rows.assetdays]
    assert len(keys) == len(set(keys))
    assert {s["assetday_key"] for s in rows.structure} == set(keys)


# ═════════════════════════════════════════════════════════════════════════════
# build_graph con un driver falso (orden y conteos)
# ═════════════════════════════════════════════════════════════════════════════
class _Record(dict):
    def data(self):
        return dict(self)


class _Result:
    def consume(self):
        return None


class _Tx:
    def __init__(self, log):
        self._log = log

    def run(self, cypher, **params):
        self._log.append((cypher, len(params.get("rows", []))))
        return _Result()


class _Session:
    def __init__(self, log):
        self._log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_write(self, fn, *args):
        return fn(_Tx(self._log), *args)


class FakeDriver:
    def __init__(self):
        self.writes: list[tuple[str, int]] = []
        self.reads: list[str] = []

    def session(self, database=None):
        return _Session(self.writes)

    def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
        self.reads.append(cypher)
        if "graph:precheck" in cypher:
            return [_Record(missing=[])], None, ["missing"]
        if "graph_ml:sanity" in cypher:
            return [_Record(n=0)], None, ["n"]
        return [], None, []


def test_build_graph_orden_y_conteos(analysis, built, calendario, scope):
    rows, _ = built
    driver = FakeDriver()
    report = graph_ml.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope,
                                  analysis=analysis, batch_size=100)
    assert report.ok
    orden = [graph_ml.CYPHER_MODELS, graph_ml.CYPHER_ASSETDAYS, graph_ml.CYPHER_FORECASTS,
             graph_ml.CYPHER_STRUCTURE, graph_ml.CYPHER_EVALUATED_AGAINST]
    vistos = [c for c, _ in driver.writes]
    assert [c for i, c in enumerate(vistos) if i == 0 or c != vistos[i - 1]] == orden
    totales = Counter()
    for c, n in driver.writes:
        totales[c] += n
        assert n <= 100
    assert totales[graph_ml.CYPHER_MODELS] == len(rows.models)
    assert totales[graph_ml.CYPHER_FORECASTS] == report.forecasts_written == len(rows.forecast_props())
    assert totales[graph_ml.CYPHER_EVALUATED_AGAINST] == report.edges_evaluated_against == len(rows.edges)
    assert len(rows.edges) == len(analysis.forecasts)                         # una arista por pronóstico del modelo
    assert report.assetdays_merged == len(rows.assetdays)
    assert any("graph_ml:sanity" in c for c in driver.reads)


def test_build_graph_corta_si_faltan_prerrequisitos(analysis, calendario, scope):
    class SinAssets(FakeDriver):
        def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
            if "graph:precheck_assets" in cypher:
                return [_Record(missing=["AAPL"])], None, ["missing"]
            return super().execute_query(cypher, parameters_, routing_, database_)

    driver = SinAssets()
    report = graph_ml.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert not report.ok and _codes(report)["MISSING_PREREQUISITE"] == 1
    assert driver.writes == []


# ═════════════════════════════════════════════════════════════════════════════
# Neo4j real (opcional)
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def neo4j_driver():
    uri = os.environ.get("TEST_NEO4J_URI")
    if not uri:
        pytest.skip("TEST_NEO4J_URI no definido: se omite la carga real en Neo4j")
    if uri == os.environ.get("NEO4J_URI"):
        pytest.fail("TEST_NEO4J_URI apunta a la misma base que NEO4J_URI; el test la borraría")
    neo4j = pytest.importorskip("neo4j")
    driver = neo4j.GraphDatabase.driver(uri, auth=(os.environ.get("TEST_NEO4J_USER", "neo4j"),
                                                   os.environ.get("TEST_NEO4J_PASSWORD", "")))
    driver.verify_connectivity()
    yield driver
    driver.close()


def _scalar(driver, db, cypher, **params):
    records, _, _ = driver.execute_query(cypher, parameters_=params, database_=db)
    return records[0][0]


def test_carga_real_en_neo4j(neo4j_driver, analysis, built, calendario, scope):
    rows, _ = built
    db = os.environ.get("TEST_NEO4J_DATABASE", "neo4j")
    neo4j_driver.execute_query("MATCH (n) DETACH DELETE n", database_=db)   # base de test: ~2 000 nodos
    ensure_schema(neo4j_driver, db)
    write_assets(neo4j_driver, db, scope)
    write_sessions(neo4j_driver, db, calendario, date(2026, 1, 1), date(2027, 12, 31))

    report = graph_ml.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope,
                                  analysis=analysis)
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"][:5]

    def conteos():
        return (_scalar(neo4j_driver, db, "MATCH (f:MLForecast) RETURN count(f)"),
                _scalar(neo4j_driver, db, "MATCH ()-[e:EVALUATED_AGAINST]->() RETURN count(e)"),
                _scalar(neo4j_driver, db, "MATCH (m:Model) RETURN count(m)"),
                _scalar(neo4j_driver, db, "MATCH (d:AssetDay) RETURN count(d)"))

    antes = conteos()
    assert antes == (len(rows.forecast_props()), len(rows.edges), len(rows.models), len(rows.assetdays))
    n_tickers = len(scope.tickers_for("ml"))
    assert _scalar(neo4j_driver, db, "MATCH (f:MLForecast) RETURN count(DISTINCT f.ticker)") == n_tickers
    assert _scalar(neo4j_driver, db, "MATCH (m:Model) WHERE m.model_id STARTS WITH 'benchmark|ml|' "
                                     "RETURN count(m)") == n_tickers
    assert _scalar(neo4j_driver, db, """
        MATCH (f:MLForecast {role: 'champion'})
        WITH f.ticker AS t, f.made_on AS m, count(*) AS n WHERE n > 1
        RETURN count(*)""") == 0
    assert _scalar(neo4j_driver, db, """
        MATCH (f:MLForecast {role: 'champion', is_evaluated: true})-[e:EVALUATED_AGAINST]->()
        WHERE f.ticker IN $t AND (e.outcome <> 'TIE' OR e.outcome_reason <> 'BASELINE_MODEL')
        RETURN count(e)""", t=list(BASELINE_TICKERS)) == 0
    # R9 restringida a ML: ningún pronóstico ML con fecha reportada distinta de la canónica
    assert _scalar(neo4j_driver, db, "MATCH (f:MLForecast) WHERE 'REPORTED_MISMATCH' IN f.date_flags "
                                     "RETURN count(f)") == 0
    assert _scalar(neo4j_driver, db, graph_ml.CYPHER_SANITY) == 0

    # idempotencia: una segunda corrida no duplica nada
    assert graph_ml.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope,
                                analysis=analysis).ok
    assert conteos() == antes
