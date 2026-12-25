"""Tests de las validaciones, la conciliación Q5 y el orquestador (src/graph_validation.py, scripts/build_graph.py).

* Sin red: archivos de consultas, parser del HTML, tolerancias, fail-fast de V1 y validation.json.
* Con un Neo4j de prueba (``TEST_NEO4J_URI``, ``TEST_NEO4J_USER``, ``TEST_NEO4J_PASSWORD``,
  ``TEST_NEO4J_DATABASE``) y PostgreSQL (solo lectura): corre ``build_graph.py`` dos veces (idempotencia), verifica
  la lista de chequeo del plan §7.2, concilia contra HTML en tmp y termina con el grafo VACÍO. Esa base se BORRA.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import graph_validation as gval  # noqa: E402
from src.graph_common import GraphRunReport, Issue, load_calendar, load_scope  # noqa: E402

VALIDATION_IDS = ("v1", "v2a", "v2b", "s1", "v3a", "v3b", "v3c", "v4", "v5", "v7", "r8a", "r8b", "r9", "r10")
QUERY_IDS = ("q1", "q2", "q3", "q4", "q5")


def _load_build_graph():
    spec = importlib.util.spec_from_file_location("build_graph", ROOT / "scripts" / "build_graph.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                        # dataclass lo necesita al ejecutar el módulo
    spec.loader.exec_module(mod)
    return mod


bg = _load_build_graph()


# ═════════════════════════════════════════════════════════════════════════════
# Sin red
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("name", VALIDATION_IDS + QUERY_IDS)
def test_archivos_de_consulta(name):
    folder = gval.QUERIES_DIR if name.startswith("q") else gval.VALIDATIONS_DIR
    raw = (folder / f"{name}.cypher").read_text(encoding="utf-8")
    assert raw.startswith("//") and "Parámetro" in raw.splitlines()[0] + raw.splitlines()[1]
    cypher = gval.load_query(name)
    assert cypher and not cypher.endswith(";") and "RETURN" in cypher


def test_severidades_del_plan():
    assert set(gval.SEVERITY) == set(VALIDATION_IDS)
    assert {k for k, v in gval.SEVERITY.items() if v == "WARNING"} == {"v7", "r8b", "r9"}
    assert {k for k, v in gval.SEVERITY.items() if v == "INFO"} == {"r10"}


@pytest.mark.parametrize("text,expected", [
    ("12.34%", (12.34, 2)), ("+12.3%", (12.3, 1)), ("-1.2 pp", (-1.2, 1)), ("0.95", (0.95, 2)),
    ("3.0 pp", (3.0, 1)), ("—", (None, 0)), ("", (None, 0)), (None, (None, 0)), ("7%", (7.0, 0)),
])
def test_parse_display(text, expected):
    assert gval.parse_display(text) == expected


def test_tolerancia_html():
    assert gval._html_ok(1.234999, 1.23, 2, 1.0) and not gval._html_ok(1.236, 1.23, 2, 1.0)
    assert gval._html_ok(0.1234, 12.3, 1, 100.0)            # '+.1%' muestra fracción × 100
    assert gval._html_ok(None, None, 0, 1.0) and not gval._html_ok(None, 1.0, 1, 1.0)


def _fmt(v, spec, suffix=""):
    from src.common import fmt

    return fmt(v, spec, suffix)


@pytest.fixture()
def mini(tmp_path):
    """Análisis mínimos + HTML con el mismo formato que los index.html reales."""
    scope = SimpleNamespace(tickers_for=lambda r: {"ml": ("AAA",), "markov_vol": ("AAA",), "markov_regime": ("AAA",),
                                                   "volatility": ("AAA",)}[r])
    ml = SimpleNamespace(champion=pd.DataFrame({"MAPE_%": [1.23456], "skill_vs_RW": [-0.04321], "n": [10]},
                                               index=pd.Index(["AAA"], name="ticker")))
    mk = SimpleNamespace(
        vol_summary=pd.DataFrame({"calibración_r2/σ2": [0.987], "excedencias_1.96σ_%": [5.55], "n_evaluadas": [20]},
                                 index=["AAA"]),
        price_summary=pd.DataFrame({"exactitud_%": [61.25], "n_válidas": [8]}, index=["AAA"]))
    vol = SimpleNamespace(horizon=5,
                          summary=pd.DataFrame({"MAE_pp": [3.21], "ME_pp": [-0.44], "calibración_RV/σ2": [1.005],
                                                "excedencias_%": [math.nan]}, index=["AAA"]),
                          by_horizon=pd.DataFrame({"n_evaluables": [30]},
                                                  index=pd.MultiIndex.from_tuples([("AAA", 5)])))
    (tmp_path / "ml" / "reportes_por_activo").mkdir(parents=True)
    (tmp_path / "markov" / "reportes_por_activo").mkdir(parents=True)
    (tmp_path / "volatility").mkdir(parents=True)
    (tmp_path / "ml/reportes_por_activo/index.html").write_text(
        "<table><tr><th>Activo</th><th>Modelo campeón</th><th>MAPE</th><th>Skill vs RW</th><th>Drift</th></tr>"
        f"<tr><td><a href='AAA.html'><b>AAA</b></a></td><td>m</td><td>{_fmt(1.23456, '.2f', '%')}</td>"
        f"<td>{_fmt(-0.04321, '+.1%')}</td><td>x</td></tr></table>", encoding="utf-8")
    (tmp_path / "markov/reportes_por_activo/index.html").write_text(
        "<table><tr><th>Activo</th><th>r²/σ² (ideal 1)</th><th>Excedencias (obj. 5%)</th><th>vs vol. histórica 20d</th>"
        "<th>Exactitud régimen precio</th><th>Cambios de precio acertados</th></tr>"
        f"<tr><td><b>AAA</b></td><td>{_fmt(0.987, '.2f')}</td><td>{_fmt(5.55, '.1f', '%')}</td><td>x</td>"
        f"<td>{_fmt(61.25, '.1f', '%')}</td><td>1/2</td></tr></table>", encoding="utf-8")
    (tmp_path / "volatility/index.html").write_text(
        "<ul><li>g.html</li></ul><table><tr><th>Activo</th><th>Modelo campeón</th><th>MAE</th><th>Sesgo (ME)</th>"
        "<th>RV/σ² (ideal 1)</th><th>Excedencias (obj. 5%)</th><th>Calibración</th></tr>"
        f"<tr><td><b>AAA</b></td><td>m</td><td>{_fmt(3.21, '.1f', ' pp')}</td><td>{_fmt(-0.44, '+.1f', ' pp')}</td>"
        f"<td>{_fmt(1.005, '.2f')}</td><td>{_fmt(math.nan, '.1f', '%')}</td><td>x</td></tr></table>",
        encoding="utf-8")
    q5 = [("ml", "MAPE_%", 1.23456, 10), ("ml", "skill_vs_RW", -0.04321, 10),
          ("markov_vol", "calibración_r2/σ2", 0.987, 20), ("markov_vol", "excedencias_1.96σ_%", 5.55, 20),
          ("markov_regime", "exactitud_%", 61.25, 8), ("volatility", "MAE_pp", 3.21, 30),
          ("volatility", "ME_pp", -0.44, 30), ("volatility", "calibración_RV/σ2", 1.005, 30),
          ("volatility", "excedencias_%", None, 30)]
    return SimpleNamespace(scope=scope, analyses={"ml": ml, "markov": mk, "volatility": vol}, html=tmp_path,
                           q5=[{"rama": r, "activo": "AAA", "indicador": k, "valor": v, "n": n} for r, k, v, n in q5])


class _Record(dict):
    def data(self):
        return dict(self)


class Q5Driver:
    def __init__(self, rows):
        self.rows = rows

    def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
        assert "Q5" in cypher and parameters_ == {"h": 5}
        return [_Record(r) for r in self.rows], None, []


def test_reconcile_sintetico_cuadra(mini):
    out = gval.reconcile_kpis(Q5Driver(mini.q5), "neo4j", "t", mini.analyses, mini.html, mini.scope)
    assert [i for i in out if i.severity == "ERROR"] == []
    assert [(c.id, c.passed) for c in out.checks] == [("q5_dataframe", True), ("q5_html", True)]


def test_reconcile_detecta_diferencias(mini):
    rows = [dict(r) for r in mini.q5]
    rows[0]["valor"] += 1e-6                                     # MAPE: grafo ≠ DataFrame (y dentro del redondeo HTML)
    for r in rows:
        if r["rama"] == "volatility":
            r["n"] = 29                                           # n de Volatilidad
    out = gval.reconcile_kpis(Q5Driver(rows), "neo4j", "t", mini.analyses, mini.html, mini.scope)
    codes = Counter(i.code for i in out if i.severity == "ERROR")
    assert codes == {"Q5_MISMATCH": 1, "Q5_N_MISMATCH": 1}
    detail = next(i.detail for i in out if i.code == "Q5_MISMATCH")
    assert "AAA" in detail and "MAPE_%" in detail and "HTML='1.23%'" in detail and "n grafo=10" in detail
    path = mini.html / "volatility/index.html"
    path.write_text(path.read_text(encoding="utf-8").replace("3.2 pp", "3.3 pp"), encoding="utf-8")
    out = gval.reconcile_kpis(Q5Driver(mini.q5), "neo4j", "t", mini.analyses, mini.html, mini.scope)
    assert [(i.code, i.ticker) for i in out if i.severity == "ERROR"] == [("Q5_MISMATCH", "AAA")]
    assert dict((c.id, c.passed) for c in out.checks) == {"q5_dataframe": True, "q5_html": False}


class EmptyDriver:
    """Grafo vacío: todas las consultas devuelven 0 filas."""

    def __init__(self):
        self.seen = []

    def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
        self.seen.append(cypher.splitlines()[0])
        return [], None, []


def _report(expected):
    return GraphRunReport(run_id="t", branch="ml", rows_source={"ml": 1}, rows_excluded={}, expected=expected,
                          forecasts_written=0, edges_evaluated_against=0, assetdays_merged=0, data_as_of={})


def test_v1_fail_fast_y_json(tmp_path):
    scope, driver = load_scope(), EmptyDriver()
    calendar = load_calendar(scope.calendar_path(), scope.ticker_calendars())
    out = gval.run_validations(driver, "neo4j", "t", [_report({("ml", "AAPL", "champion"): 3})], calendar, scope)
    checks = {c.id: c for c in out.checks}
    assert checks["v1"].passed is False and [c for c in gval.STRUCTURAL if checks[c].passed is not None] == []
    assert not any(line.startswith(("// V2", "// V3", "// V4", "// V5", "// S1")) for line in driver.seen)
    assert any(i.severity == "ERROR" and i.code == "V1" for i in out)
    path = gval.report_json("t", "FAILED", [_report({})], out, gval.CheckedIssues(), tmp_path / "validation.json")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert set(doc) >= {"run_id", "status", "checks", "issues", "generated_at"} and doc["status"] == "FAILED"
    assert {"id", "severity", "passed", "n_rows", "sample"} <= set(doc["checks"][0])
    assert next(c for c in doc["checks"] if c["id"] == "v1")["passed"] is False


def test_report_json_serializa_fechas(tmp_path):
    rep = _report({})
    rep.issues.append(Issue("WARNING", "REPORTED_MISMATCH", "markov_regime", "MSFT", date(2026, 10, 13), "x"))
    chk = gval.CheckedIssues([], [gval.CheckResult("r9", "WARNING", False, 1, [{"made_on": date(2026, 10, 13)}])])
    doc = json.loads(gval.report_json("t", "PUBLISHED", [rep], chk, gval.CheckedIssues(),
                                      tmp_path / "v.json").read_text(encoding="utf-8"))
    assert doc["issues"][0]["made_on"] == "2026-10-13" and doc["issues"][0]["source"] == "load:ml"
    assert doc["checks"][0]["sample"] == [{"made_on": "2026-10-13"}]


def test_cli_sin_credenciales(monkeypatch, tmp_path, capsys):
    for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    assert bg.main(["--output-dir", str(tmp_path), "--quiet"]) == 1
    assert not (tmp_path / "runs").exists()


def test_restrict_scope():
    scope = load_scope()
    sub = bg.restrict_scope(scope, "aapl,MSFT")
    assert set(sub.all_tickers) == {"AAPL", "MSFT"} and "NVDA" in sub.excluded_tickers
    with pytest.raises(bg.ConfigError):
        bg.restrict_scope(scope, "BTC-USD")


# ═════════════════════════════════════════════════════════════════════════════
# Neo4j real + PostgreSQL (opcional)
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def neo4j_env():
    uri = os.environ.get("TEST_NEO4J_URI")
    if not uri:
        pytest.skip("TEST_NEO4J_URI no definido: se omite la corrida real del orquestador")
    if uri == os.environ.get("NEO4J_URI"):
        pytest.fail("TEST_NEO4J_URI apunta a la misma base que NEO4J_URI; el test la borraría")
    pytest.importorskip("neo4j")
    return {"NEO4J_URI": uri, "NEO4J_USER": os.environ.get("TEST_NEO4J_USER", "neo4j"),
            "NEO4J_PASSWORD": os.environ.get("TEST_NEO4J_PASSWORD", ""),
            "NEO4J_DATABASE": os.environ.get("TEST_NEO4J_DATABASE", "neo4j")}


@pytest.fixture(scope="module")
def driver(neo4j_env):
    from neo4j import GraphDatabase

    drv = GraphDatabase.driver(neo4j_env["NEO4J_URI"], auth=(neo4j_env["NEO4J_USER"], neo4j_env["NEO4J_PASSWORD"]))
    drv.verify_connectivity()
    yield drv
    drv.close()


def _rows(drv, db, cypher, **params):
    records, _, _ = drv.execute_query(cypher, parameters_=params, database_=db)
    return [r.data() for r in records]


@pytest.fixture(scope="module")
def runs(neo4j_env, driver, tmp_path_factory):
    """Dos corridas seguidas del orquestador (la segunda reutiliza los run_analysis)."""
    try:
        from src.common import get_engine

        engine = get_engine()
        analyses = bg.run_analyses(engine)
    except Exception as exc:  # sin .env o sin base: no es un fallo del grafo
        pytest.skip(f"PostgreSQL no disponible: {type(exc).__name__}: {exc}")
    db = neo4j_env["NEO4J_DATABASE"]
    out_dir = tmp_path_factory.mktemp("graph_out")
    outcomes, snapshots = [], []
    with pytest.MonkeyPatch.context() as mp:                # credenciales solo en el entorno del proceso
        for k, v in neo4j_env.items():
            mp.setenv(k, v)
        for i in (1, 2):
            args = bg.parse_args(["--output-dir", str(out_dir), "--run-id", f"graph_test_run{i}", "--quiet"])
            outcomes.append(bg.execute(args, analyses=analyses, engine=engine))
            snapshots.append({"v1": _rows(driver, db, gval.load_query("v1")),
                              "q5": _rows(driver, db, gval.load_query("q5"), h=5)})
    return SimpleNamespace(outcomes=outcomes, snapshots=snapshots, analyses=analyses, db=db, out_dir=out_dir)


def _checks(outcome):
    return {c.id: c for c in outcome.validation_issues.checks + outcome.reconcile_issues.checks}


V7_UMBRAL = 0.0005                                          # 5 pb, el mismo de queries/validations/v7.cypher


@pytest.fixture(scope="module")
def esperado(runs):
    """Totales esperados desde ``build_rows`` sobre los MISMOS run_analysis de la corrida (no literales)."""
    from src import graph_markov, graph_ml, graph_volatility

    scope = load_scope()
    calendar = load_calendar(scope.calendar_path(), scope.ticker_calendars())
    ml, _ = graph_ml.build_rows(runs.analyses["ml"], calendar, scope, "esperado")
    mk, _ = graph_markov.build_rows(runs.analyses["markov"], calendar, scope, "esperado")
    vol, _ = graph_volatility.build_rows(runs.analyses["volatility"], calendar, scope, "esperado")
    props = ml.forecast_props() + mk.forecast_props() + vol.forecast_props()
    pct = {d["key"]: d["props"]["return_log_pct"] for d in mk.assetdays if "return_log_pct" in d["props"]}
    lv = {d["key"]: d["props"]["return_log_vol"] for d in vol.assetdays if "return_log_vol" in d["props"]}
    price = runs.analyses["markov"].price
    price = price[price["ticker"].isin(scope.tickers_for("markov_regime"))]
    sin_fecha = price["forecast_for_date"].isna() & price["evaluation_date"].isna()
    start, end = min(p["made_on"] for p in props), max(p["target_end_date"] for p in props)
    return SimpleNamespace(
        forecasts=len(props),
        por_rama=Counter(p["branch"] for p in props),
        models=len(ml.models) + len(mk.models) + len(vol.models),
        assetdays=len({d["key"] for d in ml.assetdays + mk.assetdays + vol.assetdays}),
        sessions=len(calendar.days_between(start, end)),
        v5_markov_vol=bg.expected_v5(runs.analyses, scope)["markov_vol"],   # a.vol[bench_vol.isna()] evaluados
        v7={k for k in pct.keys() & lv.keys() if abs(pct[k] / 100.0 - lv[k]) > V7_UMBRAL},
        r10=int(sin_fecha.sum()), r10_origen=Counter(price.loc[sin_fecha, "record_origin"]),
        q5=2 * len(scope.tickers_for("ml")) + 2 * len(scope.tickers_for("markov_vol"))
           + len(scope.tickers_for("markov_regime")) + 4 * len(scope.tickers_for("volatility")),
    )


def test_corridas_publicadas(runs, driver, esperado):
    for o in runs.outcomes:
        assert o.exit_code == 0 and o.status == "PUBLISHED", [i for i in o.validation_issues if i.severity == "ERROR"]
        doc = json.loads(o.report_path.read_text(encoding="utf-8"))
        assert doc["status"] == "PUBLISHED" and doc["run_id"] == o.run_id
    run_nodes = {r["id"]: r for r in _rows(driver, runs.db, """
        MATCH (r:Run) WHERE r.run_id STARTS WITH 'graph_test_run'
        RETURN r.run_id AS id, r.status AS status, r.n_errors AS e, r.n_forecasts AS n, r.report_path AS path,
               r.code_version AS cv, r.data_as_of_ml AS ml, r.finished_at IS NOT NULL AS fin""")}
    assert set(run_nodes) == {"graph_test_run1", "graph_test_run2"}           # el borrado no toca los :Run
    for r in run_nodes.values():
        assert r["status"] == "PUBLISHED" and r["e"] == 0 and r["n"] == esperado.forecasts and r["fin"]
        assert len(r["cv"]) == 64 and r["path"].endswith("validation.json")


def test_esquema_online(runs, driver):
    cons = _rows(driver, runs.db, "SHOW CONSTRAINTS YIELD name RETURN name")
    idx = _rows(driver, runs.db, "SHOW INDEXES YIELD name, type, state, owningConstraint "
                                 "WHERE type <> 'LOOKUP' AND owningConstraint IS NULL RETURN name, state")
    assert {c["name"] for c in cons} >= {"asset_ticker", "session_date", "assetday_key", "model_id", "forecast_id",
                                        "branch_id", "run_id"}
    assert {i["name"] for i in idx} == {"forecast_lookup", "forecast_made_on", "forecast_role", "assetday_lookup",
                                       "session_trading"}
    assert all(i["state"] == "ONLINE" for i in idx)


def test_totales_del_grafo(runs, esperado):
    t = runs.outcomes[-1].totals
    assert (t["assets"], t["branches"], t["in_scope"], t["excluded_nodes"]) == (16, 4, 45, 0)   # config, no datos
    assert (t["forecasts"], t["models"], t["assetdays"], t["sessions"]) == (
        esperado.forecasts, esperado.models, esperado.assetdays, esperado.sessions)


def test_valores_de_los_checks(runs, driver, esperado):
    c = _checks(runs.outcomes[-1])
    assert all(c[k].passed for k in ("v1", "v2a", "v2b", "s1", "v3a", "v3b", "v3c", "v4", "v5", "r8a", "r10",
                                     "q5_dataframe", "q5_html"))
    n = esperado.forecasts
    assert f"grafo {n} · esperado {n}" in c["v1"].detail
    for rama in ("ml", "markov_vol", "markov_regime", "volatility"):
        assert f"'{rama}': {esperado.por_rama[rama]}" in c["v1"].detail
    assert "16 Asset · 4 Branch · 45 IN_SCOPE" in c["v2a"].detail
    gap = esperado.v5_markov_vol
    assert f"markov_vol {gap} (esperado {gap}) · otras ramas 0" in c["v5"].detail
    # V7 log vs log: diferencias reales de fuente entre Markov y Volatilidad. WARNING: no impide publicar.
    # La consulta ya no tiene LIMIT: n_rows es la cantidad real y tiene que coincidir con lo que dan los build_rows
    # (return_log_pct/100 vs return_log_vol de la misma corrida), y hay una Issue por fila.
    v7_rows = _rows(driver, runs.db, gval.load_query("v7"))
    claves = {r["clave"] for r in v7_rows}
    assert len(claves) == len(v7_rows) and claves == esperado.v7
    v7 = [json.loads(i.detail) for i in runs.outcomes[-1].validation_issues if i.code == "V7"]
    assert c["v7"].severity == "WARNING" and c["v7"].n_rows == len(esperado.v7)
    assert c["v7"].n_rows == len(v7) and {r["clave"] for r in v7} == esperado.v7
    assert c["v7"].n_rows < gval.ISSUES_PER_CHECK                           # si se acerca al tope, subirlo
    assert "tope LIMIT" not in c["v7"].detail
    por_ticker = Counter(k.split("|")[0] for k in esperado.v7)
    assert str(dict(sorted(por_ticker.items()))) in c["v7"].detail
    assert c["r8b"].n_rows == 2 and {r["activo"] for r in c["r8b"].sample} == {"MSFT", "NVDA"}
    assert c["r9"].n_rows == 5 and {r["activo"] for r in c["r9"].sample} == {"GOOGL", "MSFT", "NVDA", "QQQ", "SPY"}
    assert sum(r["n"] for r in c["r10"].sample) == esperado.r10
    assert Counter(r["origen"] for r in c["r10"].sample for _ in range(r["n"])) == esperado.r10_origen


def test_idempotencia(runs, esperado):
    a, b = runs.snapshots
    assert a["v1"] == b["v1"] and len(a["q5"]) == len(b["q5"]) == esperado.q5     # filas KPI × activo del alcance
    for x, y in zip(a["q5"], b["q5"]):
        assert (x["rama"], x["activo"], x["indicador"], x["n"]) == (y["rama"], y["activo"], y["indicador"], y["n"])
        assert (x["valor"] is None and y["valor"] is None) or math.isclose(x["valor"], y["valor"], rel_tol=1e-12)


def test_run_validations_real(runs, driver):
    scope = load_scope()
    calendar = load_calendar(scope.calendar_path(), scope.ticker_calendars())
    out = gval.run_validations(driver, runs.db, "t", runs.outcomes[-1].reports, calendar, scope,
                               expected_v5=bg.expected_v5(runs.analyses, scope))
    assert [i for i in out if i.severity == "ERROR"] == []
    assert len(out.checks) == len(VALIDATION_IDS)


def test_reconcile_html_en_tmp(runs, driver, tmp_path):
    scope = load_scope()
    assert bg.export_html(runs.analyses, scope, tmp_path) == []
    out = gval.reconcile_kpis(driver, runs.db, "t", runs.analyses, tmp_path, scope)
    assert [i for i in out if i.severity == "ERROR"] == []
    path = tmp_path / "ml" / "reportes_por_activo" / "index.html"
    html = path.read_text(encoding="utf-8")
    cell = gval.html_column(gval.html_tables(path), "MAPE")["AAPL"]
    path.write_text(html.replace(f"<td>{cell}</td>", "<td>99.99%</td>", 1), encoding="utf-8")
    out = gval.reconcile_kpis(driver, runs.db, "t", runs.analyses, tmp_path, scope)
    assert [(i.code, i.branch, i.ticker) for i in out if i.severity == "ERROR"] == [("Q5_MISMATCH", "ml", "AAPL")]


def test_q1_a_q4(runs, driver):
    db = runs.db
    q1 = _rows(driver, db, gval.load_query("q1"), ticker="AAPL", date="2026-12-10")
    champs = Counter((r["rama"], r["h"]) for r in q1 if r["rol"] == "champion")
    assert sum(champs.values()) == 7
    assert champs == {("ml", 1): 1, ("markov_vol", 1): 1, ("markov_regime", 1): 1, ("volatility", 1): 1,
                      ("volatility", 5): 1, ("volatility", 10): 1, ("volatility", 20): 1}

    for tk in ("NVDA", "BAP", "MSFT"):
        ml = next(r for r in _rows(driver, db, gval.load_query("q2"), ticker=tk, date="2026-12-10") if r["rama"] == "ml")
        assert (ml["resultado"], ml["motivo"]) == ("TIE", "BASELINE_MODEL")
        if tk == "NVDA":
            assert ml["resultado_crudo"] == "TIE"
    aapl = _rows(driver, db, gval.load_query("q2"), ticker="AAPL", date="2026-12-10")
    assert len(aapl) == 4 and {r["resultado"] for r in aapl} <= {"WIN", "TIE", "LOSS", "PENDING", "NOT_COMPARABLE"}

    q3 = _rows(driver, db, gval.load_query("q3"), lunes="2026-11-23")
    by_date = {r["fecha"].to_native(): r["motivo"] for r in q3 if r["activo"] == "*"}
    assert by_date[date(2026, 11, 26)].startswith("FERIADO_O_FIN_DE_SEMANA: HOLIDAY")
    assert "WEEKEND" in by_date[date(2026, 11, 28)] and "WEEKEND" in by_date[date(2026, 11, 29)]
    assert not [r for r in q3 if r["rama"] == "ml" and r["motivo"] == "HUECO_DE_PIPELINE"]

    q4 = {(r["activo"], r["fecha"].to_native())
          for r in _rows(driver, db, gval.load_query("q4"), desde="2026-11-20", hasta="2026-11-23", min_ramas=3)}
    # Esperado desde los DataFrames de origen (no desde el grafo). El plan §7.2 decía "solo ORCL": al 2026-12-24
    # ML ∩ Markov da 7 activos-día y 5 de ellos también exceden en Volatilidad h=1.
    days = {date(2026, 11, 20), date(2026, 11, 23)}
    ml = runs.analyses["ml"]
    p = ml.panel.merge(ml.champion[["model_label"]].reset_index(), on=["ticker", "model_label"])
    ml_exc = {(t, d.date()) for t, d, ok in zip(p["ticker"], pd.to_datetime(p["target_date"]), p["in_band"]) if not ok}
    v = runs.analyses["markov"].vol
    v = v[v["is_evaluated"] & (v["exceed"] == 1)]
    mk_exc = {(t, d.date()) for t, d in zip(v["ticker"], pd.to_datetime(v["forecast_for_date"]))}
    f = runs.analyses["volatility"].forecasts
    f = f[(f["serie"] == "Campeón") & (f["horizon_days"] == 1) & (f["exceed"] == 1)]
    vol_exc = {(t, d.date()) for t, d in zip(f["ticker"], pd.to_datetime(f["target_start_date"]))}
    expected = {k for k in ml_exc & mk_exc & vol_exc if k[1] in days}
    assert q4 == expected
    assert expected == {("BAP", date(2026, 11, 23)), ("META", date(2026, 11, 20)), ("NVDA", date(2026, 11, 20)),
                        ("NVDA", date(2026, 11, 23)), ("ORCL", date(2026, 11, 23))}


def test_grafo_vacio_v1_error_y_json(runs, driver, tmp_path):
    """Último test del módulo: vacía la base de prueba."""
    while _rows(driver, runs.db, "MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS n")[0]["n"] > 0:
        pass
    scope = load_scope()
    calendar = load_calendar(scope.calendar_path(), scope.ticker_calendars())
    reports = runs.outcomes[-1].reports
    out = gval.run_validations(driver, runs.db, "t", reports, calendar, scope)
    checks = {c.id: c for c in out.checks}
    assert checks["v1"].passed is False and checks["v2a"].passed is None
    assert any(i.severity == "ERROR" and i.code == "V1" for i in out)
    doc = json.loads(gval.report_json("t", "FAILED", reports, out, gval.CheckedIssues(),
                                      tmp_path / "validation.json").read_text(encoding="utf-8"))
    failed = [c["id"] for c in doc["checks"] if c["passed"] is False]
    assert "v1" in failed and "r10" in failed and doc["status"] == "FAILED"
