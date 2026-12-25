"""Tests de la rama Markov del grafo (src/graph_markov.py): markov_vol + markov_regime.

* Validadores de contrato con filas sintéticas (sin red).
* ``build_rows`` contra la base real (solo lectura vía ``run_analysis``); se salta si no hay conexión.
* ``build_graph`` con un driver falso: orden de escritura y conteos, sin Neo4j.
* Carga real en Neo4j: solo si existe ``TEST_NEO4J_URI`` (+ ``TEST_NEO4J_USER``/``TEST_NEO4J_PASSWORD``,
  opcional ``TEST_NEO4J_DATABASE``). Esa base se BORRA entera: nunca apuntarla a la de producción.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import graph_markov as gm  # noqa: E402
from src.graph_common import (  # noqa: E402
    ensure_schema,
    forecast_id,
    load_calendar,
    load_scope,
    validate_contract,
    validate_markov_regime_row,
    validate_markov_vol_row,
    write_assets,
    write_sessions,
)

RUN_ID = "test-markov"
ANOMALY_TICKERS = {"GOOGL", "MSFT", "NVDA", "QQQ", "SPY"}
D_1013, D_1014, D_1015 = date(2026, 10, 13), date(2026, 10, 14), date(2026, 10, 15)


# ═════════════════════════════════════════════════════════════════════════════
# Validadores (sin red)
# ═════════════════════════════════════════════════════════════════════════════
def _vol_row(**kw) -> dict:
    made, target = date(2026, 12, 9), date(2026, 12, 10)
    mv = "MSGARCH_AAPL_V3_SHADOW"
    row = {"id": forecast_id("markov_vol", "AAPL", made, 1, mv), "branch": "markov_vol", "ticker": "AAPL",
           "model_id": mv, "made_on": made, "target_date": target, "target_end_date": target,
           "target_reported": target, "target_reported_source": "forecast_for_date", "date_flags": [],
           "horizon_sessions": 1, "role": "champion", "is_baseline_model": False, "record_origin": "LIVE",
           "value": 1.5, "value_label": None, "unit": "pct_daily_sigma", "lower": -2.94, "upper": 2.94,
           "band_unit": "pct_log_return", "is_evaluated": True, "loss": 0.9, "loss_metric": "QLIKE",
           "exceeded": False, "calib_ratio": 0.7, "last_run_id": "t", "model_version": mv,
           "model_spec": "MSGARCH eGARCH(1,1)", "distribution": "Normal", "forecast_regime": "LOW_VOL",
           "forecast_prob_high": 0.2, "current_regime": "LOW_VOL", "realized_filtered_regime": "LOW_VOL",
           "regime_hit": True}
    row.update(kw)
    return row


def _regime_row(**kw) -> dict:
    made, target = date(2026, 12, 9), date(2026, 12, 10)
    pv = "AAPL_PRICE_MARKOV_V3_SHADOW"
    row = {"id": forecast_id("markov_regime", "AAPL", made, 1, pv), "branch": "markov_regime", "ticker": "AAPL",
           "model_id": pv, "made_on": made, "target_date": target, "target_end_date": target,
           "target_reported": target, "target_reported_source": "evaluation_date", "date_flags": [],
           "horizon_sessions": 1, "role": "champion", "is_baseline_model": False, "record_origin": "LIVE",
           "value": 0.8, "value_label": "BEAR", "unit": "probability", "lower": None, "upper": None,
           "band_unit": None, "is_evaluated": True, "loss": 0.0, "loss_metric": "ZERO_ONE", "exceeded": None,
           "calib_ratio": None, "last_run_id": "t", "run_id": "uuid", "pipeline_version": pv,
           "current_regime": "BEAR", "forecast_prob_bear": 0.8, "forecast_prob_normal": 0.15,
           "forecast_prob_bull": 0.05, "next_filtered_regime": "BEAR", "log_loss": 0.22, "brier_score": 0.05,
           "is_valid_for_metrics": True}
    row.update(kw)
    return row


def _codes(issues):
    return sorted({i.code for i in issues})


def test_validadores_filas_validas():
    assert validate_contract([_vol_row()], "MarkovVolForecast") == [] and validate_markov_vol_row(_vol_row()) == []
    assert validate_contract([_regime_row()], "MarkovRegimeForecast") == []
    assert validate_markov_regime_row(_regime_row()) == []


@pytest.mark.parametrize("override", [
    {"target_reported_source": "evaluation_date"},              # trampa 1: nunca en markov_vol
    {"target_reported": None},                                   # 'forecast_for_date' sin fecha
    {"role": "challenger"},
    {"lower": -1.0},                                             # banda asimétrica
    {"model_id": "otro"},
    {"unit": "USD"},
])
def test_validador_vol_rechaza(override):
    issues = validate_markov_vol_row(_vol_row(**override))
    assert "CONTRACT_MARKOV_VOL" in _codes(issues)


@pytest.mark.parametrize("override", [
    {"loss": 0.5},                                               # ZERO_ONE solo 0 o 1
    {"value": 1.2},
    {"value_label": "CRASH"},
    {"band_unit": "USD"},
    {"target_reported_source": "none"},                         # 'none' con fecha
    {"id": "markov_regime|AAPL|2026-12-09|h1|otra"},
])
def test_validador_regime_rechaza(override):
    assert "CONTRACT_MARKOV_REGIME" in _codes(validate_markov_regime_row(_regime_row(**override)))


def test_benchmarks_derivados_validos():
    vol_b = _vol_row(id="markov_vol|AAPL|2026-12-09|h1|benchmark:hist_vol_20d", role="benchmark",
                     model_id="benchmark|markov_vol|AAPL|hist_vol_20d", is_baseline_model=True, model_version=None,
                     model_spec=None, distribution=None, forecast_regime=None, forecast_prob_high=None,
                     current_regime=None, realized_filtered_regime=None, regime_hit=None, record_origin=None)
    assert validate_contract([vol_b], "MarkovVolForecast") == [] and validate_markov_vol_row(vol_b) == []
    reg_b = _regime_row(id="markov_regime|AAPL|2026-12-09|h1|benchmark:persistence", role="benchmark",
                        model_id="benchmark|markov_regime|AAPL|persistence", is_baseline_model=True, value=1.0,
                        pipeline_version=None, run_id=None, forecast_prob_bear=None, forecast_prob_normal=None,
                        forecast_prob_bull=None, next_filtered_regime=None, log_loss=None, brier_score=None,
                        is_valid_for_metrics=None, record_origin=None)
    assert validate_contract([reg_b], "MarkovRegimeForecast") == [] and validate_markov_regime_row(reg_b) == []
    assert "CONTRACT_MARKOV_REGIME" in _codes(validate_markov_regime_row(dict(reg_b, value=0.7)))


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures con datos reales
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
        from src.markov_reporting import run_analysis

        return run_analysis(get_engine())
    except Exception as exc:  # sin .env, sin red o sin base: no es un fallo del grafo
        pytest.skip(f"PostgreSQL no disponible: {type(exc).__name__}: {exc}")


@pytest.fixture(scope="module")
def built(analysis, calendario, scope):
    return gm.build_rows(analysis, calendario, scope, RUN_ID)


def _issue_codes(report):
    return Counter(i.code for i in report.issues)


@pytest.fixture(scope="module")
def esperado(analysis, scope):
    """Conteos esperados calculados desde ``run_analysis`` de la misma corrida (no literales: la base crece)."""
    vol, price = analysis.vol, analysis.price
    in_vol = vol["ticker"].isin(scope.tickers_for("markov_vol"))
    in_reg = price["ticker"].isin(scope.tickers_for("markov_regime"))
    v, p = vol[in_vol], price[in_reg]
    ffd, evd = p["forecast_for_date"].notna(), p["evaluation_date"].notna()
    return SimpleNamespace(
        vol_champions=len(v), vol_benchmarks=int(v["bench_vol"].notna().sum()),
        vol_sin_bench=int(v["bench_vol"].isna().sum()),                     # = hueco de V5 (a.vol[bench_vol.isna()])
        vol_con_retorno=int((v["is_evaluated"].astype(bool) & v["realized_return"].notna()).sum()),
        reg_champions=len(p),
        reg_fuentes={"forecast_for_date": int(ffd.sum()), "evaluation_date": int((~ffd & evd).sum()),
                     "none": int((~ffd & ~evd).sum())},
        reg_sin_fecha_origen=Counter(p.loc[~ffd & ~evd, "record_origin"]),
    )


def _champions(rows, sub):
    return [p for p in rows.forecast_props(sub) if p["role"] == "champion"]


def _benchmarks(rows, sub):
    return [p for p in rows.forecast_props(sub) if p["role"] == "benchmark"]


# ═════════════════════════════════════════════════════════════════════════════
# build_rows (datos reales, sin Neo4j)
# ═════════════════════════════════════════════════════════════════════════════
def test_reporte_sin_errores(built):
    _, report = built
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"][:5]
    assert sum(report.rows_excluded.values()) == 0


def test_conteos(analysis, built, esperado):
    rows, report = built
    assert report.rows_source == {"markov_vol": len(analysis.vol), "markov_regime": len(analysis.price)}
    assert len(_champions(rows, "markov_vol")) == esperado.vol_champions > 0
    assert len(_champions(rows, "markov_regime")) == esperado.reg_champions > 0
    assert len(_benchmarks(rows, "markov_vol")) == esperado.vol_benchmarks
    assert len(_benchmarks(rows, "markov_regime")) == esperado.reg_champions    # persistence: uno por campeón
    assert sum(report.expected.values()) == len(rows.forecast_props())


def test_tickers_y_modelos(built, scope):
    rows, _ = built
    vol_t = {p["ticker"] for p in rows.forecast_props("markov_vol")}
    reg_t = {p["ticker"] for p in rows.forecast_props("markov_regime")}
    assert vol_t == set(scope.tickers_for("markov_vol")) and reg_t == set(scope.tickers_for("markov_regime"))
    assert vol_t - reg_t == {"AMZN", "PLTR"}                                 # alcance (config), no datos
    assert "BTC-USD" not in vol_t | reg_t
    # cada model_id usado por un pronóstico existe como :Model y no hay modelos huérfanos
    assert {m["model_id"] for m in rows.vol_models} == {p["model_id"] for p in rows.forecast_props("markov_vol")}
    assert {m["model_id"] for m in rows.regime_models} == {p["model_id"] for p in rows.forecast_props("markov_regime")}
    assert len(rows.models) == len(rows.vol_models) + len(rows.regime_models)
    assert all(m["props"]["family"] for m in rows.models)


def test_solo_campeones_y_benchmarks(built):
    rows, _ = built
    assert {p["role"] for p in rows.forecast_props()} == {"champion", "benchmark"}
    champ = Counter((p["branch"], p["ticker"], p["made_on"]) for p in rows.forecast_props() if p["role"] == "champion")
    assert max(champ.values()) == 1


def test_r9_anomalia_2026_10_13(built):
    rows, report = built
    mm = [p for p in rows.forecast_props() if "REPORTED_MISMATCH" in p["date_flags"] and p["role"] == "champion"]
    assert len(mm) == 5 and {p["ticker"] for p in mm} == ANOMALY_TICKERS
    assert all(p["branch"] == "markov_regime" for p in mm)
    assert all((p["made_on"], p["target_reported"], p["target_date"]) == (D_1013, D_1015, D_1014) for p in mm)
    assert all(p["is_evaluated"] and p["loss"] is not None for p in mm)       # conservan la evaluación
    assert len([i for i in report.issues if i.code == "REPORTED_MISMATCH" and i.severity == "WARNING"]) == 5


def test_r8b_colisiones_por_fecha_reportada(built):
    rows, _ = built
    champ = _champions(rows, "markov_regime")
    by_rep = defaultdict(list)
    for p in champ:
        if p["target_reported"] is not None:
            by_rep[(p["ticker"], p["target_reported"])].append(p["made_on"])
    collisions = {k: sorted(v) for k, v in by_rep.items() if len(v) > 1}
    assert collisions == {("MSFT", D_1015): [D_1013, D_1014], ("NVDA", D_1015): [D_1013, D_1014]}
    canon = Counter((p["ticker"], p["target_date"]) for p in champ)
    assert max(canon.values()) == 1                                           # con el destino canónico, ninguna


def test_r10_sin_fecha_reportada(built, esperado):
    rows, report = built
    n = esperado.reg_fuentes["none"]                                         # sin forecast_for_date ni evaluation_date
    missing = [p for p in rows.forecast_props() if "REPORTED_MISSING" in p["date_flags"] and p["role"] == "champion"]
    assert len(missing) == n > 0 and all(p["branch"] == "markov_regime" for p in missing)
    assert all(p["target_reported"] is None and p["target_reported_source"] == "none" and not p["is_evaluated"]
               for p in missing)
    assert Counter(p["record_origin"] for p in missing) == esperado.reg_sin_fecha_origen
    ids = {p["id"] for p in missing}
    assert all(e["props"]["outcome"] == "PENDING" for e in rows.regime_edges if e["from_id"] in ids)
    assert _issue_codes(report)["REPORTED_MISSING"] == n


def test_trampa1_fuentes_de_fecha(built, esperado):
    rows, _ = built
    vol_src = Counter(p["target_reported_source"] for p in rows.forecast_props("markov_vol"))
    assert set(vol_src) <= {"forecast_for_date", "none"}
    assert vol_src == {"forecast_for_date": esperado.vol_champions + esperado.vol_benchmarks}
    reg_src = Counter(p["target_reported_source"] for p in _champions(rows, "markov_regime"))
    assert reg_src == esperado.reg_fuentes                                   # forecast_for_date → evaluation_date → none


def test_assetday_compartido(built, esperado):
    rows, report = built
    keys = [d["key"] for d in rows.assetdays]
    assert len(keys) == len(set(keys))
    vol_keys = {s["assetday_key"] for s in rows.vol_structure}
    reg_keys = {s["assetday_key"] for s in rows.regime_structure}
    assert set(keys) == vol_keys | reg_keys and len(vol_keys & reg_keys) > 0
    assert all("close" not in d["props"] and "return_log_vol" not in d["props"] for d in rows.assetdays)
    # return_log_pct solo de campeones markov_vol evaluados con retorno realizado
    assert sum("return_log_pct" in d["props"] for d in rows.assetdays) == esperado.vol_con_retorno
    assert _issue_codes(report)["ASSETDAY_RETURN_CONFLICT"] == 0


def test_aristas(built, esperado):
    rows, _ = built
    by_id = {p["id"]: p for p in rows.forecast_props()}
    assert len(rows.vol_edges) == esperado.vol_benchmarks and len(rows.regime_edges) == esperado.reg_champions
    for e in rows.vol_edges + rows.regime_edges:
        f, b = by_id[e["from_id"]], by_id[e["to_id"]]
        assert f["role"] == "champion" and b["role"] == "benchmark" and f["branch"] == b["branch"]
        assert (f["ticker"], f["made_on"], f["target_date"]) == (b["ticker"], b["made_on"], b["target_date"])
        assert e["props"]["outcome_reason"] is None                           # nunca se fuerza el empate
    sin_bench = {p["id"] for p in _champions(rows, "markov_vol")} - {e["from_id"] for e in rows.vol_edges}
    assert len(sin_bench) == esperado.vol_sin_bench                          # a.vol[bench_vol.isna()] en alcance
    # el modelo de régimen predice siempre current_regime: toda arista evaluada empata con persistence
    assert {e["props"]["outcome_raw"] for e in rows.regime_edges if by_id[e["from_id"]]["is_evaluated"]} == {"TIE"}


def test_tipos_nativos(built):
    rows, _ = built
    for p in rows.forecast_props():
        assert type(p["made_on"]) is date and type(p["target_date"]) is date
        assert isinstance(p["is_evaluated"], bool) and isinstance(p["is_baseline_model"], bool)
        for k in ("value", "lower", "upper", "loss", "calib_ratio"):
            assert p[k] is None or type(p[k]) is float
    for d in rows.assetdays:
        assert None not in d["props"].values()


# ═════════════════════════════════════════════════════════════════════════════
# build_graph con un driver falso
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
        if "graph_markov:sanity" in cypher:
            return [_Record(n=0)], None, ["n"]
        return [], None, []


def test_build_graph_orden_y_conteos(analysis, built, calendario, scope):
    rows, _ = built
    driver = FakeDriver()
    report = gm.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope,
                            analysis=analysis, batch_size=200)
    assert report.ok
    orden = [gm.CYPHER_MODELS, gm.CYPHER_ASSETDAYS,
             gm.CYPHER_FORECASTS["markov_vol"], gm.CYPHER_STRUCTURE["markov_vol"],
             gm.CYPHER_FORECASTS["markov_regime"], gm.CYPHER_STRUCTURE["markov_regime"],
             gm.CYPHER_EDGES["markov_vol"], gm.CYPHER_EDGES["markov_regime"]]
    vistos = [c for c, _ in driver.writes]
    assert [c for i, c in enumerate(vistos) if i == 0 or c != vistos[i - 1]] == orden
    totales = Counter()
    for c, n in driver.writes:
        totales[c] += n
        assert n <= 200
    assert totales[gm.CYPHER_MODELS] == len(rows.models)
    assert totales[gm.CYPHER_ASSETDAYS] == report.assetdays_merged == len(rows.assetdays)
    assert report.forecasts_written == len(rows.forecast_props())
    assert report.edges_evaluated_against == len(rows.vol_edges) + len(rows.regime_edges)
    assert any("graph_markov:sanity" in c for c in driver.reads)
    assert "MarkovVolForecast" in gm.CYPHER_FORECASTS["markov_vol"]
    assert "MarkovRegimeForecast" in gm.CYPHER_FORECASTS["markov_regime"]


@pytest.mark.parametrize("falta", ["graph:precheck_assets", "graph:precheck_sessions"])
def test_build_graph_corta_si_faltan_prerrequisitos(analysis, calendario, scope, falta):
    class SinPrerrequisito(FakeDriver):
        def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
            if falta in cypher:
                return [_Record(missing=["X"])], None, ["missing"]
            return super().execute_query(cypher, parameters_, routing_, database_)

    driver = SinPrerrequisito()
    report = gm.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert not report.ok and _issue_codes(report)["MISSING_PREREQUISITE"] == 1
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
    neo4j_driver.execute_query("MATCH (n) DETACH DELETE n", database_=db)   # base de test: ~4 000 nodos
    ensure_schema(neo4j_driver, db)
    write_assets(neo4j_driver, db, scope)
    write_sessions(neo4j_driver, db, calendario, date(2026, 1, 1), date(2027, 12, 31))

    report = gm.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"][:5]

    def conteos():
        return (_scalar(neo4j_driver, db, "MATCH (f:MarkovVolForecast) RETURN count(f)"),
                _scalar(neo4j_driver, db, "MATCH (f:MarkovRegimeForecast) RETURN count(f)"),
                _scalar(neo4j_driver, db, "MATCH ()-[e:EVALUATED_AGAINST]->() RETURN count(e)"),
                _scalar(neo4j_driver, db, "MATCH (m:Model) RETURN count(m)"),
                _scalar(neo4j_driver, db, "MATCH (d:AssetDay) RETURN count(d)"))

    antes = conteos()
    assert antes == (len(rows.forecast_props("markov_vol")), len(rows.forecast_props("markov_regime")),
                     len(rows.vol_edges) + len(rows.regime_edges), len(rows.models), len(rows.assetdays))
    # R9: 5 tickers con REPORTED_MISMATCH en markov_regime
    assert set(_scalar(neo4j_driver, db, """
        MATCH (f:MarkovRegimeForecast {role: 'champion'}) WHERE 'REPORTED_MISMATCH' IN f.date_flags
        RETURN collect(DISTINCT f.ticker)""")) == ANOMALY_TICKERS
    # R8b: colisiones por fecha reportada (aunque con la canónica ya no colisionen)
    r8b = _scalar(neo4j_driver, db, """
        MATCH (f:MarkovRegimeForecast {role: 'champion'}) WHERE f.target_reported IS NOT NULL
        WITH f.ticker AS t, f.target_reported AS rep, collect(f.made_on) AS made, count(*) AS n WHERE n > 1
        RETURN collect({ticker: t, made: made})""")
    assert sorted((r["ticker"], sorted(m.to_native() for m in r["made"])) for r in r8b) == [
        ("MSFT", [D_1013, D_1014]), ("NVDA", [D_1013, D_1014])]
    assert _scalar(neo4j_driver, db, "MATCH (f:MarkovVolForecast) WHERE f.target_reported_source = 'evaluation_date' "
                                     "RETURN count(f)") == 0
    assert _scalar(neo4j_driver, db, gm.CYPHER_SANITY) == 0

    # idempotencia: una segunda corrida no duplica nada
    assert gm.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope, analysis=analysis).ok
    assert conteos() == antes
