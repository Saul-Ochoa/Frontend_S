"""Tests de la rama Volatilidad del grafo (src/graph_volatility.py).

* Validador y constantes (sin red).
* ``build_rows`` con un análisis sintético: campeón EWMA (self-loop), grupo sin EWMA, exclusiones,
  REPORTED_END_MISMATCH y return_log_vol por fuente (sin red; hoy no hay campeón EWMA en los datos).
* ``build_rows`` contra la base real (solo lectura vía ``run_analysis``); se salta si no hay conexión.
* ``build_graph`` con un driver falso y, opcionalmente, contra un Neo4j de prueba (``TEST_NEO4J_URI``,
  ``TEST_NEO4J_USER``, ``TEST_NEO4J_PASSWORD``, ``TEST_NEO4J_DATABASE``). Esa base se BORRA entera.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import graph_volatility as gv  # noqa: E402
from src import graph_common as gc  # noqa: E402
from src.graph_common import (  # noqa: E402
    assetday_key,
    ensure_schema,
    fin_de_ventana,
    forecast_id,
    load_calendar,
    load_scope,
    validate_contract,
    validate_volatility_row,
    write_assets,
    write_sessions,
)

RUN_ID = "test-volatility"
EWMA = "EWMA(0.94)"
D_ORIGIN, D_TARGET = date(2026, 12, 9), date(2026, 12, 10)
END = {1: date(2026, 12, 10), 5: date(2026, 12, 16), 10: date(2026, 12, 23), 20: date(2027, 1, 8)}


# ═════════════════════════════════════════════════════════════════════════════
# Constantes y validador (sin red)
# ═════════════════════════════════════════════════════════════════════════════
def test_constantes_alineadas_con_los_reportes():
    from src import markov_reporting, volatility_reporting

    assert gc.BAND_Z == volatility_reporting.Z_95 == markov_reporting.Z_95
    assert gc.VOL_BENCH_MODEL == volatility_reporting.BENCH_MODEL == EWMA
    assert gv.OWN_RETURN_SOURCE == "volatility.forecast_history"


def _row(role="champion", h=1, model="EGARCH(1,1) Skew-t", window=10, run_role=None, **kw) -> dict:
    run_role = run_role or ("CHALLENGER" if role == "challenger" else "CHAMPION_REFERENCE")
    clave = f"benchmark:{EWMA}" if role == "benchmark" else f"{run_role}|{window}y|{model}"
    var = 0.0004 * h
    band = 1.96 * math.sqrt(var)
    row = {"id": forecast_id("volatility", "AAPL", D_ORIGIN, h, clave), "branch": "volatility", "ticker": "AAPL",
           "model_id": f"volatility|AAPL|{window}y|{model}", "made_on": D_ORIGIN, "target_date": D_TARGET,
           "target_end_date": END[h], "target_reported": D_TARGET, "target_reported_source": "target_start_date",
           "date_flags": [], "horizon_sessions": h, "role": role, "is_baseline_model": model == EWMA,
           "record_origin": None, "value": 0.32, "value_label": None, "unit": "ann_vol_decimal", "lower": -band,
           "upper": band, "band_unit": "cum_simple_return_decimal", "is_evaluated": True, "loss": -7.1,
           "loss_metric": "QLIKE", "exceeded": False, "calib_ratio": 0.9, "last_run_id": "t", "run_role": run_role,
           "window_years": window, "model": model, "distribution": "skewed_student_t", "forecast_variance": var,
           "forecast_daily_volatility": 0.02, "current_regime": "NORMAL", "error_pp": 1.2, "abs_error_pp": 1.2,
           "realized_ann_vol": 0.30, "coverage": 1.0}
    row.update(kw)
    return row


def _codes(issues):
    return sorted({i.code for i in issues})


@pytest.mark.parametrize("h", [1, 5, 10, 20])
def test_champion_valido_por_horizonte(h):
    row = _row(h=h)
    assert validate_contract([row], "VolatilityForecast") == [] and validate_volatility_row(row) == []


@pytest.mark.parametrize("row", [
    _row(role="challenger", window=3),
    _row(role="challenger", window=5, model=EWMA),                     # retador EWMA (212 en los datos)
    _row(role="benchmark", model=EWMA),                                 # EWMA aparte
    _row(role="champion", model=EWMA),                                  # campeón EWMA (self-loop)
], ids=["challenger", "challenger_ewma", "benchmark_ewma", "champion_ewma"])
def test_filas_validas(row):
    assert validate_contract([row], "VolatilityForecast") == [] and validate_volatility_row(row) == []


@pytest.mark.parametrize("override", [
    {"unit": "pct_daily_sigma"},
    {"horizon_sessions": 3},
    {"lower": -0.01},                                                   # banda asimétrica
    {"loss_metric": "APE_pct"},
    {"target_reported_source": "forecast_for_date"},
    {"id": "volatility|AAPL|2026-12-09|h1|otra"},
    {"model_id": "volatility|AAPL|10y|OTRO"},
    {"is_baseline_model": True},                                        # baseline sin ser EWMA
    {"run_role": "CHALLENGER"},                                         # campeón de corrida retadora
])
def test_validador_rechaza(override):
    assert "CONTRACT_VOLATILITY" in _codes(validate_volatility_row(_row(**override)))


def test_validador_rechaza_benchmark_inconsistente():
    assert "CONTRACT_VOLATILITY" in _codes(validate_volatility_row(_row(role="benchmark", model=EWMA,
                                                                        is_baseline_model=False)))
    assert "CONTRACT_VOLATILITY" in _codes(validate_volatility_row(_row(role="benchmark")))   # benchmark no-EWMA
    assert "CONTRACT_VOLATILITY" in _codes(validate_volatility_row(_row(role="challenger", model=EWMA,
                                                                        is_baseline_model=False)))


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


# ═════════════════════════════════════════════════════════════════════════════
# build_rows con un análisis sintético (sin red)
# ═════════════════════════════════════════════════════════════════════════════
def _src(ticker, h, run_role, window, model, serie, evaluable=True, end=None, qlike=-7.0):
    var = 0.0004 * h
    return {"ticker": ticker, "forecast_origin": pd.Timestamp(D_ORIGIN), "target_start_date": pd.Timestamp(D_TARGET),
            "target_end_date": pd.Timestamp(end or END[h]), "window_years": window, "role": run_role, "model": model,
            "distribution": "benchmark" if model == EWMA else "student_t", "horizon_days": h,
            "forecast_variance": var, "forecast_daily_volatility": math.sqrt(var / h),
            "forecast_annualized_volatility": math.sqrt(var / h * 252), "current_regime": "NORMAL",
            "is_evaluable": evaluable, "qlike": qlike if evaluable else np.nan, "ratio": 0.9 if evaluable else np.nan,
            "exceed": 0.0 if evaluable else np.nan, "error_pp": 1.0 if evaluable else np.nan,
            "abs_error_pp": 1.0 if evaluable else np.nan, "realized_ann_vol": 0.3 if evaluable else np.nan,
            "coverage": 1.0 if evaluable else 0.0, "serie": serie}


@pytest.fixture(scope="module")
def sintetico(calendario, scope):
    C, R = "CHAMPION_REFERENCE", "CHALLENGER"
    fc = pd.DataFrame([
        # AAPL h=1: campeón EWMA + retador → self-loop y retador contra el campeón
        _src("AAPL", 1, C, 10, EWMA, "Campeón", qlike=-7.0),
        _src("AAPL", 1, R, 3, "EGARCH(1,1) Student-t", "Retador 3a", qlike=-7.5),
        _src("AAPL", 1, C, 10, "GARCH(1,1) Normal", None),                                     # serie nula
        _src("AAPL", 1, "LONG_HISTORY_REFERENCE_IF_AVAILABLE", 10, "GARCH(1,1) Normal", None),
        # AAPL h=5: campeón sin EWMA → BENCHMARK_NOT_AVAILABLE; fin reportado mal → REPORTED_END_MISMATCH
        _src("AAPL", 5, C, 10, "EGARCH(1,1) Skew-t", "Campeón", end=date(2026, 12, 17)),
        # MSFT h=1: campeón no evaluable + EWMA aparte → PENDING
        _src("MSFT", 1, C, 10, "GJR-GARCH(1,1) Student-t", "Campeón", evaluable=False),
        _src("MSFT", 1, C, 10, EWMA, EWMA, evaluable=False),
        _src("BTC-USD", 1, C, 10, EWMA, EWMA),                                                 # fuera de alcance
    ])
    fc["window_years"] = fc["window_years"].astype("int64")
    fc["horizon_days"] = fc["horizon_days"].astype("int64")
    rets = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "date": pd.to_datetime([D_TARGET, D_TARGET]),
                         "ret": [0.012, -0.004],
                         "source": ["volatility.forecast_history", "markov.msgarch_shadow_evaluations"]})
    return gv.build_rows(SimpleNamespace(forecasts=fc, returns=rets), calendario, scope, RUN_ID)


def test_sintetico_exclusiones_y_reporte(sintetico):
    rows, report = sintetico
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"]
    assert report.rows_source == {"volatility": 8}
    assert {k: v for k, v in report.rows_excluded.items() if v} == {
        "TICKER_EXCLUDED": 1, "LONG_HISTORY_EXCLUDED": 1, "SERIE_NONE_EXCLUDED": 1}
    assert len(rows.forecasts) == 5


def test_sintetico_self_loop_campeon_ewma(sintetico):
    rows, _ = sintetico
    by_id = {p["id"]: p for p in rows.forecast_props()}
    loops = [e for e in rows.edges if e["from_id"] == e["to_id"]]
    assert len(loops) == 1
    champ = by_id[loops[0]["from_id"]]
    assert champ["model"] == EWMA and champ["role"] == "champion" and champ["is_baseline_model"] is True
    assert loops[0]["props"] == {"loss_metric": "QLIKE", "loss_model": -7.0, "loss_bench": -7.0, "delta": 0.0,
                                 "outcome": "TIE", "outcome_raw": "TIE", "outcome_reason": "CHAMPION_IS_BENCHMARK"}
    chal = [e for e in rows.edges if by_id[e["from_id"]]["role"] == "challenger"]
    assert len(chal) == 1 and chal[0]["to_id"] == champ["id"]
    assert chal[0]["props"]["outcome"] == "WIN" and chal[0]["props"]["outcome_reason"] is None
    assert not any(p["role"] == "benchmark" and p["ticker"] == "AAPL" for p in by_id.values())


def test_sintetico_sin_ewma_y_pendiente(sintetico):
    rows, report = sintetico
    by_id = {p["id"]: p for p in rows.forecast_props()}
    assert not any(by_id[e["from_id"]]["horizon_sessions"] == 5 for e in rows.edges)
    detail = [i.detail for i in report.issues if i.code == "BENCHMARK_NOT_AVAILABLE"]
    assert len(detail) == 1 and detail[0].startswith("1 grupos")
    msft = [e for e in rows.edges if by_id[e["from_id"]]["ticker"] == "MSFT"]
    assert len(msft) == 1 and msft[0]["props"]["outcome"] == "PENDING"
    assert by_id[msft[0]["to_id"]]["role"] == "benchmark"
    assert by_id[msft[0]["from_id"]]["loss"] is None and by_id[msft[0]["from_id"]]["exceeded"] is None


def test_sintetico_end_mismatch_y_return_log_vol(sintetico):
    rows, report = sintetico
    h5 = [p for p in rows.forecast_props() if p["horizon_sessions"] == 5]
    assert h5[0]["date_flags"] == ["REPORTED_END_MISMATCH"] and h5[0]["target_end_date"] == END[5]
    assert [i.severity for i in report.issues if i.code == "REPORTED_END_MISMATCH"] == ["WARNING"]
    days = {d["key"]: d["props"] for d in rows.assetdays}
    assert len(days) == 2                                                  # AAPL y MSFT: un día cada uno
    assert days[assetday_key("AAPL", D_TARGET)]["return_log_vol"] == 0.012
    assert "return_log_vol" not in days[assetday_key("MSFT", D_TARGET)]     # fuente markov: no se escribe


# ═════════════════════════════════════════════════════════════════════════════
# build_rows con datos reales
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def analysis():
    try:
        from src.common import get_engine
        from src.volatility_reporting import run_analysis

        return run_analysis(get_engine())
    except Exception as exc:  # sin .env, sin red o sin base: no es un fallo del grafo
        pytest.skip(f"PostgreSQL no disponible: {type(exc).__name__}: {exc}")


@pytest.fixture(scope="module")
def built(analysis, calendario, scope):
    return gv.build_rows(analysis, calendario, scope, RUN_ID)


def _in_scope_expected(analysis, scope) -> pd.DataFrame:
    f = analysis.forecasts
    return f[f["ticker"].isin(scope.tickers_for("volatility")) & f["serie"].notna()
             & (f["role"] != gv.ROLE_LONG_HISTORY)]


def _rol_esperado(serie) -> str:
    if serie == gv.SERIES_CHAMP:
        return "champion"
    return "challenger" if serie in gv.SERIES_CHALLENGERS else "benchmark"


def test_reporte_sin_errores(built):
    _, report = built
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"][:5]
    assert report.rows_excluded["CALENDAR_ERROR"] == report.rows_excluded["CONTRACT_ERROR"] == 0


def test_conteos(analysis, built, scope):
    rows, report = built
    props = rows.forecast_props()
    expected = _in_scope_expected(analysis, scope)
    assert len(props) == len(expected) > 0
    assert report.rows_source == {"volatility": len(analysis.forecasts)}
    assert len(analysis.forecasts) - sum(report.rows_excluded.values()) == len(props)
    # exclusiones recalculadas desde el DataFrame, en el mismo orden que el módulo: alcance → LONG_HISTORY → serie nula
    f = analysis.forecasts
    en_alcance = f["ticker"].isin(scope.tickers_for("volatility"))
    long_hist = f["role"] == gv.ROLE_LONG_HISTORY
    assert {k: v for k, v in report.rows_excluded.items() if v} == {k: v for k, v in {
        "TICKER_EXCLUDED": int((~en_alcance).sum()),
        "LONG_HISTORY_EXCLUDED": int((en_alcance & long_hist).sum()),
        "SERIE_NONE_EXCLUDED": int((en_alcance & ~long_hist & f["serie"].isna()).sum())}.items() if v}
    roles = Counter(p["role"] for p in props)
    assert roles == Counter(expected["serie"].map(_rol_esperado))
    assert roles["champion"] == roles["benchmark"]                           # un EWMA por (ticker, origen, h)
    assert {m["model_id"] for m in rows.models} == {p["model_id"] for p in props}    # sin modelos huérfanos
    assert sum(m["props"]["is_baseline_model"] for m in rows.models) == len(
        {p["model_id"] for p in props if p["is_baseline_model"]})
    assert sum(report.expected.values()) == len(props)
    assert len({p["id"] for p in props}) == len(props)                       # h separa los ids


def test_tickers(analysis, built, scope):
    rows, report = built
    tickers = Counter(p["ticker"] for p in rows.forecast_props())
    expected = _in_scope_expected(analysis, scope)
    assert set(tickers) == set(scope.tickers_for("volatility")) and "BTC-USD" not in tickers
    assert tickers == Counter(expected["ticker"])
    assert [i.ticker for i in report.issues if i.code == "TICKER_EXCLUDED"] == ["BTC-USD"]


def _origenes_campeon(analysis, scope) -> int:
    e = _in_scope_expected(analysis, scope)
    return len(e.loc[e["serie"] == gv.SERIES_CHAMP, ["ticker", "forecast_origin"]].drop_duplicates())


def test_cuatro_campeones_por_origen(analysis, built, scope):
    rows, _ = built
    hs = defaultdict(list)
    for p in rows.forecast_props():
        if p["role"] == "champion":
            hs[(p["ticker"], p["made_on"])].append(p["horizon_sessions"])
    assert all(sorted(v) == [1, 5, 10, 20] for v in hs.values())             # invariante: 4 campeones por origen
    assert len(hs) == _origenes_campeon(analysis, scope) > 0


def test_assetday_canonico_compartible(analysis, built, calendario, scope):
    rows, _ = built
    for p in rows.forecast_props():
        assert p["target_date"] == calendario.next_session(p["made_on"])           # mismo destino que ML/Markov
    keys = [d["key"] for d in rows.assetdays]
    assert len(keys) == len(set(keys)) == _origenes_campeon(analysis, scope)     # un AssetDay por (ticker, origen)
    assert {s["assetday_key"] for s in rows.structure} == set(keys)


def test_fechas_sin_anomalias(built, calendario):
    rows, report = built
    for p in rows.forecast_props():
        assert p["target_end_date"] == fin_de_ventana(p["ticker"], p["target_date"], p["horizon_sessions"], calendario)
        assert p["date_flags"] == []
    codes = Counter(i.code for i in report.issues)
    assert codes["REPORTED_END_MISMATCH"] == 0 and codes["REPORTED_MISMATCH"] == 0


def test_aristas_y_self_loops(built):
    rows, _ = built
    by_id = {p["id"]: p for p in rows.forecast_props()}
    loops = [e for e in rows.edges if e["from_id"] == e["to_id"]]
    champs_ewma = [p for p in by_id.values() if p["role"] == "champion" and p["model"] == EWMA]
    assert len(loops) == len(champs_ewma)                            # self-loop ⇔ campeón EWMA (al 2026-12-24: 0)
    assert all(e["props"]["outcome_reason"] == "CHAMPION_IS_BENCHMARK" for e in loops)
    roles = Counter(p["role"] for p in by_id.values())
    assert len(rows.edges) == roles["champion"] + roles["challenger"]           # una arista por campeón y retador
    for e in rows.edges:
        f, b = by_id[e["from_id"]], by_id[e["to_id"]]
        assert b["model"] == EWMA and b["role"] in ("benchmark", "champion")
        assert (f["ticker"], f["made_on"], f["horizon_sessions"]) == (b["ticker"], b["made_on"], b["horizon_sessions"])
        if not f["is_evaluated"]:
            assert e["props"]["outcome"] == "PENDING"


def test_retadores_ewma_son_baseline(analysis, built, scope):
    rows, _ = built
    chal_ewma = [p for p in rows.forecast_props() if p["role"] == "challenger" and p["model"] == EWMA]
    e = _in_scope_expected(analysis, scope)
    assert len(chal_ewma) == int((e["serie"].isin(gv.SERIES_CHALLENGERS) & (e["model"] == EWMA)).sum())
    assert all(p["is_baseline_model"] for p in chal_ewma)


def test_return_log_vol_solo_fuente_propia(analysis, built):
    rows, _ = built
    r = analysis.returns
    own = {(t, d.date()): v for t, d, v, s in zip(r["ticker"], r["date"], r["ret"], r["source"])
           if s == "volatility.forecast_history"}
    with_ret = [d for d in rows.assetdays if "return_log_vol" in d["props"]]
    # todo AssetDay con retorno de la fuente propia lo lleva, y ninguno más
    assert len(with_ret) == sum((d["ticker"], d["props"]["target_date"]) in own for d in rows.assetdays) > 0
    for d in with_ret:
        assert d["props"]["return_log_vol"] == own[(d["ticker"], d["props"]["target_date"])]
    markov_only = {"BAP", "EPU", "NVDA", "QQQ", "SPY"}
    assert not any(d["ticker"] in markov_only for d in with_ret)


def test_tipos_nativos(built):
    rows, _ = built
    for p in rows.forecast_props():
        assert type(p["made_on"]) is date and type(p["target_end_date"]) is date
        assert type(p["horizon_sessions"]) is int and type(p["window_years"]) is int
        for k in ("value", "lower", "upper", "loss", "calib_ratio", "forecast_variance"):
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
        if "graph_volatility:sanity" in cypher:
            return [_Record(n=0)], None, ["n"]
        return [], None, []


def test_build_graph_orden_y_conteos(analysis, built, calendario, scope):
    rows, _ = built
    driver = FakeDriver()
    report = gv.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert report.ok
    orden = [gv.CYPHER_MODELS, gv.CYPHER_ASSETDAYS, gv.CYPHER_FORECASTS, gv.CYPHER_STRUCTURE, gv.CYPHER_EDGES]
    vistos = [c for c, _ in driver.writes]
    assert [c for i, c in enumerate(vistos) if i == 0 or c != vistos[i - 1]] == orden
    totales = Counter()
    for c, n in driver.writes:
        totales[c] += n
        assert n <= 1000
    assert totales[gv.CYPHER_MODELS] == len(rows.models)
    assert totales[gv.CYPHER_ASSETDAYS] == report.assetdays_merged == len(rows.assetdays)
    assert totales[gv.CYPHER_FORECASTS] == report.forecasts_written == len(rows.forecasts)
    assert totales[gv.CYPHER_STRUCTURE] == len(rows.structure)
    assert totales[gv.CYPHER_EDGES] == report.edges_evaluated_against == len(rows.edges)
    assert any("graph_volatility:sanity" in c for c in driver.reads)


@pytest.mark.parametrize("falta", ["graph:precheck_assets", "graph:precheck_sessions"])
def test_build_graph_corta_si_faltan_prerrequisitos(analysis, calendario, scope, falta):
    class SinPrerrequisito(FakeDriver):
        def execute_query(self, cypher, parameters_=None, routing_=None, database_=None):
            if falta in cypher:
                return [_Record(missing=["X"])], None, ["missing"]
            return super().execute_query(cypher, parameters_, routing_, database_)

    driver = SinPrerrequisito()
    report = gv.build_graph(RUN_ID, driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert not report.ok and Counter(i.code for i in report.issues)["MISSING_PREREQUISITE"] == 1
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
    while _scalar(neo4j_driver, db, "MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*)") > 0:
        pass                                                    # base de test: borrado por lotes (~40 000 nodos)
    ensure_schema(neo4j_driver, db)
    write_assets(neo4j_driver, db, scope)
    write_sessions(neo4j_driver, db, calendario, date(2026, 1, 1), date(2027, 12, 31))

    report = gv.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope, analysis=analysis)
    assert report.ok, [i for i in report.issues if i.severity == "ERROR"][:5]

    def conteos():
        return (_scalar(neo4j_driver, db, "MATCH (f:VolatilityForecast) RETURN count(f)"),
                _scalar(neo4j_driver, db, "MATCH (m:Model) RETURN count(m)"),
                _scalar(neo4j_driver, db, "MATCH ()-[e:EVALUATED_AGAINST]->() RETURN count(e)"),
                _scalar(neo4j_driver, db, "MATCH (d:AssetDay) RETURN count(d)"))

    antes = conteos()
    assert antes == (len(rows.forecasts), len(rows.models), len(rows.edges), len(rows.assetdays))
    n_loops = sum(e["from_id"] == e["to_id"] for e in rows.edges)
    assert _scalar(neo4j_driver, db, """
        MATCH (f:VolatilityForecast)-[e:EVALUATED_AGAINST]->(f)
        WHERE e.outcome_reason = 'CHAMPION_IS_BENCHMARK' RETURN count(e)""") == n_loops
    # Q1 sanity: AAPL, destino 2026-12-10 → 4 campeones (h = 1, 5, 10, 20) en el mismo AssetDay
    assert sorted(_scalar(neo4j_driver, db, """
        MATCH (:AssetDay {key: $key})-[:HAS_FORECAST]->(f:VolatilityForecast {role: 'champion'})
        RETURN collect(f.horizon_sessions)""", key=assetday_key("AAPL", D_TARGET))) == [1, 5, 10, 20]
    assert _scalar(neo4j_driver, db, gv.CYPHER_SANITY) == 0

    # idempotencia: una segunda corrida no duplica nada
    assert gv.build_graph(RUN_ID, neo4j_driver, engine=None, calendar=calendario, scope=scope, analysis=analysis).ok
    assert conteos() == antes
