"""Tests unitarios de src/graph_common.py: calendario, derivar_destino, fin_de_ventana, comparar y contratos.

Los feriados y fechas esperadas están escritos aquí a propósito (verificados en PostgreSQL el
2026-12-24); el ETL nunca los lleva en el código.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph_common import (  # noqa: E402
    CALENDAR_TOO_SHORT,
    EPS,
    MADE_ON_NOT_SESSION,
    TICKER_CALENDAR_UNSUPPORTED,
    CalendarError,
    DestinoCanonico,
    comparar,
    derivar_destino,
    fin_de_ventana,
    forecast_id,
    load_calendar,
    load_scope,
    validate_columns,
    validate_contract,
    validate_ml_row,
)


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_calendar", ROOT / "scripts" / "generate_calendar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def calendario(tmp_path_factory):
    pytest.importorskip("exchange_calendars")
    gen = _load_generator()
    rows, meta = gen.build_calendar_rows("XNYS", date(2026, 1, 1), date(2027, 12, 31))
    out = tmp_path_factory.mktemp("calendars") / "XNYS.csv"
    gen.write_calendar(rows, meta, out)
    return load_calendar(out)


# ═════════════════════════════════════════════════════════════════════════════
# Calendario
# ═════════════════════════════════════════════════════════════════════════════
def test_calendario_metadatos(calendario):
    assert calendario.code == "XNYS"
    assert calendario.calendar_source == "exchange_calendars:XNYS"
    assert calendario.calendar_generated_at is not None
    assert calendario.start == date(2026, 1, 1) and calendario.end == date(2027, 12, 31)


@pytest.mark.parametrize("dia, nombre", [
    (date(2026, 9, 7), "Labor Day"),
    (date(2026, 11, 26), "Thanksgiving"),
    (date(2026, 12, 25), "Christmas"),
])
def test_feriados_nyse(calendario, dia, nombre):
    d = calendario.day(dia)
    assert not d.is_trading_day
    assert d.non_trading_reason == "HOLIDAY"
    assert d.holiday_name == nombre
    assert d.session_index is None


def test_fin_de_semana_y_cierre_anticipado(calendario):
    assert calendario.day(date(2026, 12, 19)).non_trading_reason == "WEEKEND"
    assert calendario.is_early_close(date(2026, 11, 27))
    assert calendario.is_early_close(date(2026, 12, 24))
    assert not calendario.is_early_close(date(2026, 12, 23))


def test_navegacion_de_sesiones(calendario):
    assert calendario.next_session(date(2026, 12, 24)) == date(2026, 12, 28)
    assert calendario.prev_session(date(2026, 12, 28)) == date(2026, 12, 24)
    assert calendario.next_session(date(2026, 12, 26)) == date(2026, 12, 28)   # desde un sábado
    i = calendario.session_index(date(2026, 12, 24))
    assert calendario.session_index(date(2026, 12, 28)) == i + 1
    assert calendario.session_at(i) == date(2026, 12, 24)


# ═════════════════════════════════════════════════════════════════════════════
# derivar_destino (los 5 casos verificados en PostgreSQL)
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("made_on, esperado", [
    (date(2026, 12, 18), date(2026, 12, 21)),   # vie → lun
    (date(2026, 11, 25), date(2026, 11, 27)),   # mié → vie (Thanksgiving)
    (date(2026, 9, 4), date(2026, 9, 8)),       # vie → mar (Labor Day)
    (date(2026, 12, 24), date(2026, 12, 28)),   # jue → lun (Christmas + fin de semana)
    (date(2026, 10, 13), date(2026, 10, 14)),   # mar → mié
])
def test_derivar_destino_casos_verificados(calendario, made_on, esperado):
    assert derivar_destino("AAPL", made_on, calendario, esperado) == DestinoCanonico(esperado, esperado, None)


def test_anomalia_2026_10_13_reported_mismatch(calendario):
    res = derivar_destino("MSFT", date(2026, 10, 13), calendario, date(2026, 10, 15))
    assert res == DestinoCanonico(date(2026, 10, 14), date(2026, 10, 15), "REPORTED_MISMATCH")


def test_reported_missing(calendario):
    res = derivar_destino("AAPL", date(2026, 12, 18), calendario, None)
    assert res == DestinoCanonico(date(2026, 12, 21), None, "REPORTED_MISSING")


def test_acepta_timestamp_de_pandas(calendario):
    res = derivar_destino("AAPL", pd.Timestamp("2026-12-18"), calendario, pd.Timestamp("2026-12-21"))
    assert res == DestinoCanonico(date(2026, 12, 21), date(2026, 12, 21), None)


def test_made_on_no_habil(calendario):
    with pytest.raises(CalendarError) as exc:
        derivar_destino("AAPL", date(2026, 12, 19), calendario)      # sábado
    assert exc.value.code == MADE_ON_NOT_SESSION
    issue = exc.value.to_issue("ml")
    assert (issue.severity, issue.code, issue.ticker, issue.made_on) == ("ERROR", MADE_ON_NOT_SESSION, "AAPL",
                                                                          date(2026, 12, 19))


def test_made_on_feriado(calendario):
    with pytest.raises(CalendarError) as exc:
        derivar_destino("AAPL", date(2026, 11, 26), calendario)
    assert exc.value.code == MADE_ON_NOT_SESSION


def test_calendario_corto(calendario):
    ultima = max(d.date for d in calendario.days_between(calendario.start, calendario.end) if d.is_trading_day)
    with pytest.raises(CalendarError) as exc:
        derivar_destino("AAPL", ultima, calendario)
    assert exc.value.code == CALENDAR_TOO_SHORT
    with pytest.raises(CalendarError) as exc:
        derivar_destino("AAPL", date(2025, 6, 2), calendario)
    assert exc.value.code == CALENDAR_TOO_SHORT


def test_ticker_con_otro_calendario(calendario):
    cal = calendario.with_ticker_calendars({"BTC-USD": "CRYPTO_24_7"})
    with pytest.raises(CalendarError) as exc:
        derivar_destino("BTC-USD", date(2026, 12, 18), cal)
    assert exc.value.code == TICKER_CALENDAR_UNSUPPORTED
    assert derivar_destino("AAPL", date(2026, 12, 18), cal).target_canonico == date(2026, 12, 21)


# ═════════════════════════════════════════════════════════════════════════════
# fin_de_ventana (ventanas NYSE verificadas en volatility.forecast_history)
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("h, esperado", [
    (1, date(2026, 12, 15)),
    (5, date(2026, 12, 21)),
    (10, date(2026, 12, 29)),
    (20, date(2027, 1, 13)),
])
def test_fin_de_ventana(calendario, h, esperado):
    assert fin_de_ventana("AAPL", date(2026, 12, 15), h, calendario) == esperado


def test_fin_de_ventana_invalida(calendario):
    with pytest.raises(ValueError):
        fin_de_ventana("AAPL", date(2026, 12, 15), 0, calendario)
    with pytest.raises(ValueError):
        fin_de_ventana("AAPL", date(2026, 12, 19), 1, calendario)      # sábado no es destino


# ═════════════════════════════════════════════════════════════════════════════
# comparar
# ═════════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize("lm, lb, esperado", [
    (None, 1.0, ("PENDING", "PENDING", None)),
    (1.0, None, ("PENDING", "PENDING", None)),
    (float("nan"), 1.0, ("PENDING", "PENDING", None)),
    (1.0, 2.0, ("WIN", "WIN", None)),
    (2.0, 1.0, ("LOSS", "LOSS", None)),
    (1.0, 1.0, ("TIE", "TIE", None)),
    (1.0, 1.0 + EPS / 2, ("TIE", "TIE", None)),
    (1.0, 1.0 + 10 * EPS, ("WIN", "WIN", None)),
])
def test_comparar(lm, lb, esperado):
    assert comparar(lm, lb) == esperado


def test_comparar_forzar_empate():
    assert comparar(1.0, 2.0, forzar_empate="BASELINE_MODEL") == ("TIE", "WIN", "BASELINE_MODEL")
    assert comparar(3.0, 2.0, forzar_empate="BASELINE_MODEL") == ("TIE", "LOSS", "BASELINE_MODEL")
    assert comparar(2.0, 2.0, forzar_empate="CHAMPION_IS_BENCHMARK") == ("TIE", "TIE", "CHAMPION_IS_BENCHMARK")
    assert comparar(None, 2.0, forzar_empate="BASELINE_MODEL") == ("PENDING", "PENDING", None)
    with pytest.raises(ValueError):
        comparar(1.0, 2.0, forzar_empate="OTRO")


# ═════════════════════════════════════════════════════════════════════════════
# Contratos
# ═════════════════════════════════════════════════════════════════════════════
def _ml_row(**overrides) -> dict:
    made, target = date(2026, 12, 9), date(2026, 12, 10)
    mv = "AAPL_GRADIENT_BOOSTING_Q_v1.3_20261007_e5bebc9c_b2571041"
    row = {
        "id": forecast_id("ml", "AAPL", made, 1, mv), "branch": "ml", "ticker": "AAPL", "model_id": mv,
        "made_on": made, "target_date": target, "target_end_date": target, "target_reported": target,
        "target_reported_source": "target_date", "date_flags": [], "horizon_sessions": 1, "role": "champion",
        "is_baseline_model": False, "record_origin": "ORIGINAL", "value": 280.5, "value_label": None,
        "unit": "USD", "lower": 275.0, "upper": 286.0, "band_unit": "USD", "is_evaluated": True, "loss": 0.8,
        "loss_metric": "APE_pct", "exceeded": False, "calib_ratio": None, "last_run_id": "test",
        "model_version": mv, "model_label": "gradient_boosting v1.3", "close_t": 279.0,
        "predicted_return_q05": -0.01, "predicted_return_q50": 0.005, "predicted_return_q95": 0.02,
        "interval_width_pct": 3.9, "error": -2.2, "abs_error": 2.2,
    }
    row.update(overrides)
    return row


def _codes(issues):
    return sorted({i.code for i in issues})


def test_contrato_fila_valida():
    row = _ml_row()
    assert validate_contract([row], "MLForecast") == []
    assert validate_ml_row(row) == []


@pytest.mark.parametrize("override, codigo", [
    ({"ticker": None}, "CONTRACT_REQUIRED"),                                   # 1
    ({"value": math.nan}, "CONTRACT_TYPE"),                                    # 2 NaN
    ({"made_on": pd.Timestamp("2026-12-09")}, "CONTRACT_TYPE"),                # 2 Timestamp
    ({"is_evaluated": 1}, "CONTRACT_TYPE"),                                    # 2 no es bool
    ({"role": "campeon"}, "CONTRACT_ENUM"),                                    # 3
    ({"date_flags": ["OTRA_COSA"]}, "CONTRACT_ENUM"),                          # 3 lista
    ({"horizon_sessions": 5}, "CONTRACT_HORIZON"),                             # 4
    ({"loss": None}, "CONTRACT_EVALUATION"),                                   # 5 evaluado sin loss
    ({"is_evaluated": False, "loss": None}, "CONTRACT_EVALUATION"),            # 5 exceeded sin evaluar
    ({"target_date": date(2026, 12, 9), "target_end_date": date(2026, 12, 9)}, "CONTRACT_DATES"),  # 6
    ({"columna_inventada": 1.0}, "CONTRACT_UNKNOWN_PROPERTY"),
])
def test_contrato_reglas(override, codigo):
    assert codigo in _codes(validate_contract([_ml_row(**override)], "MLForecast"))


def test_contrato_unicidad():                                                   # 7
    a = _ml_row()
    b = _ml_row(id=a["id"] + "-otro")                                           # otro id, mismo campeón
    assert _codes(validate_contract([a, b], "MLForecast")) == ["CONTRACT_UNIQUE"]
    assert "CONTRACT_UNIQUE" in _codes(validate_contract([a, dict(a)], "MLForecast"))
    assert validate_contract([a, _ml_row(id=a["id"] + "-ret", role="challenger")], "MLForecast") == []


def test_columnas_de_origen():                                                  # 8
    df = pd.DataFrame(columns=["ticker", "information_date"])
    issues = validate_columns(df, ["ticker", "information_date", "target_date"], "MLAnalysis.forecasts", "ml")
    assert [i.code for i in issues] == ["MISSING_COLUMNS"] and "target_date" in issues[0].detail
    assert validate_columns(df, ["ticker"], "MLAnalysis.forecasts", "ml") == []


def test_reglas_ml():
    assert _codes(validate_ml_row(_ml_row(id="ml|AAPL|2026-12-09|h1|otra"))) == ["CONTRACT_ML"]
    assert _codes(validate_ml_row(_ml_row(abs_error=None))) == ["CONTRACT_ML"]
    rw = _ml_row(id="ml|AAPL|2026-12-09|h1|benchmark:random_walk", model_id="benchmark|ml|AAPL|random_walk",
                 role="benchmark", is_baseline_model=True, lower=None, upper=None, band_unit=None, exceeded=None,
                 model_version=None, model_label=None, value=279.0)
    assert validate_ml_row(rw) == []
    assert _codes(validate_ml_row(dict(rw, exceeded=True))) == ["CONTRACT_ML"]


def test_contratos_de_model_assetday_y_arista():
    model = {"model_id": "benchmark|ml|AAPL|random_walk", "ticker": "AAPL", "branch": "ml", "family": "random_walk",
             "distribution": None, "window_years": None, "is_baseline_model": True, "is_derived_benchmark": True}
    assert validate_contract([model], "Model") == []
    day = {"key": "AAPL|2026-12-10", "ticker": "AAPL", "target_date": date(2026, 12, 10), "close": 281.0}
    assert validate_contract([day], "AssetDay") == []
    edge = {"loss_metric": "APE_pct", "loss_model": 0.8, "loss_bench": 0.9, "delta": -0.1,
            "outcome": "WIN", "outcome_raw": "WIN", "outcome_reason": None}
    assert validate_contract([edge], "EVALUATED_AGAINST") == []
    assert "CONTRACT_ENUM" in _codes(validate_contract([dict(edge, outcome="EMPATE")], "EVALUATED_AGAINST"))


# ═════════════════════════════════════════════════════════════════════════════
# Alcance
# ═════════════════════════════════════════════════════════════════════════════
def test_scope_del_mvp():
    scope = load_scope()
    sizes = {b: len(scope.tickers_for(b)) for b in ("ml", "markov_vol", "markov_regime", "volatility")}
    assert sizes == {"ml": 7, "markov_vol": 12, "markov_regime": 10, "volatility": 16}
    assert sum(sizes.values()) == 45                    # aristas IN_SCOPE
    assert len(scope.all_tickers) == 16 and "LLY" in scope.all_tickers
    assert scope.excluded_tickers == frozenset({"BTC-USD"})
    assert scope.classify("BTC-USD", "volatility") == "EXCLUDED"
    assert scope.classify("TSLA", "ml") == "UNKNOWN"
    assert scope.calendar_for("AAPL") == "XNYS"
