"""Núcleo compartido del grafo de ontología de Frontend_S (capa de consulta sobre PostgreSQL).

Implementa los contratos del plan del MVP (§1–§3): tipos de reporte, alcance, calendario de
sesiones, destino canónico, comparación contra el benchmark, validación de propiedades y
escritura por lotes en Neo4j 5 Community. Los módulos ``graph_<rama>.py`` lo usan; no escribe
nada por sí mismo salvo lo que le pidan.
"""
from __future__ import annotations

import bisect
import csv
import json
import logging
import math
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCOPE_PATH = PROJECT_ROOT / "config" / "graph_scope.toml"

# ═════════════════════════════════════════════════════════════════════════════
# Vocabulario cerrado (plan §1.3, §1.6)
# ═════════════════════════════════════════════════════════════════════════════
Severity = Literal["ERROR", "WARNING", "INFO"]
EPS = 1e-12

BRANCHES = ("ml", "markov_vol", "markov_regime", "volatility")
ROLES = ("champion", "challenger", "benchmark")
UNITS = ("USD", "pct_daily_sigma", "probability", "label", "ann_vol_decimal")
BAND_UNITS = ("USD", "pct_log_return", "cum_simple_return_decimal")
LOSS_METRICS = ("APE_pct", "QLIKE", "ZERO_ONE")
TARGET_REPORTED_SOURCES = ("target_date", "forecast_for_date", "evaluation_date", "target_start_date", "none")
DATE_FLAGS = ("REPORTED_MISSING", "REPORTED_MISMATCH", "REPORTED_END_MISMATCH")
OUTCOMES = ("WIN", "TIE", "LOSS", "PENDING")
OUTCOME_REASONS = ("BASELINE_MODEL", "CHAMPION_IS_BENCHMARK")
HORIZONS: dict[str, tuple[int, ...]] = {"ml": (1,), "markov_vol": (1,), "markov_regime": (1,),
                                        "volatility": (1, 5, 10, 20)}

# Códigos de Issue del calendario (plan §3.3)
TICKER_CALENDAR_UNSUPPORTED = "TICKER_CALENDAR_UNSUPPORTED"
MADE_ON_NOT_SESSION = "MADE_ON_NOT_SESSION"
CALENDAR_TOO_SHORT = "CALENDAR_TOO_SHORT"


# ═════════════════════════════════════════════════════════════════════════════
# Reportes (plan §3.1)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Issue:
    severity: Severity
    code: str                     # 'REPORTED_MISMATCH', 'TICKER_EXCLUDED', 'UNKNOWN_TICKER', ...
    branch: str
    ticker: str | None = None
    made_on: date | None = None
    detail: str = ""


@dataclass
class GraphRunReport:
    run_id: str
    branch: str                                   # 'ml' | 'markov' | 'volatility'
    rows_source: dict[str, int]                   # por sub-rama
    rows_excluded: dict[str, int]                 # por motivo
    expected: dict[tuple[str, str, str], int]     # (sub_rama, ticker, role) -> n esperado (lo usa V1)
    forecasts_written: int
    edges_evaluated_against: int
    assetdays_merged: int
    data_as_of: dict[str, date]                   # max(made_on) por sub-rama
    issues: list[Issue] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(i.severity == "ERROR" for i in self.issues)

    def exclude(self, reason: str, n: int = 1) -> None:
        self.rows_excluded[reason] = self.rows_excluded.get(reason, 0) + int(n)

    def count(self, severity: Severity) -> int:
        return sum(i.severity == severity for i in self.issues)


class DestinoCanonico(NamedTuple):
    target_canonico: date
    target_reported: date | None
    flag_anomalia: Literal["REPORTED_MISSING", "REPORTED_MISMATCH"] | None


class CalendarError(Exception):
    """Error de calendario con su código de Issue (TICKER_CALENDAR_UNSUPPORTED, MADE_ON_NOT_SESSION,
    CALENDAR_TOO_SHORT)."""

    def __init__(self, code: str, detail: str, ticker: str | None = None, made_on: date | None = None):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.ticker = ticker
        self.made_on = made_on

    def to_issue(self, branch: str) -> Issue:
        return Issue("ERROR", self.code, branch, self.ticker, self.made_on, self.detail)


# ═════════════════════════════════════════════════════════════════════════════
# Conversión a tipos nativos (Neo4j no acepta NaN, Timestamp ni escalares de numpy)
# ═════════════════════════════════════════════════════════════════════════════
def is_missing(value: Any) -> bool:
    if value is None or value is pd.NaT:
        return True
    if isinstance(value, (list, tuple, dict, set, str)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def as_date(value: Any) -> date | None:
    """Timestamp / datetime / datetime64 / 'YYYY-MM-DD' → ``datetime.date``; NaT/None → None."""
    if is_missing(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).date()
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    raise TypeError(f"No se puede convertir {value!r} ({type(value).__name__}) a date")


def as_float(value: Any) -> float | None:
    """Número finito → float nativo; NaN/inf/None → None."""
    if is_missing(value):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def as_bool(value: Any) -> bool | None:
    return None if is_missing(value) else bool(value)


def as_int(value: Any) -> int | None:
    return None if is_missing(value) else int(value)


def as_str(value: Any) -> str | None:
    return None if is_missing(value) else str(value)


# ═════════════════════════════════════════════════════════════════════════════
# Identificadores (plan §1.5)
# ═════════════════════════════════════════════════════════════════════════════
def assetday_key(ticker: str, target: Any) -> str:
    return f"{ticker}|{as_date(target):%Y-%m-%d}"


def forecast_id(branch: str, ticker: str, made_on: Any, horizon: int, clave: str) -> str:
    return f"{branch}|{ticker}|{as_date(made_on):%Y-%m-%d}|h{int(horizon)}|{clave}"


def benchmark_clave(method: str) -> str:
    return f"benchmark:{method}"


def benchmark_model_id(branch: str, ticker: str, method: str) -> str:
    return f"benchmark|{branch}|{ticker}|{method}"


def volatility_model_id(ticker: str, window_years: int, model: str) -> str:
    return f"volatility|{ticker}|{int(window_years)}y|{model}"


def volatility_clave(run_role: str, window_years: int, model: str) -> str:
    return f"{run_role}|{int(window_years)}y|{model}"


# ═════════════════════════════════════════════════════════════════════════════
# Alcance (config/graph_scope.toml)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class BranchScope:
    id: str
    schema: str
    benchmark: str
    tickers: tuple[str, ...]


@dataclass(frozen=True)
class ScopeConfig:
    branches: Mapping[str, BranchScope]
    excluded_tickers: frozenset[str]
    calendar_default: str
    calendar_dir: Path
    calendar_per_ticker: Mapping[str, str]

    def tickers_for(self, branch: str) -> tuple[str, ...]:
        return self.branches[branch].tickers

    @property
    def all_tickers(self) -> tuple[str, ...]:
        return tuple(sorted({t for b in self.branches.values() for t in b.tickers}))

    def calendar_for(self, ticker: str) -> str:
        return self.calendar_per_ticker.get(ticker, self.calendar_default)

    def calendar_path(self, code: str | None = None) -> Path:
        return self.calendar_dir / f"{code or self.calendar_default}.csv"

    def ticker_calendars(self) -> dict[str, str]:
        return {t: self.calendar_for(t) for t in self.all_tickers}

    def classify(self, ticker: str, branch: str) -> Literal["IN_SCOPE", "EXCLUDED", "UNKNOWN"]:
        if ticker in self.branches[branch].tickers:
            return "IN_SCOPE"
        if ticker in self.excluded_tickers:
            return "EXCLUDED"
        return "UNKNOWN"


def load_scope(path: str | Path = DEFAULT_SCOPE_PATH) -> ScopeConfig:
    path = Path(path)
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    branches: dict[str, BranchScope] = {}
    for bid, cfg in raw.get("branch", {}).items():
        if bid not in BRANCHES:
            raise ValueError(f"{path}: rama desconocida '{bid}' (válidas: {BRANCHES})")
        tickers = tuple(cfg["tickers"])
        if len(set(tickers)) != len(tickers):
            raise ValueError(f"{path}: tickers duplicados en la rama {bid}")
        branches[bid] = BranchScope(bid, cfg["schema"], cfg["benchmark"], tickers)
    missing = set(BRANCHES) - set(branches)
    if missing:
        raise ValueError(f"{path}: faltan las ramas {sorted(missing)}")
    excluded = frozenset(raw.get("excluded_tickers", []))
    clash = excluded & {t for b in branches.values() for t in b.tickers}
    if clash:
        raise ValueError(f"{path}: tickers a la vez en alcance y excluidos: {sorted(clash)}")
    cal = raw.get("calendar", {})
    cal_dir = Path(cal.get("dir", "data/calendars"))
    return ScopeConfig(
        branches=branches,
        excluded_tickers=excluded,
        calendar_default=cal.get("default", "XNYS"),
        calendar_dir=cal_dir if cal_dir.is_absolute() else PROJECT_ROOT / cal_dir,
        calendar_per_ticker=dict(cal.get("per_ticker", {})),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Calendario de sesiones (plan §4)
# ═════════════════════════════════════════════════════════════════════════════
class CalendarDay(NamedTuple):
    date: date
    is_trading_day: bool
    is_early_close: bool
    session_index: int | None
    non_trading_reason: str | None
    holiday_name: str | None


class TradingCalendar:
    """Calendario de un mercado cargado desde ``data/calendars/<código>.csv`` + ``.meta.json``."""

    def __init__(self, code: str, days: Sequence[CalendarDay], meta: Mapping[str, Any],
                 ticker_calendars: Mapping[str, str] | None = None) -> None:
        if not days:
            raise ValueError("Calendario vacío")
        self.code = code
        self.meta = dict(meta)
        self.calendar_source = str(meta.get("source", ""))
        generated = meta.get("generated_at")
        self.calendar_generated_at = datetime.fromisoformat(generated) if generated else None
        self._days = {d.date: d for d in days}
        self._sessions = [d.date for d in days if d.is_trading_day]
        self._first_index = self._days[self._sessions[0]].session_index if self._sessions else None
        self.start = days[0].date
        self.end = days[-1].date
        self._ticker_calendars = dict(ticker_calendars or {})

    # — selección por ticker —
    def for_ticker(self, ticker: str) -> TradingCalendar:
        code = self._ticker_calendars.get(ticker, self.code)
        if code != self.code:
            raise CalendarError(TICKER_CALENDAR_UNSUPPORTED,
                                f"{ticker} usa el calendario {code}; el cargado es {self.code}", ticker)
        return self

    def with_ticker_calendars(self, ticker_calendars: Mapping[str, str]) -> TradingCalendar:
        days = [self._days[d] for d in sorted(self._days)]
        return TradingCalendar(self.code, days, self.meta, ticker_calendars)

    # — consultas —
    def covers(self, d: Any) -> bool:
        d = as_date(d)
        return d is not None and self.start <= d <= self.end

    def _day(self, d: Any) -> CalendarDay:
        d = as_date(d)
        if d is None or not (self.start <= d <= self.end):
            raise CalendarError(CALENDAR_TOO_SHORT,
                                f"{d} fuera del calendario {self.code} ({self.start} → {self.end}); regenerarlo")
        return self._days[d]

    def day(self, d: Any) -> CalendarDay:
        return self._day(d)

    def is_trading_day(self, d: Any) -> bool:
        return self._day(d).is_trading_day

    def is_early_close(self, d: Any) -> bool:
        return self._day(d).is_early_close

    def session_index(self, d: Any) -> int | None:
        return self._day(d).session_index

    def next_session(self, d: Any) -> date:
        """Primera sesión estrictamente posterior a ``d``."""
        d = self._day(d).date
        i = bisect.bisect_right(self._sessions, d)
        if i >= len(self._sessions):
            raise CalendarError(CALENDAR_TOO_SHORT, f"no hay sesión posterior a {d} en {self.code} (fin {self.end})")
        return self._sessions[i]

    def prev_session(self, d: Any) -> date:
        """Última sesión estrictamente anterior a ``d``."""
        d = self._day(d).date
        i = bisect.bisect_left(self._sessions, d) - 1
        if i < 0:
            raise CalendarError(CALENDAR_TOO_SHORT, f"no hay sesión anterior a {d} en {self.code} (inicio {self.start})")
        return self._sessions[i]

    def session_at(self, index: int) -> date:
        pos = index - (self._first_index or 1)
        if pos < 0 or pos >= len(self._sessions):
            raise CalendarError(CALENDAR_TOO_SHORT, f"session_index {index} fuera del calendario {self.code}")
        return self._sessions[pos]

    def days_between(self, start: Any, end: Any) -> list[CalendarDay]:
        a, b = self._day(start).date, self._day(end).date
        return [self._days[d] for d in sorted(self._days) if a <= d <= b]


def _parse_bool(text: str) -> bool:
    t = text.strip().lower()
    if t not in ("true", "false"):
        raise ValueError(f"booleano inválido en el calendario: {text!r}")
    return t == "true"


def load_calendar(csv_path: str | Path, ticker_calendars: Mapping[str, str] | None = None) -> TradingCalendar:
    """Carga ``csv_path`` y su ``.meta.json``; verifica continuidad e índices."""
    csv_path = Path(csv_path)
    meta_path = csv_path.with_suffix(".meta.json")
    if not csv_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Falta {csv_path} o {meta_path}: ejecutar scripts/generate_calendar.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    days: list[CalendarDay] = []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            days.append(CalendarDay(
                date=date.fromisoformat(row["date"]),
                is_trading_day=_parse_bool(row["is_trading_day"]),
                is_early_close=_parse_bool(row["is_early_close"]),
                session_index=int(row["session_index"]) if row["session_index"] else None,
                non_trading_reason=row["non_trading_reason"] or None,
                holiday_name=row["holiday_name"] or None,
            ))
    _check_calendar(days, meta, csv_path)
    return TradingCalendar(meta.get("calendar", csv_path.stem), days, meta, ticker_calendars)


def _check_calendar(days: list[CalendarDay], meta: Mapping[str, Any], path: Path) -> None:
    if not days:
        raise ValueError(f"{path}: calendario vacío")
    prev_idx = None
    for prev, cur in zip(days, days[1:]):
        if (cur.date - prev.date).days != 1:
            raise ValueError(f"{path}: días no consecutivos entre {prev.date} y {cur.date}")
    for d in days:
        if d.is_trading_day:
            if d.session_index is None or d.non_trading_reason is not None:
                raise ValueError(f"{path}: sesión {d.date} sin session_index o con non_trading_reason")
            if prev_idx is not None and d.session_index != prev_idx + 1:
                raise ValueError(f"{path}: session_index no correlativo en {d.date}")
            prev_idx = d.session_index
        elif d.session_index is not None or d.non_trading_reason not in ("WEEKEND", "HOLIDAY") or d.is_early_close:
            raise ValueError(f"{path}: día no hábil {d.date} mal formado")
    n_sessions = sum(d.is_trading_day for d in days)
    if "n_sessions" in meta and int(meta["n_sessions"]) != n_sessions:
        raise ValueError(f"{path}: n_sessions del .meta.json ({meta['n_sessions']}) ≠ {n_sessions}")
    for key, value in (("start", days[0].date), ("end", days[-1].date)):
        if key in meta and date.fromisoformat(meta[key]) != value:
            raise ValueError(f"{path}: {key} del .meta.json ({meta[key]}) ≠ {value}")


# ═════════════════════════════════════════════════════════════════════════════
# Destino canónico y comparación (plan §3.3 y §3.6)
# ═════════════════════════════════════════════════════════════════════════════
def derivar_destino(ticker: str, made_on: Any, calendario: TradingCalendar,
                    target_reported: Any = None) -> DestinoCanonico:
    """Destino canónico = primera sesión del calendario del ticker estrictamente posterior a ``made_on``.

    1. calendario del ticker (si no está soportado → TICKER_CALENDAR_UNSUPPORTED)
    2. ``made_on`` debe ser sesión (→ MADE_ON_NOT_SESSION)
    3. siguiente sesión (fuera de rango → CALENDAR_TOO_SHORT)
    4. flag: REPORTED_MISSING si no hay fecha reportada; REPORTED_MISMATCH si difiere de la canónica
    """
    made = as_date(made_on)
    if made is None:
        raise CalendarError(MADE_ON_NOT_SESSION, "made_on nulo", ticker)
    cal = calendario.for_ticker(ticker)
    try:
        trading = cal.is_trading_day(made)
    except CalendarError as exc:
        raise CalendarError(exc.code, exc.detail, ticker, made) from None
    if not trading:
        raise CalendarError(MADE_ON_NOT_SESSION, f"{made} no es sesión en {cal.code}", ticker, made)
    try:
        target = cal.next_session(made)
    except CalendarError as exc:
        raise CalendarError(exc.code, exc.detail, ticker, made) from None
    reported = as_date(target_reported)
    if reported is None:
        flag = "REPORTED_MISSING"
    elif reported != target:
        flag = "REPORTED_MISMATCH"
    else:
        flag = None
    return DestinoCanonico(target, reported, flag)


def fin_de_ventana(ticker: str, target_canonico: Any, horizon_sessions: int, calendario: TradingCalendar) -> date:
    """Última sesión de una ventana de ``horizon_sessions`` sesiones que empieza en ``target_canonico``."""
    if int(horizon_sessions) < 1:
        raise ValueError(f"horizon_sessions debe ser ≥ 1 (recibido {horizon_sessions})")
    cal = calendario.for_ticker(ticker)
    target = as_date(target_canonico)
    idx = cal.session_index(target)
    if idx is None:
        raise ValueError(f"{target} no es sesión en {cal.code}: no puede ser destino canónico")
    return cal.session_at(idx + int(horizon_sessions) - 1)


def comparar(loss_model: float | None, loss_bench: float | None, *,
             forzar_empate: Literal["BASELINE_MODEL", "CHAMPION_IS_BENCHMARK"] | None = None
             ) -> tuple[str, str, str | None]:
    """(outcome, outcome_raw, outcome_reason). Menor pérdida gana; |Δ| ≤ EPS es empate.

    Con ``forzar_empate`` y un resultado distinto de PENDING devuelve ('TIE', raw, motivo).
    """
    lm, lb = as_float(loss_model), as_float(loss_bench)
    if lm is None or lb is None:
        raw = "PENDING"
    elif lm < lb - EPS:
        raw = "WIN"
    elif lm > lb + EPS:
        raw = "LOSS"
    else:
        raw = "TIE"
    if forzar_empate is not None:
        if forzar_empate not in OUTCOME_REASONS:
            raise ValueError(f"forzar_empate inválido: {forzar_empate!r}")
        if raw != "PENDING":
            return "TIE", raw, forzar_empate
    return raw, raw, None


# ═════════════════════════════════════════════════════════════════════════════
# Contratos de propiedades (plan §1.2–§1.4 y tabla de §2)
# ═════════════════════════════════════════════════════════════════════════════
Kind = Literal["str", "date", "float", "int", "bool", "list[str]"]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: Kind
    required: bool = False
    enum: tuple[Any, ...] | None = None


FORECAST_CORE: tuple[FieldSpec, ...] = (
    FieldSpec("id", "str", True),
    FieldSpec("branch", "str", True, BRANCHES),
    FieldSpec("ticker", "str", True),
    FieldSpec("model_id", "str", True),
    FieldSpec("made_on", "date", True),
    FieldSpec("target_date", "date", True),
    FieldSpec("target_end_date", "date", True),
    FieldSpec("target_reported", "date"),
    FieldSpec("target_reported_source", "str", True, TARGET_REPORTED_SOURCES),
    FieldSpec("date_flags", "list[str]", True, DATE_FLAGS),
    FieldSpec("horizon_sessions", "int", True),
    FieldSpec("role", "str", True, ROLES),
    FieldSpec("is_baseline_model", "bool", True),
    FieldSpec("record_origin", "str"),
    FieldSpec("value", "float"),
    FieldSpec("value_label", "str"),
    FieldSpec("unit", "str", True, UNITS),
    FieldSpec("lower", "float"),
    FieldSpec("upper", "float"),
    FieldSpec("band_unit", "str", False, BAND_UNITS),
    FieldSpec("is_evaluated", "bool", True),
    FieldSpec("loss", "float"),
    FieldSpec("loss_metric", "str", True, LOSS_METRICS),
    FieldSpec("exceeded", "bool"),
    FieldSpec("calib_ratio", "float"),
    FieldSpec("last_run_id", "str", True),
)

ML_FORECAST_EXTRA: tuple[FieldSpec, ...] = (
    FieldSpec("model_version", "str"),
    FieldSpec("model_label", "str"),
    FieldSpec("close_t", "float", True),
    FieldSpec("predicted_return_q05", "float"),
    FieldSpec("predicted_return_q50", "float"),
    FieldSpec("predicted_return_q95", "float"),
    FieldSpec("interval_width_pct", "float"),
    FieldSpec("error", "float"),
    FieldSpec("abs_error", "float"),
)

# — Markov (plan §1.4) —
MARKOV_VOL_TARGET_SOURCES = ("forecast_for_date", "none")            # nunca msgarch evaluation_date (procesamiento)
MARKOV_REGIME_TARGET_SOURCES = ("forecast_for_date", "evaluation_date", "none")
VOL_REGIME_LABELS = ("LOW_VOL", "HIGH_VOL")
PRICE_REGIME_LABELS = ("BEAR", "NORMAL", "BULL")

MARKOV_VOL_FORECAST_EXTRA: tuple[FieldSpec, ...] = (
    FieldSpec("model_version", "str"),
    FieldSpec("model_spec", "str"),                 # ← model (la especificación varía dentro de un model_version)
    FieldSpec("distribution", "str"),
    FieldSpec("forecast_regime", "str", False, VOL_REGIME_LABELS),
    FieldSpec("forecast_prob_high", "float"),
    FieldSpec("current_regime", "str", False, VOL_REGIME_LABELS),
    FieldSpec("realized_filtered_regime", "str", False, VOL_REGIME_LABELS),
    FieldSpec("regime_hit", "bool"),
)

MARKOV_REGIME_FORECAST_EXTRA: tuple[FieldSpec, ...] = (
    FieldSpec("run_id", "str"),                     # uuid de la corrida de Markov (no confundir con last_run_id)
    FieldSpec("pipeline_version", "str"),
    FieldSpec("current_regime", "str", True, PRICE_REGIME_LABELS),
    FieldSpec("forecast_prob_bear", "float"),
    FieldSpec("forecast_prob_normal", "float"),
    FieldSpec("forecast_prob_bull", "float"),
    FieldSpec("next_filtered_regime", "str", False, PRICE_REGIME_LABELS),
    FieldSpec("log_loss", "float"),
    FieldSpec("brier_score", "float"),
    FieldSpec("is_valid_for_metrics", "bool"),      # ← is_valid
)

# — Volatilidad (plan §1.4) —
BAND_Z = 1.96                                   # = Z_95 de markov_reporting y volatility_reporting (lo verifica un test)
VOL_BENCH_MODEL = "EWMA(0.94)"                  # = volatility_reporting.BENCH_MODEL (lo verifica un test)
VOL_RUN_ROLES = ("CHAMPION_REFERENCE", "CHALLENGER")
VOL_CURRENT_REGIMES = ("LOW", "NORMAL", "HIGH", "EXTREME")

VOLATILITY_FORECAST_EXTRA: tuple[FieldSpec, ...] = (
    FieldSpec("run_role", "str", True, VOL_RUN_ROLES),      # ← role de la fuente
    FieldSpec("window_years", "int", True),
    FieldSpec("model", "str", True),
    FieldSpec("distribution", "str"),
    FieldSpec("forecast_variance", "float", True),
    FieldSpec("forecast_daily_volatility", "float"),
    FieldSpec("current_regime", "str", False, VOL_CURRENT_REGIMES),
    FieldSpec("error_pp", "float"),
    FieldSpec("abs_error_pp", "float"),
    FieldSpec("realized_ann_vol", "float"),
    FieldSpec("coverage", "float"),
)

MODEL_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("model_id", "str", True),
    FieldSpec("ticker", "str", True),
    FieldSpec("branch", "str", True, BRANCHES),
    FieldSpec("family", "str", True),
    FieldSpec("distribution", "str"),
    FieldSpec("window_years", "int"),
    FieldSpec("is_baseline_model", "bool", True),
    FieldSpec("is_derived_benchmark", "bool", True),
)

ASSET_DAY_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("key", "str", True),
    FieldSpec("ticker", "str", True),
    FieldSpec("target_date", "date", True),
    FieldSpec("close", "float"),
    FieldSpec("close_source", "str"),
    FieldSpec("return_log_pct", "float"),
    FieldSpec("return_log_vol", "float"),      # log-retorno decimal de Volatilidad (ret); NO es simple (ver V7)
)

EVALUATED_AGAINST_SPEC: tuple[FieldSpec, ...] = (
    FieldSpec("loss_metric", "str", True, LOSS_METRICS),
    FieldSpec("loss_model", "float"),
    FieldSpec("loss_bench", "float"),
    FieldSpec("delta", "float"),
    FieldSpec("outcome", "str", True, OUTCOMES),
    FieldSpec("outcome_raw", "str", True, OUTCOMES),
    FieldSpec("outcome_reason", "str", False, OUTCOME_REASONS),
)

CONTRACTS: dict[str, tuple[FieldSpec, ...]] = {
    "Forecast": FORECAST_CORE,
    "MLForecast": FORECAST_CORE + ML_FORECAST_EXTRA,
    "MarkovVolForecast": FORECAST_CORE + MARKOV_VOL_FORECAST_EXTRA,
    "MarkovRegimeForecast": FORECAST_CORE + MARKOV_REGIME_FORECAST_EXTRA,
    "VolatilityForecast": FORECAST_CORE + VOLATILITY_FORECAST_EXTRA,
    "Model": MODEL_SPEC,
    "AssetDay": ASSET_DAY_SPEC,
    "EVALUATED_AGAINST": EVALUATED_AGAINST_SPEC,
}
FORECAST_LABELS = ("Forecast", "MLForecast", "MarkovVolForecast", "MarkovRegimeForecast", "VolatilityForecast")
_UNIQUE_KEY = {**{lbl: "id" for lbl in FORECAST_LABELS}, "Model": "model_id", "AssetDay": "key"}


def _type_ok(value: Any, kind: Kind) -> bool:
    if kind == "str":
        return isinstance(value, str)
    if kind == "date":
        return type(value) is date            # excluye datetime y pd.Timestamp
    if kind == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "bool":
        return isinstance(value, bool)        # excluye numpy.bool_
    if kind == "list[str]":
        return isinstance(value, list) and all(isinstance(x, str) for x in value)
    return False


def validate_contract(rows: Iterable[Mapping[str, Any]], label: str, *, branch: str | None = None) -> list[Issue]:
    """Valida propiedades contra el contrato de ``label`` (plan §2). Todas las fallas son ERROR.

    1 obligatorias presentes y no nulas · 2 tipos nativos (date, float finito, bool, int, str)
    3 valores permitidos · 4 horizonte por rama · 5 is_evaluated ⇒ loss; exceeded ⇒ is_evaluated
    6 made_on < target_date ≤ target_end_date · 7 unicidad de la clave y ≤ 1 campeón por
    (branch, ticker, made_on, horizon) · 8 columnas de origen → ``validate_columns()``.
    Propiedades fuera del contrato: CONTRACT_UNKNOWN_PROPERTY.
    """
    if label not in CONTRACTS:
        raise KeyError(f"Contrato desconocido: {label}")
    specs = {s.name: s for s in CONTRACTS[label]}
    is_forecast = label in FORECAST_LABELS
    issues: list[Issue] = []
    rows = list(rows)

    for row in rows:
        ref = row.get(_UNIQUE_KEY.get(label, ""), "") if label in _UNIQUE_KEY else ""
        row_branch = branch or (row.get("branch") if isinstance(row.get("branch"), str) else "-")
        ticker = row.get("ticker") if isinstance(row.get("ticker"), str) else None
        made_on = row.get("made_on") if type(row.get("made_on")) is date else None

        def err(code: str, msg: str) -> None:
            issues.append(Issue("ERROR", code, row_branch, ticker, made_on, f"{label} {ref}: {msg}".strip()))

        for name in row:
            if name not in specs:
                err("CONTRACT_UNKNOWN_PROPERTY", f"propiedad '{name}' fuera del contrato")
        for spec in specs.values():
            value = row.get(spec.name)
            if value is None:
                if spec.required:
                    err("CONTRACT_REQUIRED", f"falta '{spec.name}'")
                continue
            if not _type_ok(value, spec.kind):
                err("CONTRACT_TYPE", f"'{spec.name}' = {value!r} ({type(value).__name__}) no es {spec.kind} válido")
                continue
            if spec.enum is not None:
                bad = [v for v in value if v not in spec.enum] if spec.kind == "list[str]" else (
                    [value] if value not in spec.enum else [])
                if bad:
                    err("CONTRACT_ENUM", f"'{spec.name}' tiene valores no permitidos {bad}")

        if not is_forecast:
            continue
        h, b = row.get("horizon_sessions"), row.get("branch")
        if b in HORIZONS and _type_ok(h, "int") and h not in HORIZONS[b]:
            err("CONTRACT_HORIZON", f"horizon_sessions={h} no permitido en {b} {HORIZONS[b]}")
        if row.get("is_evaluated") is True and row.get("loss") is None:
            err("CONTRACT_EVALUATION", "is_evaluated sin loss")
        if row.get("exceeded") is not None and row.get("is_evaluated") is not True:
            err("CONTRACT_EVALUATION", "exceeded informado en un pronóstico no evaluado")
        m, t, e = row.get("made_on"), row.get("target_date"), row.get("target_end_date")
        if all(type(x) is date for x in (m, t, e)) and not (m < t <= e):
            err("CONTRACT_DATES", f"no se cumple made_on {m} < target_date {t} ≤ target_end_date {e}")

    key = _UNIQUE_KEY.get(label)
    if key:
        dup = [k for k, n in Counter(r.get(key) for r in rows if r.get(key) is not None).items() if n > 1]
        for k in dup:
            issues.append(Issue("ERROR", "CONTRACT_UNIQUE", branch or "-", None, None, f"{label} {key}={k} duplicado"))
    if is_forecast:
        champ = Counter((r.get("branch"), r.get("ticker"), r.get("made_on"), r.get("horizon_sessions"))
                        for r in rows if r.get("role") == "champion")
        for (b, t, m, h), n in champ.items():
            if n > 1:
                issues.append(Issue("ERROR", "CONTRACT_UNIQUE", branch or b or "-", t, m if type(m) is date else None,
                                    f"{n} campeones para ({b}, {t}, {m}, h={h})"))
    return issues


def validate_ml_row(row: Mapping[str, Any]) -> list[Issue]:
    """Reglas específicas de :MLForecast que el contrato genérico no cubre."""
    issues: list[Issue] = []
    ticker = row.get("ticker") if isinstance(row.get("ticker"), str) else None
    made_on = row.get("made_on") if type(row.get("made_on")) is date else None

    def err(msg: str) -> None:
        issues.append(Issue("ERROR", "CONTRACT_ML", "ml", ticker, made_on, f"MLForecast {row.get('id')}: {msg}"))

    if row.get("branch") != "ml":
        err(f"branch={row.get('branch')!r} (debe ser 'ml')")
    if row.get("horizon_sessions") != 1:
        err(f"horizon_sessions={row.get('horizon_sessions')!r} (ML es siempre 1)")
    if row.get("unit") != "USD" or row.get("loss_metric") != "APE_pct":
        err(f"unit/loss_metric = {row.get('unit')}/{row.get('loss_metric')} (debe ser USD/APE_pct)")
    if row.get("target_end_date") != row.get("target_date"):
        err("target_end_date ≠ target_date con h=1")
    if row.get("target_reported_source") != "target_date":
        err(f"target_reported_source={row.get('target_reported_source')!r} (debe ser 'target_date')")
    if row.get("is_evaluated") is True and (row.get("loss") is None or row.get("abs_error") is None):
        err("is_evaluated sin loss o sin abs_error")
    if ticker is None or made_on is None:
        return issues
    if row.get("role") == "benchmark":
        if row.get("id") != forecast_id("ml", ticker, made_on, 1, benchmark_clave("random_walk")):
            err("id de benchmark fuera de formato")
        if row.get("model_id") != benchmark_model_id("ml", ticker, "random_walk"):
            err("model_id de benchmark fuera de formato")
        if row.get("is_baseline_model") is not True:
            err("el random walk debe tener is_baseline_model=True")
        if any(row.get(k) is not None for k in ("lower", "upper", "band_unit", "exceeded", "model_version")):
            err("el random walk no lleva banda, excedencia ni model_version")
    else:
        mv = row.get("model_version")
        if not mv or row.get("model_id") != mv:
            err("model_id debe ser igual a model_version")
        elif row.get("id") != forecast_id("ml", ticker, made_on, 1, mv):
            err("id fuera de formato")
        if row.get("band_unit") != "USD":
            err("band_unit debe ser USD")
    return issues


def _markov_common_checks(row: Mapping[str, Any], branch: str, unit: str, loss_metric: str,
                          sources: tuple[str, ...], err) -> None:
    if row.get("branch") != branch:
        err(f"branch={row.get('branch')!r} (debe ser '{branch}')")
    if row.get("horizon_sessions") != 1:
        err(f"horizon_sessions={row.get('horizon_sessions')!r} (Markov es siempre 1)")
    if row.get("unit") != unit or row.get("loss_metric") != loss_metric:
        err(f"unit/loss_metric = {row.get('unit')}/{row.get('loss_metric')} (debe ser {unit}/{loss_metric})")
    if row.get("target_end_date") != row.get("target_date"):
        err("target_end_date ≠ target_date con h=1")
    src = row.get("target_reported_source")
    if src not in sources:
        err(f"target_reported_source={src!r} (permitidos {sources})")
    elif (src == "none") != (row.get("target_reported") is None):
        err(f"target_reported_source={src!r} incoherente con target_reported={row.get('target_reported')!r}")
    if row.get("role") not in ("champion", "benchmark"):
        err(f"role={row.get('role')!r}: Markov no tiene challengers")


def validate_markov_vol_row(row: Mapping[str, Any]) -> list[Issue]:
    """Reglas específicas de :MarkovVolForecast (modelo MSGARCH o benchmark hist_vol_20d)."""
    issues: list[Issue] = []
    ticker = row.get("ticker") if isinstance(row.get("ticker"), str) else None
    made_on = row.get("made_on") if type(row.get("made_on")) is date else None

    def err(msg: str) -> None:
        issues.append(Issue("ERROR", "CONTRACT_MARKOV_VOL", "markov_vol", ticker, made_on,
                            f"MarkovVolForecast {row.get('id')}: {msg}"))

    _markov_common_checks(row, "markov_vol", "pct_daily_sigma", "QLIKE", MARKOV_VOL_TARGET_SOURCES, err)
    value, lower, upper = row.get("value"), row.get("lower"), row.get("upper")
    if row.get("band_unit") != "pct_log_return":
        err("band_unit debe ser pct_log_return")
    if not (isinstance(value, float) and value > 0):
        err(f"value (σ diaria) debe ser > 0 (recibido {value!r})")
    elif lower is None or upper is None or not math.isclose(lower, -upper) or upper <= 0:
        err(f"banda ∓z·σ mal formada: lower={lower!r} upper={upper!r}")
    if ticker is None or made_on is None:
        return issues
    if row.get("role") == "benchmark":
        if row.get("id") != forecast_id("markov_vol", ticker, made_on, 1, benchmark_clave("hist_vol_20d")):
            err("id de benchmark fuera de formato")
        if row.get("model_id") != benchmark_model_id("markov_vol", ticker, "hist_vol_20d"):
            err("model_id de benchmark fuera de formato")
        if row.get("is_baseline_model") is not True:
            err("el benchmark hist_vol_20d debe tener is_baseline_model=True")
        if row.get("model_version") is not None:
            err("el benchmark no lleva model_version")
    elif row.get("role") == "champion":
        mv = row.get("model_version")
        if not mv or row.get("model_id") != mv:
            err("model_id debe ser igual a model_version")
        elif row.get("id") != forecast_id("markov_vol", ticker, made_on, 1, mv):
            err("id fuera de formato")
        if row.get("is_baseline_model") is not False:
            err("el modelo MSGARCH no es baseline")
    return issues


def validate_markov_regime_row(row: Mapping[str, Any]) -> list[Issue]:
    """Reglas específicas de :MarkovRegimeForecast (modelo de régimen o benchmark persistence)."""
    issues: list[Issue] = []
    ticker = row.get("ticker") if isinstance(row.get("ticker"), str) else None
    made_on = row.get("made_on") if type(row.get("made_on")) is date else None

    def err(msg: str) -> None:
        issues.append(Issue("ERROR", "CONTRACT_MARKOV_REGIME", "markov_regime", ticker, made_on,
                            f"MarkovRegimeForecast {row.get('id')}: {msg}"))

    _markov_common_checks(row, "markov_regime", "probability", "ZERO_ONE", MARKOV_REGIME_TARGET_SOURCES, err)
    if any(row.get(k) is not None for k in ("lower", "upper", "band_unit", "exceeded", "calib_ratio")):
        err("el régimen no lleva banda, excedencia ni calib_ratio")
    value = row.get("value")
    if not (isinstance(value, float) and 0.0 <= value <= 1.0):
        err(f"value debe ser una probabilidad en [0, 1] (recibido {value!r})")
    if row.get("value_label") not in PRICE_REGIME_LABELS:
        err(f"value_label={row.get('value_label')!r} (permitidos {PRICE_REGIME_LABELS})")
    if row.get("loss") not in (None, 0.0, 1.0):
        err(f"loss ZERO_ONE debe ser 0 o 1 (recibido {row.get('loss')!r})")
    if ticker is None or made_on is None:
        return issues
    if row.get("role") == "benchmark":
        if row.get("id") != forecast_id("markov_regime", ticker, made_on, 1, benchmark_clave("persistence")):
            err("id de benchmark fuera de formato")
        if row.get("model_id") != benchmark_model_id("markov_regime", ticker, "persistence"):
            err("model_id de benchmark fuera de formato")
        if row.get("is_baseline_model") is not True:
            err("el benchmark persistence debe tener is_baseline_model=True")
        if row.get("pipeline_version") is not None:
            err("el benchmark no lleva pipeline_version")
        if value != 1.0 or row.get("value_label") != row.get("current_regime"):
            err("persistence predice current_regime con probabilidad 1.0")
    elif row.get("role") == "champion":
        pv = row.get("pipeline_version")
        if not pv or row.get("model_id") != pv:
            err("model_id debe ser igual a pipeline_version")
        elif row.get("id") != forecast_id("markov_regime", ticker, made_on, 1, pv):
            err("id fuera de formato")
        if row.get("is_baseline_model") is not False:
            err("el modelo de régimen no es baseline")
    return issues


def validate_volatility_row(row: Mapping[str, Any], *, z: float = BAND_Z) -> list[Issue]:
    """Reglas específicas de :VolatilityForecast (campeón, retador o benchmark EWMA de la corrida campeona)."""
    issues: list[Issue] = []
    ticker = row.get("ticker") if isinstance(row.get("ticker"), str) else None
    made_on = row.get("made_on") if type(row.get("made_on")) is date else None

    def err(msg: str) -> None:
        issues.append(Issue("ERROR", "CONTRACT_VOLATILITY", "volatility", ticker, made_on,
                            f"VolatilityForecast {row.get('id')}: {msg}"))

    h = row.get("horizon_sessions")
    if row.get("branch") != "volatility":
        err(f"branch={row.get('branch')!r} (debe ser 'volatility')")
    if h not in HORIZONS["volatility"]:
        err(f"horizon_sessions={h!r} (permitidos {HORIZONS['volatility']})")
    if row.get("unit") != "ann_vol_decimal" or row.get("band_unit") != "cum_simple_return_decimal":
        err(f"unit/band_unit = {row.get('unit')}/{row.get('band_unit')} "
            "(debe ser ann_vol_decimal/cum_simple_return_decimal)")
    if row.get("loss_metric") != "QLIKE":
        err(f"loss_metric={row.get('loss_metric')!r} (debe ser QLIKE)")
    if row.get("target_reported_source") != "target_start_date" or row.get("target_reported") is None:
        err("target_reported debe venir de target_start_date")
    value, var = row.get("value"), row.get("forecast_variance")
    lower, upper = row.get("lower"), row.get("upper")
    if not (isinstance(value, float) and value > 0):
        err(f"value (vol. anualizada) debe ser > 0 (recibido {value!r})")
    if not (isinstance(var, float) and var > 0):
        err(f"forecast_variance debe ser > 0 (recibido {var!r})")
    else:
        band = z * math.sqrt(var)
        if not (isinstance(lower, float) and isinstance(upper, float)
                and math.isclose(upper, band, rel_tol=1e-9, abs_tol=1e-6)
                and math.isclose(lower, -band, rel_tol=1e-9, abs_tol=1e-6)):
            err(f"banda ∓{z}·√var mal formada: lower={lower!r} upper={upper!r} (esperado ±{band})")

    role, model, run_role = row.get("role"), row.get("model"), row.get("run_role")
    is_ewma = model == VOL_BENCH_MODEL
    if role == "benchmark":
        if not is_ewma or row.get("is_baseline_model") is not True or run_role != "CHAMPION_REFERENCE":
            err("el benchmark es el EWMA de la corrida campeona, con is_baseline_model=True")
    elif role in ("champion", "challenger"):
        if row.get("is_baseline_model") is not is_ewma:
            err(f"is_baseline_model={row.get('is_baseline_model')!r} con model={model!r} "
                f"(solo {VOL_BENCH_MODEL} es baseline)")
        expected_run = "CHAMPION_REFERENCE" if role == "champion" else "CHALLENGER"
        if run_role != expected_run:
            err(f"run_role={run_role!r} con role={role!r} (debe ser {expected_run})")
    else:
        err(f"role={role!r} no válido")

    w = row.get("window_years")
    if ticker is None or made_on is None or not isinstance(w, int) or not isinstance(model, str) or h is None:
        return issues
    if row.get("model_id") != volatility_model_id(ticker, w, model):
        err("model_id fuera de formato (volatility|ticker|<w>y|model)")
    clave = benchmark_clave(VOL_BENCH_MODEL) if role == "benchmark" else volatility_clave(str(run_role), w, model)
    if row.get("id") != forecast_id("volatility", ticker, made_on, h, clave):
        err("id fuera de formato")
    return issues


def validate_columns(df: pd.DataFrame, required: Sequence[str], source: str, branch: str) -> list[Issue]:
    """Regla 8 del contrato: el DataFrame de ``run_analysis()`` trae todas las columnas esperadas."""
    missing = [c for c in required if c not in df.columns]
    if not missing:
        return []
    return [Issue("ERROR", "MISSING_COLUMNS", branch, None, None, f"{source}: faltan columnas {missing}")]


# ═════════════════════════════════════════════════════════════════════════════
# Neo4j: esquema, escritura por lotes y lecturas
# ═════════════════════════════════════════════════════════════════════════════
SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT asset_ticker    IF NOT EXISTS FOR (a:Asset)    REQUIRE a.ticker   IS UNIQUE",
    "CREATE CONSTRAINT session_date    IF NOT EXISTS FOR (s:Session)  REQUIRE s.date     IS UNIQUE",
    "CREATE CONSTRAINT assetday_key    IF NOT EXISTS FOR (d:AssetDay) REQUIRE d.key      IS UNIQUE",
    "CREATE CONSTRAINT model_id        IF NOT EXISTS FOR (m:Model)    REQUIRE m.model_id IS UNIQUE",
    "CREATE CONSTRAINT forecast_id     IF NOT EXISTS FOR (f:Forecast) REQUIRE f.id       IS UNIQUE",
    "CREATE CONSTRAINT branch_id       IF NOT EXISTS FOR (b:Branch)   REQUIRE b.id       IS UNIQUE",
    "CREATE CONSTRAINT run_id          IF NOT EXISTS FOR (r:Run)      REQUIRE r.run_id   IS UNIQUE",
    "CREATE INDEX forecast_lookup   IF NOT EXISTS FOR (f:Forecast) ON (f.ticker, f.target_date, f.branch, f.horizon_sessions)",
    "CREATE INDEX forecast_made_on  IF NOT EXISTS FOR (f:Forecast) ON (f.ticker, f.made_on)",
    "CREATE INDEX forecast_role     IF NOT EXISTS FOR (f:Forecast) ON (f.role)",
    "CREATE INDEX assetday_lookup   IF NOT EXISTS FOR (d:AssetDay) ON (d.ticker, d.target_date)",
    "CREATE INDEX session_trading   IF NOT EXISTS FOR (s:Session)  ON (s.is_trading_day)",
)


def ensure_schema(driver, database: str) -> None:
    """Crea (idempotente) las 7 restricciones y los 5 índices del plan §2."""
    for stmt in SCHEMA_STATEMENTS:
        driver.execute_query(stmt, database_=database)


def _run_batch(tx, cypher: str, batch: list[dict]) -> None:
    tx.run(cypher, rows=batch).consume()


def write_batches(driver, database: str, cypher: str, rows: Sequence[dict], batch_size: int = 1000) -> int:
    """Ejecuta ``cypher`` (que debe empezar con ``UNWIND $rows AS r``) en lotes; devuelve filas enviadas."""
    if batch_size < 1:
        raise ValueError("batch_size debe ser ≥ 1")
    total = 0
    with driver.session(database=database) as session:
        for i in range(0, len(rows), batch_size):
            batch = list(rows[i:i + batch_size])
            session.execute_write(_run_batch, cypher, batch)
            total += len(batch)
    return total


def read_query(driver, database: str, cypher: str, **params: Any) -> list[dict]:
    from neo4j import RoutingControl

    records, _, _ = driver.execute_query(cypher, parameters_=params, routing_=RoutingControl.READ, database_=database)
    return [r.data() for r in records]


CYPHER_PRECHECK_ASSETS = """// graph:precheck_assets
UNWIND $tickers AS t
OPTIONAL MATCH (a:Asset {ticker: t})
WITH t, a WHERE a IS NULL
RETURN collect(t) AS missing"""

CYPHER_PRECHECK_SESSIONS = """// graph:precheck_sessions
UNWIND $dates AS d
OPTIONAL MATCH (s:Session {date: d})
WITH d, s WHERE s IS NULL
RETURN collect(d) AS missing"""


def check_prerequisites(driver, database: str, branch: str, tickers: Sequence[str],
                        dates: Sequence[date]) -> list[Issue]:
    """Los :Asset y :Session que escribe el orquestador deben existir antes de cargar una rama."""
    issues: list[Issue] = []
    for cypher, params, what in ((CYPHER_PRECHECK_ASSETS, {"tickers": list(tickers)}, ":Asset"),
                                 (CYPHER_PRECHECK_SESSIONS, {"dates": list(dates)}, ":Session")):
        res = read_query(driver, database, cypher, **params)
        missing = res[0]["missing"] if res else []
        if missing:
            shown = ", ".join(str(m) for m in missing[:10])
            issues.append(Issue("ERROR", "MISSING_PREREQUISITE", branch, None, None,
                                f"faltan {len(missing)} nodos {what}: {shown}{' …' if len(missing) > 10 else ''}"))
    return issues


# — Escrituras del orquestador (las usan también los tests de integración) —
CYPHER_SESSIONS = """UNWIND $rows AS r
MERGE (s:Session {date: r.date})
SET s += r.props"""

CYPHER_ASSETS = """UNWIND $rows AS r
MERGE (a:Asset {ticker: r.ticker})
SET a.calendar = r.calendar"""


def write_sessions(driver, database: str, calendar: TradingCalendar, start: Any, end: Any,
                   batch_size: int = 1000) -> int:
    rows = [{"date": d.date, "props": {"calendar": calendar.code, "is_trading_day": d.is_trading_day,
                                       "is_early_close": d.is_early_close, "session_index": d.session_index,
                                       "non_trading_reason": d.non_trading_reason, "holiday_name": d.holiday_name}}
            for d in calendar.days_between(start, end)]
    return write_batches(driver, database, CYPHER_SESSIONS, rows, batch_size)


def write_assets(driver, database: str, scope: ScopeConfig, tickers: Iterable[str] | None = None) -> int:
    rows = [{"ticker": t, "calendar": scope.calendar_for(t)} for t in sorted(tickers or scope.all_tickers)]
    return write_batches(driver, database, CYPHER_ASSETS, rows)


def drop_nulls(props: Mapping[str, Any]) -> dict[str, Any]:
    """Para nodos compartidos (AssetDay): un null en ``SET +=`` borraría lo que escribió otra rama."""
    return {k: v for k, v in props.items() if v is not None}
