"""Auditoría de los modelos de **Volatilidad** (esquema ``volatility``, tabla ``forecast_history``).

Estructura verificada en la Fase 1 (``notebooks/EDA_volatility.ipynb``):

* Por activo y fecha de origen hay **3 corridas** (ventanas de estimación de 3, 5 y 10 años) × **8 modelos**
  (GARCH / EGARCH / GJR-GARCH con distintas distribuciones y EWMA(0.94)) × **4 horizontes** (1, 5, 10 y 20 sesiones).
* La corrida de 10 años es el ``CHAMPION_REFERENCE`` (en PLTR, por historia corta, la de 5 años); las demás son
  ``CHALLENGER``. Dentro de cada corrida, ``is_selected_model`` marca el modelo elegido.
* ``forecast_variance`` es la varianza **acumulada** del horizonte (decimal); ``forecast_annualized_volatility``
  = √(varianza diaria × 252).

La tabla **no guarda la volatilidad realizada ni bandas de confianza**. Este módulo:

1. Reconstruye la volatilidad realizada de cada horizonte con los retornos diarios: ``extra_metrics.daily_return``
   de la propia tabla (retorno simple del día de origen, decimal) y, para los días o activos sin él
   (BAP, EPU, NVDA, QQQ, SPY), ``markov.msgarch_shadow_evaluations.realized_return`` (log-retorno en %).
2. Deriva una banda implícita ±1.96σ a partir de ``forecast_variance`` para medir excedencias.

Benchmark: EWMA(0.94) de la corrida campeona (el equivalente al *random walk* de ML).
Lo usan ``notebooks/EDA_volatility.ipynb`` y ``scripts/generate_volatility_reports.py``.
"""
from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import special, stats
from sqlalchemy.engine import Engine

from . import common
from .common import (  # noqa: F401  (re-exportados para el notebook: vr.get_engine, vr.query_db…)
    NEUTRAL, OUTPUT_ROOT, PROJECT_ROOT, REPORT_CSS, SEQ_BLUE, SERIES, STATUS, TEXT, TEXT_2,
    dropdown, fmt, fmt_p, get_engine, hex_to_rgba, query_db, require_rows, to_date,
)

log = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Configuración
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "volatility"   # separado de output/ml/ y output/markov/
REPORTS_SUBDIR = "reportes_por_activo"
REPORT_FAMILY = "Volatilidad"

SCHEMA = "volatility"
TABLE = "forecast_history"
TABLES = [TABLE]

# ── Nombres de columnas ──────────────────────────────────────────────────────
# ⚠️ Verificados contra information_schema (Fase 1 del notebook). Si el esquema cambia,
#    ajusta SOLO estas constantes: el resto del módulo las usa por nombre.
COL_ASSET = "ticker"
COL_ORIGIN = "forecast_origin"            # fecha t con la que se pronostica
COL_TARGET_START = "target_start_date"    # primera sesión del horizonte
COL_TARGET_END = "target_end_date"        # última sesión del horizonte (calendario bursátil)
COL_HORIZON = "horizon_days"              # 1, 5, 10, 20 sesiones
COL_WINDOW = "window_years"               # ventana de estimación: 3, 5, 10 años
COL_ROLE = "role"                         # CHAMPION_REFERENCE / CHALLENGER / LONG_HISTORY_REFERENCE_IF_AVAILABLE
COL_MODEL = "model"
COL_SELECTED = "is_selected_model"
COL_FC_VAR = "forecast_variance"          # varianza acumulada del horizonte (decimal)
COL_FC_ANN = "forecast_annualized_volatility"
COL_REGIME = "current_regime"             # LOW / NORMAL / HIGH / EXTREME
COL_EXTRA = "extra_metrics"               # jsonb: daily_return (retorno simple del día de origen)

# Fuente de respaldo de retornos (mismo universo de activos, otro esquema)
FALLBACK_RETURNS = dict(schema="markov", table="msgarch_shadow_evaluations",
                        date="forecast_for_date", ret="realized_return")  # log-retorno en %

ROLE_CHAMPION = "CHAMPION_REFERENCE"
ROLE_CHALLENGER = "CHALLENGER"
BENCH_MODEL = "EWMA(0.94)"
HORIZONS = [1, 5, 10, 20]
DEFAULT_HORIZON = 5     # horizonte de los gráficos y dashboards (cambiable con --horizon)
ANNUAL = 252
MIN_COVERAGE = 0.8      # % mínimo de sesiones del horizonte con retorno para evaluar un pronóstico
Z_95 = 1.96             # banda implícita ±1.96σ → se espera ~5 % de excedencias
CALIB_OK = (0.8, 1.25)  # rango aceptable de media(RV/σ²) (ideal = 1); mismo criterio que Markov
EXCEED_OK = 8.0         # % máximo aceptable de excedencias
ROLL = 5                # ventana de la media móvil del error

SERIES_CHAMP, SERIES_BENCH = "Campeón", BENCH_MODEL
SERIES_COLOR = {SERIES_CHAMP: SERIES[0], "Retador 3a": SERIES[1], "Retador 5a": SERIES[2],
                SERIES_BENCH: NEUTRAL, "Realizada": TEXT}
# Divergente azul ↔ rojo con gris neutro al centro: azul = sobreestima (conservador), rojo = subestima (riesgo)
DIVERGING = [[0.0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#f08a8b"], [1.0, "#b42324"]]


# ═════════════════════════════════════════════════════════════════════════════
# Fase 1
# ═════════════════════════════════════════════════════════════════════════════
def load_schema_profile(engine: Engine) -> pd.DataFrame:
    return common.load_schema_profile(engine, SCHEMA, TABLES)


def load_table_sample(engine: Engine, n: int = 5) -> pd.DataFrame:
    sample = query_db(engine, f"SELECT * FROM {SCHEMA}.{TABLE} LIMIT :n", {"n": n}, label=TABLE)
    if COL_EXTRA in sample:
        sample[COL_EXTRA] = sample[COL_EXTRA].map(lambda v: json.dumps(v)[:90] + "…" if isinstance(v, dict) else v)
    return sample


def load_structure(engine: Engine) -> dict[str, pd.DataFrame]:
    """Conteos por dimensión (activos, corridas, modelos, horizontes) para entender la tabla."""
    t = f"{SCHEMA}.{TABLE}"
    q = {
        "activos": f"""SELECT {COL_ASSET}, COUNT(*) AS filas, COUNT(DISTINCT {COL_ORIGIN}) AS origenes,
                       MIN({COL_ORIGIN}) AS desde, MAX({COL_ORIGIN}) AS hasta,
                       SUM(({COL_EXTRA} ? 'daily_return')::int) AS filas_con_daily_return
                       FROM {t} GROUP BY 1 ORDER BY 1""",
        "corridas": f"""SELECT {COL_WINDOW}, {COL_ROLE}, COUNT(DISTINCT {COL_MODEL}) AS modelos, COUNT(*) AS filas,
                        SUM({COL_SELECTED}::int) AS seleccionadas FROM {t} GROUP BY 1, 2 ORDER BY 1, 2""",
        "modelos": f"""SELECT {COL_MODEL}, distribution, forecast_method, COUNT(*) AS filas,
                       SUM({COL_SELECTED}::int) AS veces_seleccionado FROM {t} GROUP BY 1, 2, 3 ORDER BY 4 DESC""",
        "horizontes": f"""SELECT {COL_HORIZON}, MIN({COL_TARGET_END} - {COL_TARGET_START}) AS dias_cal_min,
                          MAX({COL_TARGET_END} - {COL_TARGET_START}) AS dias_cal_max, COUNT(*) AS filas
                          FROM {t} GROUP BY 1 ORDER BY 1""",
    }
    return {k: query_db(engine, sql, label=k) for k, sql in q.items()}


# ═════════════════════════════════════════════════════════════════════════════
# Carga
# ═════════════════════════════════════════════════════════════════════════════
def load_forecasts(engine: Engine) -> pd.DataFrame:
    """Todos los pronósticos (sin el jsonb), deduplicados por la corrida más reciente."""
    df = require_rows(query_db(
        engine,
        f"""
        SELECT {COL_ASSET}, run_id, {COL_ORIGIN}, {COL_TARGET_START}, {COL_TARGET_END}, {COL_WINDOW}, {COL_ROLE},
               {COL_MODEL}, distribution, {COL_SELECTED}, {COL_HORIZON}, {COL_FC_VAR},
               forecast_daily_volatility, {COL_FC_ANN}, persistence, half_life, {COL_REGIME},
               current_percentile, created_at
        FROM {SCHEMA}.{TABLE}
        """,
        label=TABLE,
    ), f"{SCHEMA}.{TABLE}")
    to_date(df, [COL_ORIGIN, COL_TARGET_START, COL_TARGET_END])
    keys = [COL_ASSET, COL_ORIGIN, COL_WINDOW, COL_MODEL, COL_HORIZON]
    return (df.sort_values("created_at").drop_duplicates(keys, keep="last")
            .sort_values([COL_ASSET, COL_ORIGIN, COL_WINDOW, COL_HORIZON]).reset_index(drop=True))


def load_returns(engine: Engine) -> pd.DataFrame:
    """Retornos diarios simples (decimal) por activo y fecha, con su fuente.

    Prioridad: ``extra_metrics.daily_return`` de la propia tabla; si falta (activo o día), el
    ``realized_return`` del esquema markov convertido de log-% a retorno simple decimal.
    """
    own = query_db(engine, f"""
        SELECT DISTINCT ON ({COL_ASSET}, {COL_ORIGIN}) {COL_ASSET}, {COL_ORIGIN} AS date,
               ({COL_EXTRA}->>'daily_return')::float AS ret
        FROM {SCHEMA}.{TABLE} WHERE {COL_EXTRA} ? 'daily_return'
        ORDER BY {COL_ASSET}, {COL_ORIGIN}, created_at DESC""", label="daily_return")
    own["source"] = f"{SCHEMA}.{TABLE}"
    fb = FALLBACK_RETURNS
    ext = query_db(engine, f"""
        SELECT {COL_ASSET}, {fb['date']} AS date, AVG({fb['ret']}) AS ret_log_pct
        FROM {fb['schema']}.{fb['table']} WHERE {fb['ret']} IS NOT NULL GROUP BY 1, 2""",
                   label="retornos markov")
    if not ext.empty:  # si el esquema markov no está disponible se sigue solo con la fuente propia
        ext["ret"] = np.expm1(ext.pop("ret_log_pct").astype(float) / 100)
        ext["source"] = f"{fb['schema']}.{fb['table']}"
    rets = pd.concat([own, ext], ignore_index=True)
    to_date(rets, ["date"])
    rets = rets.dropna(subset=["ret"]).drop_duplicates([COL_ASSET, "date"], keep="first")  # la propia gana
    return rets.sort_values([COL_ASSET, "date"]).reset_index(drop=True)


def add_realized(fc: pd.DataFrame, rets: pd.DataFrame) -> pd.DataFrame:
    """Añade a cada pronóstico la volatilidad realizada de su horizonte y las métricas por fila.

    * ``rv`` = Σ r² de las sesiones del horizonte con retorno, escalada a ``h`` sesiones si falta alguna.
    * Evaluable si el horizonte ya terminó y hay retorno en ≥ ``MIN_COVERAGE`` de sus sesiones.
    * ``realized_ann_vol`` = √(rv/h·252) / c(n): c(n) corrige el sesgo de Jensen (√ de una suma de pocos r²
      subestima σ: ≈ −20 % con 1 sesión, −5 % con 5). Sin esta corrección todo parece "sobreestimar".
    * ``error_pp`` = vol. pronosticada − vol. realizada (anualizadas, puntos %): > 0 sobreestima.
    * ``ratio`` = rv / σ²: ideal 1, > 1 subestima. ``qlike`` = ln σ² + rv/σ² (menor es mejor).
    * ``exceed`` = |retorno acumulado| > 1.96·σ del horizonte (banda implícita).
    """
    windows = fc[[COL_ASSET, COL_TARGET_START, COL_TARGET_END, COL_HORIZON]].drop_duplicates()
    out = []
    for tk, w in windows.groupby(COL_ASSET):
        r = rets[rets[COL_ASSET] == tk]
        if r.empty:
            continue
        dates = r["date"].to_numpy(dtype="datetime64[ns]")
        c1 = np.concatenate([[0.0], np.cumsum(r["ret"].to_numpy())])
        c2 = np.concatenate([[0.0], np.cumsum(r["ret"].to_numpy() ** 2)])
        lo = np.searchsorted(dates, w[COL_TARGET_START].to_numpy(dtype="datetime64[ns]"), side="left")
        hi = np.searchsorted(dates, w[COL_TARGET_END].to_numpy(dtype="datetime64[ns]"), side="right")
        w = w.copy()
        w["n_ret"], w["sum_r"], w["sum_r2"] = hi - lo, c1[hi] - c1[lo], c2[hi] - c2[lo]
        w["horizon_closed"] = w[COL_TARGET_END].to_numpy(dtype="datetime64[ns]") <= dates.max()
        out.append(w)
    win = pd.concat(out, ignore_index=True) if out else windows.assign(n_ret=0, sum_r=np.nan, sum_r2=np.nan,
                                                                       horizon_closed=False)
    df = fc.merge(win, on=[COL_ASSET, COL_TARGET_START, COL_TARGET_END, COL_HORIZON], how="left")
    h = df[COL_HORIZON].astype(float)
    df["coverage"] = df["n_ret"].fillna(0) / h
    df["is_evaluable"] = df["horizon_closed"].fillna(False).astype(bool) & (df["coverage"] >= MIN_COVERAGE)
    ev = df["is_evaluable"]
    df["rv"] = np.where(ev, df["sum_r2"] * h / df["n_ret"].where(df["n_ret"] > 0), np.nan)
    df["realized_ann_vol"] = np.sqrt(df["rv"] / h * ANNUAL) / jensen_factor(df["n_ret"])
    df["error_pp"] = (df[COL_FC_ANN] - df["realized_ann_vol"]) * 100
    df["abs_error_pp"] = df["error_pp"].abs()
    df["ratio"] = df["rv"] / df[COL_FC_VAR]
    df["qlike"] = np.log(df[COL_FC_VAR]) + df["ratio"]
    band = Z_95 * np.sqrt(df[COL_FC_VAR] * df["n_ret"] / h)   # banda ajustada a las sesiones observadas
    df["exceed"] = np.where(ev, df["sum_r"].abs() > band, np.nan)
    return df


def jensen_factor(n) -> np.ndarray:
    """E[√(χ²_n / n)] = √(2/n)·Γ((n+1)/2)/Γ(n/2): sesgo de la vol. realizada con n retornos (normalidad)."""
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.sqrt(2 / n) * np.exp(special.gammaln((n + 1) / 2) - special.gammaln(n / 2)), np.nan)


def label_series(fc: pd.DataFrame) -> pd.Series:
    """Serie comparable de cada fila: Campeón / Retador Na / EWMA(0.94) (benchmark) / None."""
    champ_run = fc[COL_ROLE] == ROLE_CHAMPION
    lab = pd.Series(None, index=fc.index, dtype=object)
    lab[champ_run & (fc[COL_MODEL] == BENCH_MODEL)] = SERIES_BENCH
    lab[champ_run & fc[COL_SELECTED]] = SERIES_CHAMP   # si el seleccionado es el EWMA, cuenta como campeón
    chal = (fc[COL_ROLE] == ROLE_CHALLENGER) & fc[COL_SELECTED]
    lab[chal] = "Retador " + fc.loc[chal, COL_WINDOW].astype(int).astype(str) + "a"
    return lab


# ═════════════════════════════════════════════════════════════════════════════
# Métricas por activo
# ═════════════════════════════════════════════════════════════════════════════
def non_overlapping(g: pd.DataFrame, h: int) -> pd.DataFrame:
    """Submuestra de orígenes separados ≥ h sesiones: los tests no se inflan por horizontes solapados."""
    g = g.sort_values(COL_ORIGIN)
    return g.iloc[::max(int(h), 1)]


def _wilcoxon(d: pd.Series) -> float:
    d = d.dropna()
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan
    return stats.wilcoxon(d).pvalue


def calib_text(calib: float, exceed: float) -> str:
    if pd.isna(calib):
        return "sin datos"
    if calib > CALIB_OK[1] or exceed > EXCEED_OK:
        return "subestima la volatilidad (la realidad se mueve más de lo pronosticado)"
    if calib < CALIB_OK[0]:
        return "sobreestima la volatilidad (pronósticos demasiado altos)"
    return "bien calibrado"


def trend_test(g: pd.DataFrame, col: str, h: int) -> dict:
    """Pendiente Theil-Sen (pp cada 30 días, todos los orígenes) + Spearman sobre la submuestra no solapada."""
    g = g.dropna(subset=[col]).sort_values(COL_ORIGIN)
    if len(g) < 6:
        return {"slope_pp_30d": np.nan, "p": np.nan}
    days = (g[COL_ORIGIN] - g[COL_ORIGIN].min()).dt.days.to_numpy()
    slope = stats.theilslopes(g[col].to_numpy(), days).slope * 30 if days.max() > 0 else np.nan
    sub = non_overlapping(g, h)
    p = stats.spearmanr((sub[COL_ORIGIN] - sub[COL_ORIGIN].min()).dt.days, sub[col]).pvalue if len(sub) >= 6 else np.nan
    return {"slope_pp_30d": slope, "p": p}


def drift_verdict(t_err: dict, t_exc: dict) -> str:
    s, p = t_err["slope_pp_30d"], t_err["p"]
    if pd.isna(s):
        return "⚪ Sin datos suficientes"
    if s > 0 and pd.notna(p) and p < 0.05:
        if t_exc["slope_pp_30d"] > 0 and pd.notna(t_exc["p"]) and t_exc["p"] < 0.05:
            return "🔴 Deterioro propio del modelo (crece más que el EWMA)"
        return "🟠 El error crece igual que el del EWMA (cambio de régimen)"
    if s > 0:
        return "🟡 Al alza, no significativa"
    return "🟢 Estable"


def build_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (activo, origen, horizonte) con campeón, benchmark y retadores lado a lado."""
    s = df[df["serie"].notna()]
    champ = s[s["serie"] == SERIES_CHAMP]
    base_cols = [COL_ASSET, COL_ORIGIN, COL_TARGET_START, COL_TARGET_END, COL_HORIZON, "n_ret", "coverage",
                 "is_evaluable", "rv", "realized_ann_vol", "sum_r"]
    panel = champ[base_cols + [COL_MODEL, COL_WINDOW, COL_FC_VAR, COL_FC_ANN, "error_pp", "abs_error_pp", "ratio",
                               "qlike", "exceed", COL_REGIME]].copy()
    keys = [COL_ASSET, COL_ORIGIN, COL_HORIZON]
    for name, sub in s[s["serie"] != SERIES_CHAMP].groupby("serie"):
        tag = "bench" if name == SERIES_BENCH else name.replace("Retador ", "ret").replace("a", "")
        cols = sub[keys + [COL_FC_ANN, "error_pp", "abs_error_pp", "qlike", "ratio"]].rename(columns={
            COL_FC_ANN: f"fc_ann_{tag}", "error_pp": f"error_pp_{tag}", "abs_error_pp": f"abs_error_pp_{tag}",
            "qlike": f"qlike_{tag}", "ratio": f"ratio_{tag}"})
        panel = panel.merge(cols, on=keys, how="left")
    panel["d_qlike"] = panel["qlike"] - panel.get("qlike_bench")
    panel["excess_abs_error_pp"] = panel["abs_error_pp"] - panel.get("abs_error_pp_bench")
    return panel.sort_values(keys).reset_index(drop=True)


def horizon_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Calibración, excedencias y pérdida por activo × horizonte (solo pronósticos evaluables)."""
    rows = []
    for (tk, h), g in panel[panel["is_evaluable"]].groupby([COL_ASSET, COL_HORIZON]):
        calib, exceed = g["ratio"].mean(), g["exceed"].mean() * 100
        sub = non_overlapping(g, h)
        rows.append({COL_ASSET: tk, COL_HORIZON: h, "n_evaluables": len(g), "n_no_solapadas": len(sub),
                     "vol_pronosticada_%": g[COL_FC_ANN].mean() * 100, "vol_realizada_%": g["realized_ann_vol"].mean() * 100,
                     "ME_pp": g["error_pp"].mean(), "MAE_pp": g["abs_error_pp"].mean(),
                     "p_sesgo": stats.ttest_1samp(sub["error_pp"].dropna(), 0).pvalue if sub["error_pp"].notna().sum() >= 6 else np.nan,
                     "MAE_pp_EWMA": g["abs_error_pp_bench"].mean() if "abs_error_pp_bench" in g else np.nan,
                     "calibración_RV/σ2": calib, "calibración_mediana": g["ratio"].median(),
                     "p_calibración": stats.ttest_1samp(sub["ratio"].dropna(), 1).pvalue if sub["ratio"].notna().sum() >= 6 else np.nan,
                     "excedencias_%": exceed, "calibración": calib_text(calib, exceed),
                     "QLIKE_campeón": g["qlike"].mean(), "QLIKE_EWMA": g["qlike_bench"].mean() if "qlike_bench" in g else np.nan,
                     "ΔQLIKE": g["d_qlike"].mean(), "p_wilcoxon": _wilcoxon(sub["d_qlike"]),
                     "supera_EWMA": bool(g["d_qlike"].mean() < 0) if g["d_qlike"].notna().any() else None})
    return pd.DataFrame(rows).set_index([COL_ASSET, COL_HORIZON])


def asset_summary(panel: pd.DataFrame, by_h: pd.DataFrame, h: int) -> pd.DataFrame:
    """Resumen por activo en el horizonte ``h``: métricas + drift + mejor serie + modelo campeón."""
    rows = []
    for tk, g_all in panel.groupby(COL_ASSET):
        g = g_all[(g_all[COL_HORIZON] == h) & g_all["is_evaluable"]]
        base = by_h.loc[(tk, h)].to_dict() if (tk, h) in by_h.index else {}
        t_err, t_exc = trend_test(g, "abs_error_pp", h), trend_test(g, "excess_abs_error_pp", h)
        qcols = {SERIES_CHAMP: "qlike", "Retador 3a": "qlike_ret3", "Retador 5a": "qlike_ret5", SERIES_BENCH: "qlike_bench"}
        means = {k: g[c].mean() for k, c in qcols.items() if c in g and g[c].notna().any()}
        h1 = g_all[g_all[COL_HORIZON] == 1].sort_values(COL_ORIGIN)
        switches = int((h1[COL_MODEL] != h1[COL_MODEL].shift()).iloc[1:].sum()) if len(h1) > 1 else 0
        rows.append({COL_ASSET: tk, **base,
                     "modelo_campeón": g_all[COL_MODEL].mode().iat[0], "ventana_campeón": int(g_all[COL_WINDOW].mode().iat[0]),
                     "modelos_distintos": g_all[COL_MODEL].nunique(), "cambios_de_modelo": switches,
                     "desde": g_all[COL_ORIGIN].min().date(), "hasta": g_all[COL_ORIGIN].max().date(),
                     "pendiente_error_pp_30d": t_err["slope_pp_30d"], "p_drift": t_err["p"],
                     "pendiente_exceso_pp_30d": t_exc["slope_pp_30d"], "p_drift_exceso": t_exc["p"],
                     "drift": drift_verdict(t_err, t_exc),
                     "mejor_serie_QLIKE": min(means, key=means.get) if means else None})
    return pd.DataFrame(rows).set_index(COL_ASSET)


def model_table(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """ΔQLIKE medio vs EWMA de cada modelo de la corrida campeona (activo × modelo), en el horizonte ``h``."""
    d = df[(df[COL_ROLE] == ROLE_CHAMPION) & (df[COL_HORIZON] == h) & df["is_evaluable"]]
    bench = d[d[COL_MODEL] == BENCH_MODEL][[COL_ASSET, COL_ORIGIN, "qlike"]].rename(columns={"qlike": "qlike_bench"})
    d = d.merge(bench, on=[COL_ASSET, COL_ORIGIN], how="inner")
    d["d_qlike"] = d["qlike"] - d["qlike_bench"]
    return d.pivot_table(index=COL_ASSET, columns=COL_MODEL, values="d_qlike", aggfunc="mean")


@dataclass
class VolatilityAnalysis:
    forecasts: pd.DataFrame       # todas las filas, con métricas realizadas
    returns: pd.DataFrame
    panel: pd.DataFrame           # una fila por activo × origen × horizonte (campeón + comparables)
    by_horizon: pd.DataFrame      # activo × horizonte
    summary: pd.DataFrame         # activo, en ``horizon``
    models: pd.DataFrame          # ΔQLIKE activo × modelo, en ``horizon``
    horizon: int
    tickers: list[str]
    return_source: dict
    generated_at: pd.Timestamp


def run_analysis(engine: Engine, horizon: int = DEFAULT_HORIZON) -> VolatilityAnalysis:
    if horizon not in HORIZONS:
        raise ValueError(f"Horizonte {horizon} no disponible; usa uno de {HORIZONS}")
    fc, rets = load_forecasts(engine), load_returns(engine)
    df = add_realized(fc, rets)
    df["serie"] = label_series(df)
    panel = build_panel(df)
    by_h = horizon_summary(panel)
    src = rets.groupby(COL_ASSET)["source"].agg(lambda s: s.value_counts().to_dict()).to_dict()
    return VolatilityAnalysis(
        forecasts=df, returns=rets, panel=panel, by_horizon=by_h, summary=asset_summary(panel, by_h, horizon),
        models=model_table(df, horizon), horizon=horizon, tickers=sorted(fc[COL_ASSET].unique()),
        return_source=src, generated_at=pd.Timestamp.now())


def uses_fallback(a: VolatilityAnalysis, tk: str) -> bool:
    return any(not s.startswith(SCHEMA) for s in a.return_source.get(tk, {}))


# ═════════════════════════════════════════════════════════════════════════════
# Diagnósticos en texto
# ═════════════════════════════════════════════════════════════════════════════
def data_messages(a: VolatilityAnalysis) -> list[str]:
    f, p = a.forecasts, a.panel
    msgs = [f"{len(f):,} pronósticos de {len(a.tickers)} activos | orígenes {f[COL_ORIGIN].min():%Y-%m-%d} → "
            f"{f[COL_ORIGIN].max():%Y-%m-%d} | {f[COL_MODEL].nunique()} modelos × {f[COL_WINDOW].nunique()} ventanas × "
            f"{f[COL_HORIZON].nunique()} horizontes",
            f"Serie campeona: {len(p):,} pronósticos (activo × origen × horizonte), {int(p['is_evaluable'].sum()):,} "
            f"evaluables (horizonte cerrado y ≥ {MIN_COVERAGE:.0%} de sesiones con retorno)."]
    fb = [tk for tk in a.tickers if uses_fallback(a, tk)]
    only_fb = [tk for tk in fb if all(not s.startswith(SCHEMA) for s in a.return_source.get(tk, {}))]
    if only_fb:
        msgs.append(f"⚠️ Sin daily_return en la tabla: {only_fb}. Sus retornos vienen de "
                    f"{FALLBACK_RETURNS['schema']}.{FALLBACK_RETURNS['table']} (menos historia).")
    missing = [tk for tk in a.tickers if tk not in a.return_source]
    if missing:
        msgs.append(f"❌ Sin ninguna fuente de retornos (no evaluables): {missing}")
    ev = p[p["is_evaluable"]].groupby(COL_HORIZON).size().to_dict()
    msgs.append(f"ℹ️ Pronósticos evaluables por horizonte: {ev}. La tabla no trae volatilidad realizada ni "
                "bandas: ambas se reconstruyen con los retornos diarios.")
    return msgs


def vs_bench_text(r) -> str:
    if r is None or r.get("supera_EWMA") is None:
        return "sin comparación (faltan datos)"
    p = r["p_wilcoxon"]
    sig = pd.notna(p) and p < 0.05
    if r["supera_EWMA"]:
        return "✅ mejor que el EWMA" + (f" (significativo, p={p:.2f})" if sig else f" (no significativo, p={fmt_p(p)})")
    return (f"❌ significativamente PEOR que el EWMA (p={p:.2f})" if sig
            else f"❌ no mejora al EWMA (no significativo, p={fmt_p(p)})")


def bias_text(r) -> str:
    me = r["ME_pp"]
    if pd.isna(me):
        return "sin datos"
    direction = "sobreestima" if me > 0 else "subestima"
    p = r["p_sesgo"]
    sig = (f"significativo, p={p:.3f}" if pd.notna(p) and p < 0.05 else f"no significativo, p={fmt_p(p)}")
    return f"tiende a {direction} la volatilidad en {abs(me):.1f} pp anualizados en promedio ({sig})"


def summary_messages(a: VolatilityAnalysis) -> list[str]:
    s = a.summary.dropna(subset=["n_evaluables"])
    msgs = []
    for tk, r in s.iterrows():
        msgs.append(f"{tk:<6} {r['modelo_campeón']:<26} h={a.horizon}: MAE {r['MAE_pp']:.1f} pp · RV/σ² "
                    f"{r['calibración_RV/σ2']:.2f} · excedencias {r['excedencias_%']:.0f}% → {r['calibración']} | "
                    f"{vs_bench_text(r)} | {r['drift']}")
    n_better = int((s["supera_EWMA"] == True).sum())  # noqa: E712
    msgs.append(f"🧭 h={a.horizon}: {n_better}/{len(s)} activos mejoran al EWMA(0.94) en QLIKE.")
    under = s[s["calibración"].str.startswith("subestima")].index.tolist()
    over = s[s["calibración"].str.startswith("sobreestima")].index.tolist()
    msgs.append(f"🧭 Subestiman: {under or 'ninguno'} | Sobreestiman: {over or 'ninguno'}")
    worst = s["MAE_pp"].sort_values(ascending=False).head(3)
    msgs.append("🧭 Mayor error absoluto: " + ", ".join(f"{tk} ({v:.1f} pp)" for tk, v in worst.items()))
    return msgs


# ═════════════════════════════════════════════════════════════════════════════
# Trazas reutilizables (figuras globales y dashboard)
# ═════════════════════════════════════════════════════════════════════════════
def _title(text: str) -> str:
    return f"Modelos de {REPORT_FAMILY} — {text}"


def _legend_kw(legend: str | None) -> dict:
    return {"legend": legend} if legend else {}


def _asset_rows(a: VolatilityAnalysis, tk: str, h: int | None = None) -> pd.DataFrame:
    h = a.horizon if h is None else h
    p = a.panel
    return p[(p[COL_ASSET] == tk) & (p[COL_HORIZON] == h)].sort_values(COL_ORIGIN)


def _vol_traces(a: VolatilityAnalysis, tk: str, visible=True, legend: str | None = None) -> list[go.Scatter]:
    """Realizada, campeón, EWMA, retadores (ocultos en la leyenda) y excedencias: 6 trazas."""
    g = _asset_rows(a, tk)
    e = g[g["is_evaluable"]]
    kw = _legend_kw(legend)
    hover_win = "<br>Horizonte %{customdata[0]|%d %b} → %{customdata[1]|%d %b %Y}"
    cd = np.stack([g[COL_TARGET_START], g[COL_TARGET_END]], axis=-1)
    cde = np.stack([e[COL_TARGET_START], e[COL_TARGET_END]], axis=-1) if len(e) else None

    def line(y, name, color, dash=None, width=2.5, vis=visible, data=g, custom=cd, mode="lines"):
        return go.Scatter(x=data[COL_ORIGIN], y=y * 100, mode=mode, name=name, visible=vis, customdata=custom,
                          line=dict(color=color, width=width, dash=dash), marker=dict(size=5),
                          hovertemplate="%{x|%d %b %Y} · " + name + ": %{y:.1f}%" + hover_win + "<extra></extra>", **kw)

    ret_vis = "legendonly" if visible is True else visible
    traces = [
        line(e["realized_ann_vol"], "Vol. realizada", TEXT, data=e, custom=cde, mode="lines+markers"),
        line(g[COL_FC_ANN], f"{SERIES_CHAMP} ({g[COL_MODEL].mode().iat[0] if len(g) else '—'})",
             SERIES_COLOR[SERIES_CHAMP], mode="lines+markers"),
        line(g.get("fc_ann_bench", pd.Series(np.nan, index=g.index)), f"Benchmark {BENCH_MODEL}", NEUTRAL, dash="dash", width=2),
        line(g.get("fc_ann_ret3", pd.Series(np.nan, index=g.index)), "Retador 3a", SERIES_COLOR["Retador 3a"], width=1.8, vis=ret_vis),
        line(g.get("fc_ann_ret5", pd.Series(np.nan, index=g.index)), "Retador 5a", SERIES_COLOR["Retador 5a"], width=1.8, vis=ret_vis),
    ]
    ex = e[e["exceed"] == 1]
    traces.append(go.Scatter(
        x=ex[COL_ORIGIN], y=ex["realized_ann_vol"] * 100, mode="markers", visible=visible,
        name="|R| fuera de ±1.96σ (excedencia)",
        marker=dict(symbol="x", size=11, color=STATUS["critical"], line=dict(width=1, color="#fff")),
        hovertemplate="%{x|%d %b %Y}<br>Excedencia: el retorno acumulado salió de la banda ±1.96σ<extra></extra>", **kw))
    return traces


def _error_traces(a: VolatilityAnalysis, tk: str, visible=True, legend: str | None = None) -> list[go.Scatter]:
    """Error diario del campeón, su media móvil, la del EWMA y la tendencia: 4 trazas."""
    g = _asset_rows(a, tk)
    e = g[g["is_evaluable"]]
    kw = _legend_kw(legend)
    roll = e["error_pp"].rolling(ROLL, min_periods=2).mean()
    roll_b = e["error_pp_bench"].rolling(ROLL, min_periods=2).mean() if "error_pp_bench" in e else roll * np.nan
    traces = [
        go.Scatter(x=e[COL_ORIGIN], y=e["error_pp"], mode="markers", visible=visible, name="Error diario (campeón)",
                   marker=dict(color=hex_to_rgba(SERIES_COLOR[SERIES_CHAMP], 0.45), size=7),
                   hovertemplate="%{x|%d %b %Y}<br>Error: %{y:+.1f} pp<extra></extra>", **kw),
        go.Scatter(x=e[COL_ORIGIN], y=roll, mode="lines", visible=visible, name=f"Media móvil {ROLL} (campeón)",
                   line=dict(color=SERIES_COLOR[SERIES_CHAMP], width=2.5),
                   hovertemplate="%{x|%d %b %Y}<br>Media móvil: %{y:+.1f} pp<extra></extra>", **kw),
        go.Scatter(x=e[COL_ORIGIN], y=roll_b, mode="lines", visible=visible, name=f"Media móvil {ROLL} ({BENCH_MODEL})",
                   line=dict(color=NEUTRAL, width=2, dash="dash"),
                   hovertemplate="%{x|%d %b %Y}<br>EWMA: %{y:+.1f} pp<extra></extra>", **kw),
    ]
    ee = e.dropna(subset=["error_pp"])
    if len(ee) >= 6:
        days = (ee[COL_ORIGIN] - ee[COL_ORIGIN].min()).dt.days.to_numpy()
        ts = stats.theilslopes(ee["error_pp"].to_numpy(), days)
        y = ts.intercept + ts.slope * days
    else:
        y = [np.nan] * len(ee)
    traces.append(go.Scatter(x=ee[COL_ORIGIN], y=y, mode="lines", visible=visible, name="Tendencia del error (Theil-Sen)",
                             line=dict(color=TEXT_2, width=1.5, dash="dot"), hoverinfo="skip", **kw))
    return traces


def _ticker_buttons(tickers: list[str], per: int, title_fn, extra_visible: int = 0) -> list[dict]:
    n = per * len(tickers)
    buttons = []
    for i, tk in enumerate(tickers):
        vis = [False] * n + [True] * extra_visible
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": title_fn(tk)}]))
    return buttons


def _summary_row(a: VolatilityAnalysis, tk: str):
    return a.summary.loc[tk] if tk in a.summary.index else None


# ═════════════════════════════════════════════════════════════════════════════
# Figuras globales
# ═════════════════════════════════════════════════════════════════════════════
def _vol_title(a: VolatilityAnalysis, tk: str) -> str:
    r = _summary_row(a, tk)
    detail = ("" if r is None or pd.isna(r.get("n_evaluables")) else
              f"<br><sup>Horizonte {a.horizon} sesiones · RV/σ² = {r['calibración_RV/σ2']:.2f} · excedencias "
              f"{r['excedencias_%']:.0f}% (obj. 5%) → {r['calibración']}</sup>")
    return _title(f"Volatilidad pronosticada vs realizada: <b>{tk}</b>{detail}")


def fig_vol_forecast_vs_realized(a: VolatilityAnalysis, initial: str | None = None) -> go.Figure:
    """Vol. anualizada pronosticada (campeón, EWMA, retadores) vs realizada, con menú por activo."""
    fig, per = go.Figure(), 6
    first = initial if initial in a.tickers else a.tickers[0]
    for tk in a.tickers:
        for tr in _vol_traces(a, tk, visible=True if tk == first else False):
            fig.add_trace(tr)
    buttons = _ticker_buttons(a.tickers, per, lambda tk: _vol_title(a, tk))
    for b in buttons:  # los retadores quedan disponibles en la leyenda pero ocultos al cambiar de activo
        b["args"][0]["visible"] = ["legendonly" if (v and i % per in (3, 4)) else v
                                   for i, v in enumerate(b["args"][0]["visible"])]
    fig.update_layout(title=_vol_title(a, first), updatemenus=dropdown(buttons, active=a.tickers.index(first)),
                      height=580, margin=dict(t=150), hovermode="x unified",
                      yaxis=dict(title="Volatilidad anualizada (%)", rangemode="tozero"),
                      xaxis_title="Fecha de pronóstico (origen)")
    return fig


def fig_error_box(a: VolatilityAnalysis) -> go.Figure:
    """Distribución del error del campeón por activo (horizonte ``a.horizon``), ordenada por mediana."""
    e = a.panel[(a.panel[COL_HORIZON] == a.horizon) & a.panel["is_evaluable"]]
    order = e.groupby(COL_ASSET)["error_pp"].median().sort_values().index.tolist()
    fig = go.Figure()
    for tk in order:
        g = e[e[COL_ASSET] == tk]
        fig.add_trace(go.Box(y=g["error_pp"], name=tk, marker_color=SERIES[0], line=dict(width=1.5),
                             boxmean=True, showlegend=False,
                             hovertemplate=f"<b>{tk}</b><br>error %{{y:+.1f}} pp<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=TEXT_2, dash="dash", width=1.5))
    fig.update_layout(title=_title(f"Distribución del error por activo (horizonte {a.horizon} sesiones)<br><sup>"
                                   "Error = vol. pronosticada − realizada (pp anualizados): sobre 0 = sobreestima, "
                                   "bajo 0 = subestima · línea punteada = media</sup>"),
                      height=540, margin=dict(t=130), yaxis_title="Error (pp de vol. anualizada)", xaxis_title="Activo")
    return fig


def _drift_title(a: VolatilityAnalysis, tk: str) -> str:
    r = _summary_row(a, tk)
    if r is None or pd.isna(r.get("pendiente_error_pp_30d")):
        return _title(f"Evolución del error: <b>{tk}</b>")
    return _title(f"Evolución del error: <b>{tk}</b><br><sup>|error| {r['pendiente_error_pp_30d']:+.2f} pp/30d "
                  f"(p={fmt_p(r['p_drift'])}) → {r['drift']}</sup>")


def fig_drift_dropdown(a: VolatilityAnalysis, initial: str | None = None) -> go.Figure:
    fig, per = go.Figure(), 4
    first = initial if initial in a.tickers else a.tickers[0]
    for tk in a.tickers:
        for tr in _error_traces(a, tk, visible=tk == first):
            fig.add_trace(tr)
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1))
    fig.update_layout(title=_drift_title(a, first),
                      updatemenus=dropdown(_ticker_buttons(a.tickers, per, lambda tk: _drift_title(a, tk)),
                                           active=a.tickers.index(first)),
                      height=540, margin=dict(t=150), hovermode="x unified",
                      yaxis_title=f"Error (pp) · horizonte {a.horizon}", xaxis_title="Fecha de pronóstico (origen)")
    return fig


def fig_calibration_heatmaps(a: VolatilityAnalysis) -> go.Figure:
    """Dos mapas activo × horizonte: calibración RV/σ² (escala log, ideal 1) y excedencias vs 5 %."""
    b = a.by_horizon.reset_index()
    tickers = sorted(b[COL_ASSET].unique(), reverse=True)
    cal = b.pivot(index=COL_ASSET, columns=COL_HORIZON, values="calibración_RV/σ2").reindex(index=tickers, columns=HORIZONS)
    exc = b.pivot(index=COL_ASSET, columns=COL_HORIZON, values="excedencias_%").reindex(index=tickers, columns=HORIZONS)
    xs = [f"{h} ses." for h in HORIZONS]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.13,
                        subplot_titles=("Calibración RV/σ² (ideal 1; rojo = subestima)",
                                        "Excedencias ±1.96σ (ideal 5 %; rojo = más de lo esperado)"))
    fig.add_trace(go.Heatmap(
        z=np.log2(cal.values), x=xs, y=tickers, zmin=-1, zmax=1, zmid=0, colorscale=DIVERGING, xgap=3, ygap=3,
        text=np.where(np.isnan(cal.values), "", np.round(cal.values, 2).astype(str)), texttemplate="%{text}",
        customdata=cal.values, colorbar=dict(title="RV/σ²", tickvals=[-1, 0, 1], ticktext=["0.5", "1", "2"], x=0.445,
                                             xanchor="left", thickness=12),
        hovertemplate="%{y} · %{x}<br>RV/σ² = %{customdata:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Heatmap(
        z=exc.values - 5, x=xs, y=tickers, zmin=-10, zmax=10, zmid=0, colorscale=DIVERGING, xgap=3, ygap=3,
        text=[["" if np.isnan(v) else f"{v:.0f}%" for v in row] for row in exc.values],
        texttemplate="%{text}", customdata=exc.values,
        colorbar=dict(title="pp vs 5%", tickvals=[-10, -5, 0, 5, 10], ticktext=["−10", "−5", "0", "+5", "+10"], thickness=12),
        hovertemplate="%{y} · %{x}<br>Excedencias: %{customdata:.1f}%<extra></extra>"), row=1, col=2)
    fig.update_layout(title=_title("¿Sobreestima o subestima la volatilidad? Por activo y horizonte<br><sup>"
                                   "Azul = pronóstico más alto que la realidad (conservador) · rojo = más bajo (riesgo "
                                   "subestimado) · gris = calibrado</sup>"),
                      height=200 + 30 * len(tickers), margin=dict(t=150))
    for ann in fig.layout.annotations:  # subtítulos por encima de las etiquetas de horizonte
        ann.yshift = 22
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def fig_model_heatmap(a: VolatilityAnalysis) -> go.Figure:
    """ΔQLIKE vs EWMA de cada modelo de la corrida campeona (activo × modelo); el seleccionado más frecuente va marcado."""
    m = a.models.drop(columns=[BENCH_MODEL], errors="ignore")
    m = m.reindex(columns=m.mean().sort_values().index).sort_index(ascending=False)
    lim = float(np.nanpercentile(np.abs(m.values), 95)) if np.isfinite(m.values).any() else 1
    text = np.array([["" if np.isnan(v) else f"{v:+.2f}" for v in row] for row in m.values], dtype=object)
    for i, tk in enumerate(m.index):
        champ = a.summary.loc[tk, "modelo_campeón"] if tk in a.summary.index else None
        if champ in m.columns:
            j = list(m.columns).index(champ)
            text[i, j] = f"<b>★ {text[i, j]}</b>"
    fig = go.Figure(go.Heatmap(
        z=m.values, x=m.columns, y=m.index, zmid=0, zmin=-lim, zmax=lim, colorscale=DIVERGING, xgap=3, ygap=3,
        text=text, texttemplate="%{text}", colorbar=dict(title="ΔQLIKE", thickness=12),
        hovertemplate="%{y} · %{x}<br>ΔQLIKE vs EWMA = %{z:+.3f}<extra></extra>"))
    fig.update_layout(title=_title(f"¿Algún modelo le gana al EWMA(0.94)? ΔQLIKE por activo y modelo (horizonte "
                                   f"{a.horizon})<br><sup>Azul = mejor que el EWMA · rojo = peor · ★ = modelo campeón "
                                   "más frecuente · corrida campeona (ventana 10 años; 5 en PLTR)</sup>"),
                      height=180 + 30 * len(m), margin=dict(t=140, b=120))
    fig.update_xaxes(tickangle=-25, showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Dashboard por activo
# ═════════════════════════════════════════════════════════════════════════════
def asset_report_title(tk: str) -> str:
    return f"Análisis de {REPORT_FAMILY} - Activo: {tk}"


def fig_asset_dashboard(a: VolatilityAnalysis, tk: str) -> go.Figure:
    """Dashboard de un activo con 3 paneles.

    Fila 1 (ancho completo): Volatilidad pronosticada vs realizada (horizonte ``a.horizon``).  → legend
    Fila 2 izquierda:        Error en el tiempo (drift) frente al EWMA.                     → legend2
    Fila 2 derecha:          Distribución del error del campeón en los 4 horizontes.          (sin leyenda)
    """
    r = _summary_row(a, tk)
    has = r is not None and pd.notna(r.get("n_evaluables"))
    t1 = (f"<b>Volatilidad pronosticada vs realizada</b> · horizonte {a.horizon} ses. — RV/σ² = "
          f"{r['calibración_RV/σ2']:.2f}, excedencias {r['excedencias_%']:.0f}% (obj. 5%)" if has
          else "<b>Volatilidad pronosticada vs realizada</b>")
    t2 = (f"<b>Error en el tiempo</b> · tendencia del |error| {r['pendiente_error_pp_30d']:+.2f} pp/30d" if has and
          pd.notna(r["pendiente_error_pp_30d"]) else "<b>Error en el tiempo</b>")
    t3 = "<b>Distribución del error por horizonte</b> (campeón)"
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], row_heights=[0.55, 0.45],
                        vertical_spacing=0.2, horizontal_spacing=0.1, subplot_titles=(t1, t2, t3))
    for tr in _vol_traces(a, tk, legend="legend"):
        fig.add_trace(tr, row=1, col=1)
    for tr in _error_traces(a, tk, legend="legend2"):
        fig.add_trace(tr, row=2, col=1)
    e_all = a.panel[(a.panel[COL_ASSET] == tk) & a.panel["is_evaluable"]]
    for h in HORIZONS:
        g = e_all[e_all[COL_HORIZON] == h]
        fig.add_trace(go.Box(y=g["error_pp"], name=f"{h} ses.", boxmean=True, showlegend=False,
                             marker_color=SERIES_COLOR[SERIES_CHAMP] if h == a.horizon else hex_to_rgba(SERIES[0], 0.55),
                             line=dict(width=1.5),
                             hovertemplate=f"Horizonte {h}: error %{{y:+.1f}} pp<extra></extra>"), row=2, col=2)
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1, dash="dash"), row=2, col=1)
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1, dash="dash"), row=2, col=2)

    y1, y2, x2 = fig.layout.yaxis.domain, fig.layout.yaxis2.domain, fig.layout.xaxis2.domain
    legend_style = dict(yanchor="top", xanchor="left", font=dict(size=11), bgcolor="rgba(0,0,0,0)", traceorder="normal")
    sub = f"{r['modelo_campeón']} · ventana {r['ventana_campeón']} años · {r['drift']}" if has else "sin pronósticos evaluables"
    fig.update_layout(
        title=dict(text=f"{asset_report_title(tk)}<br><sup>{sub}</sup>", font=dict(size=20)),
        height=1050, hovermode="x unified", margin=dict(t=120, l=70, r=40, b=150),
        legend=dict(**legend_style, orientation="h", x=0, y=y1[0] - 0.05),
        legend2=dict(**legend_style, orientation="v", x=x2[0], y=y2[0] - 0.07),
    )
    fig.update_yaxes(title_text="Vol. anualizada (%)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="Error (pp)", row=2, col=1)
    fig.update_yaxes(title_text="Error (pp)", row=2, col=2)
    fig.update_xaxes(title_text="Horizonte del pronóstico", row=2, col=2)
    return fig


def _kpi(label: str, value: str) -> str:
    return f'<div class="kpi"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div></div>'


def render_asset_report_html(a: VolatilityAnalysis, tk: str, plotlyjs: str | bool = "cdn") -> str:
    r = _summary_row(a, tk)
    has = r is not None and pd.notna(r.get("n_evaluables"))
    fig_html = fig_asset_dashboard(a, tk).to_html(full_html=False, include_plotlyjs=plotlyjs,
                                                  config={"displaylogo": False, "responsive": True})
    title = asset_report_title(tk)
    notes = [f"La tabla no guarda la volatilidad realizada: se reconstruye con los retornos diarios de cada horizonte. "
             f"La banda ±1.96σ es <b>implícita</b> (derivada de <code>forecast_variance</code>), no un intervalo guardado."]
    if uses_fallback(a, tk):
        notes.append(f"Retornos de {html.escape(tk)} tomados (total o parcialmente) de "
                     f"<code>{FALLBACK_RETURNS['schema']}.{FALLBACK_RETURNS['table']}</code>, porque la tabla de "
                     "volatilidad no trae <code>daily_return</code> para todos sus días: hay menos pronósticos evaluables.")
    kpis, verdicts, sub = [], [], ""
    if has:
        sub = (f"Modelo campeón más frecuente: <b>{html.escape(str(r['modelo_campeón']))}</b> "
               f"({int(r['modelos_distintos'])} modelos distintos, {int(r['cambios_de_modelo'])} cambios de modelo) · "
               f"orígenes {r['desde']} → {r['hasta']} · n = {int(r['n_evaluables'])} evaluables en {a.horizon} ses.")
        kpis = [_kpi("Vol. pronosticada media", fmt(r["vol_pronosticada_%"], ".1f", "%")),
                _kpi("Vol. realizada media", fmt(r["vol_realizada_%"], ".1f", "%")),
                _kpi("Error medio (sesgo)", fmt(r["ME_pp"], "+.1f", " pp")),
                _kpi("MAE campeón / EWMA", f"{fmt(r['MAE_pp'], '.1f')} / {fmt(r['MAE_pp_EWMA'], '.1f')} pp"),
                _kpi("Calibración RV/σ² (ideal 1)", fmt(r["calibración_RV/σ2"], ".2f")),
                _kpi("Excedencias ±1.96σ (obj. 5%)", fmt(r["excedencias_%"], ".1f", "%"))]
        verdicts = [f"<b>Sesgo:</b> {html.escape(bias_text(r))}.",
                    f"<b>Calibración:</b> {html.escape(r['calibración'])}.",
                    f"<b>Frente al EWMA(0.94) (QLIKE):</b> {html.escape(vs_bench_text(r))}.",
                    f"<b>Drift:</b> {html.escape(r['drift'])}.",
                    f"<b>Mejor serie en QLIKE:</b> {html.escape(str(r['mejor_serie_QLIKE']))} (campeón, retadores de "
                    "3 y 5 años y EWMA)."]
    else:
        notes.append("Este activo no tiene pronósticos evaluables en el horizonte elegido.")
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{REPORT_CSS}</style></head><body>
<span class="tag">{REPORT_FAMILY}</span><span class="tag">Horizonte {a.horizon} sesiones</span>
<h1>{html.escape(title)}</h1>
<p class="sub">{sub} · <a href="index.html">← todos los activos</a></p>
{"".join(f'<div class="warn">{n}</div>' for n in notes)}
<div class="kpis">{"".join(kpis)}</div>
<div class="verdicts">{"".join(f'<div class="verdict">{v}</div>' for v in verdicts)}</div>
{fig_html}
<footer>Generado {a.generated_at:%Y-%m-%d %H:%M} · fuente {SCHEMA}.{TABLE} · error = vol. pronosticada − realizada
(pp anualizados, &gt; 0 sobreestima) · calibración = media(RV/σ²) · tests sobre orígenes no solapados.
Ver docs/auditoria_volatilidad.md.</footer>
</body></html>"""


# ═════════════════════════════════════════════════════════════════════════════
# Exportación
# ═════════════════════════════════════════════════════════════════════════════
GLOBAL_FIGURES = {
    "vol_pronosticada_vs_realizada.html": fig_vol_forecast_vs_realized,
    "error_distribucion_por_activo.html": fig_error_box,
    "error_drift_por_activo.html": fig_drift_dropdown,
    "calibracion_excedencias_por_horizonte.html": fig_calibration_heatmaps,
    "comparacion_modelos_qlike.html": fig_model_heatmap,
}


def _index_html(a: VolatilityAnalysis, files: list[str]) -> str:
    rows = "".join(
        f"<tr><td><b>{html.escape(tk)}</b></td><td>{html.escape(str(r['modelo_campeón']))}</td>"
        f"<td>{fmt(r['MAE_pp'], '.1f', ' pp')}</td><td>{fmt(r['ME_pp'], '+.1f', ' pp')}</td>"
        f"<td>{fmt(r['calibración_RV/σ2'], '.2f')}</td><td>{fmt(r['excedencias_%'], '.1f', '%')}</td>"
        f"<td>{html.escape(str(r['calibración']))}</td><td>{html.escape(vs_bench_text(r))}</td>"
        f"<td>{html.escape(str(r['drift']))}</td></tr>"
        for tk, r in a.summary.iterrows())
    links = "".join(f'<li><a href="{f}">{html.escape(f)}</a></li>' for f in files)
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Análisis de Modelos de {REPORT_FAMILY}</title><style>{REPORT_CSS}</style></head><body>
<span class="tag">{REPORT_FAMILY}</span><span class="tag">Horizonte {a.horizon} sesiones</span>
<h1>Análisis de Modelos de {REPORT_FAMILY}</h1>
<p class="sub">Generado {a.generated_at:%Y-%m-%d %H:%M} · {SCHEMA}.{TABLE} · benchmark {BENCH_MODEL}
· <a href="{REPORTS_SUBDIR}/index.html">dashboards por activo →</a></p>
<h3>Gráficos</h3><ul>{links}</ul>
<h3>Resumen por activo (horizonte {a.horizon})</h3>
<table><tr><th>Activo</th><th>Modelo campeón</th><th>MAE</th><th>Sesgo (ME)</th><th>RV/σ² (ideal 1)</th>
<th>Excedencias (obj. 5%)</th><th>Calibración</th><th>vs EWMA</th><th>Drift</th></tr>{rows}</table>
<footer>Error = vol. pronosticada − realizada en pp anualizados (&gt; 0 sobreestima). La volatilidad realizada y la
banda ±1.96σ se reconstruyen: la tabla no las guarda. Ver docs/auditoria_volatilidad.md.</footer></body></html>"""


def _asset_index_html(a: VolatilityAnalysis, tickers: list[str]) -> str:
    rows = "".join(
        f'<tr><td><a href="{tk}.html"><b>{html.escape(tk)}</b></a></td>'
        f"<td>{fmt(a.summary.loc[tk, 'MAE_pp'], '.1f', ' pp') if tk in a.summary.index else '—'}</td>"
        f"<td>{html.escape(str(a.summary.loc[tk, 'calibración'])) if tk in a.summary.index else '—'}</td>"
        f"<td>{html.escape(vs_bench_text(a.summary.loc[tk])) if tk in a.summary.index else '—'}</td></tr>"
        for tk in tickers)
    return (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Modelos de {REPORT_FAMILY} — '
            f'reportes por activo</title><style>{REPORT_CSS}</style></head><body><span class="tag">{REPORT_FAMILY}</span>'
            f"<h1>Análisis de {REPORT_FAMILY} — Reportes por activo</h1>"
            f'<p class="sub">Generado {a.generated_at:%Y-%m-%d %H:%M} · horizonte {a.horizon} sesiones · '
            f'<a href="../index.html">resumen global</a></p>'
            "<table><tr><th>Activo</th><th>MAE</th><th>Calibración</th><th>vs EWMA(0.94)</th></tr>"
            f"{rows}</table></body></html>")


def export_reports(a: VolatilityAnalysis, output_dir: str | Path = DEFAULT_OUTPUT_DIR, *,
                   plotlyjs: str | bool = "cdn", tickers: list[str] | None = None) -> tuple[list[Path], list[tuple]]:
    """Escribe los HTML en ``output_dir`` (por defecto ``output/volatility/``).

    - los gráficos globales (``GLOBAL_FIGURES``) + ``index.html``
    - ``reportes_por_activo/<TICKER>.html`` (dashboard) + ``index.html``

    Un error en un gráfico o activo no detiene al resto. Devuelve (generados, fallidos).
    """
    output_dir = Path(output_dir)
    reports_dir = output_dir / REPORTS_SUBDIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated, failed = [], []
    for name, builder in GLOBAL_FIGURES.items():
        try:
            builder(a).write_html(output_dir / name, include_plotlyjs=plotlyjs, full_html=True,
                                  config={"displaylogo": False})
            generated.append(output_dir / name)
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue
            log.exception("Falló %s", name)
            failed.append((name, exc))
    (output_dir / "index.html").write_text(_index_html(a, [p.name for p in generated]), encoding="utf-8")
    generated.append(output_dir / "index.html")

    for tk in [t for t in (tickers or a.tickers) if t in a.tickers]:
        try:
            path = reports_dir / f"{tk}.html"
            path.write_text(render_asset_report_html(a, tk, plotlyjs), encoding="utf-8")
            generated.append(path)
        except Exception as exc:  # noqa: BLE001
            log.exception("Falló el reporte de %s", tk)
            failed.append((tk, exc))
    ok = [tk for tk in a.tickers if (reports_dir / f"{tk}.html").exists()]
    (reports_dir / "index.html").write_text(_asset_index_html(a, ok), encoding="utf-8")
    generated.append(reports_dir / "index.html")
    return generated, failed
