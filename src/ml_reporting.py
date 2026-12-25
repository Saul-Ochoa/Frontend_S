"""Auditoría de modelos de Machine Learning en shadow (esquema ``ml_forecasting``).

Toda la lógica vive aquí para que el notebook ``notebooks/EDA_ml_forecasting.ipynb`` y el
script ``scripts/generate_ml_reports.py`` usen exactamente el mismo código:

1. Conexión y consultas a PostgreSQL (``get_engine``, ``query_db``).
2. Carga y armado del panel de evaluación (``run_analysis`` → ``MLAnalysis``).
3. Métricas por activo: campeón vs random walk, drift, sesgo, relevancia de features.
4. Figuras Plotly (``fig_*``), incluido el dashboard por activo (``fig_asset_dashboard``).
5. Exportación de HTML a ``output/ml/`` (``export_reports``).

El análisis es siempre POR ACTIVO: cada ticker tiene su propio modelo.
"""
from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sqlalchemy.engine import Engine

from . import common
from .common import (  # noqa: F401  (re-exportados para el notebook: mlr.get_engine, mlr.query_db…)
    NEUTRAL, OUTPUT_ROOT, PROJECT_ROOT, REPORT_CSS, SEQ_BLUE, SERIES, STATUS, TEXT, TEXT_2,
    fmt, fmt_p, get_engine, hex_to_rgba, query_db, require_rows,
)
from .common import dropdown as _dropdown
from .common import to_date as _to_date
from .common import to_float as _to_float

log = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Configuración
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "ml"   # futuro: output/markov/ para los modelos de Markov
REPORTS_SUBDIR = "reportes_por_activo"
REPORT_FAMILY = "Machine Learning"                    # etiqueta visible en títulos y reportes

SCHEMA = "ml_forecasting"
TABLES = [
    "ml_shadow_evaluation_status",
    "ml_shadow_evaluations",
    "ml_shadow_features",
    "ml_shadow_forecasts",
]

# Nombres de columnas (verificados contra information_schema; ajusta aquí si cambia el esquema)
COL_ASSET = "ticker"
COL_INFO_DATE = "information_date"
COL_TARGET_DATE = "target_date"
COL_MODEL_VERSION = "model_version"
COL_MODEL_NAME = "model_name"      # solo existe en ml_shadow_forecasts
COL_PRED = "predicted_price"       # pronóstico puntual (q50)
COL_ACTUAL = "actual_close_t1"     # valor real en ml_shadow_evaluations
KEYS = [COL_ASSET, COL_INFO_DATE, COL_TARGET_DATE, COL_MODEL_VERSION]

BASELINE_MODELS = {"naive", "historical_mean", "ewma_baseline"}  # benchmarks que no consumen features
MIN_N_CHAMPION = 10   # versiones con menos forecasts realizados no compiten por "campeón"
ROLL = 5              # ventana del MAPE móvil (observaciones)
TOP_N = 10            # top de features por activo
FDR_Q = 0.10          # umbral de significancia tras Benjamini-Hochberg

# ── Estilo (paleta y plantilla en src/common.py) ─────────────────────────────
FAMILIES = ["Retornos / momentum", "Volatilidad", "Tendencia (medias/MACD)", "Volumen",
            "Osciladores / posición", "Otras (¿fundamentales?)"]
FAMILY_COLOR = {f: SERIES[i] for i, f in enumerate(FAMILIES)}


# ═════════════════════════════════════════════════════════════════════════════
# Base de datos
# ═════════════════════════════════════════════════════════════════════════════
# get_engine, query_db, require_rows, to_float y to_date viven en src/common.py


# ── Fase 1: perfil del esquema ───────────────────────────────────────────────
def load_schema_profile(engine: Engine) -> pd.DataFrame:
    """Columnas y tipos de las tablas del esquema ml_forecasting, con el número de filas."""
    return common.load_schema_profile(engine, SCHEMA, TABLES)


def load_table_sample(engine: Engine, table: str, n: int = 5) -> pd.DataFrame:
    if table not in TABLES:
        raise ValueError(f"Tabla fuera de la lista blanca: {table}")
    sample = query_db(engine, f"SELECT * FROM {SCHEMA}.{table} LIMIT :n", {"n": n}, label=table)
    for c in sample.columns:  # recorta jsonb para que se lea
        if sample[c].map(lambda v: isinstance(v, (dict, list))).any():
            sample[c] = sample[c].map(lambda v: (json.dumps(v)[:80] + "…") if isinstance(v, (dict, list)) else v)
    return sample


# ═════════════════════════════════════════════════════════════════════════════
# Carga de datos
# ═════════════════════════════════════════════════════════════════════════════
_FORECAST_COLS = [
    *KEYS, COL_MODEL_NAME, "close_t",
    "predicted_return_q05", "predicted_return_q50", "predicted_return_q95",
    "predicted_price_low", COL_PRED, "predicted_price_high",
    "interval_width_pct", "volatility_regime", "record_type", "created_at",
]


def load_forecasts(engine: Engine) -> pd.DataFrame:
    df = require_rows(query_db(
        engine,
        f"SELECT {', '.join(_FORECAST_COLS)} FROM {SCHEMA}.ml_shadow_forecasts ORDER BY {COL_ASSET}, {COL_INFO_DATE}",
        label="forecasts",
    ), "ml_shadow_forecasts")
    _to_date(df, [COL_INFO_DATE, COL_TARGET_DATE])
    _to_float(df, ["close_t", "predicted_return_q05", "predicted_return_q50", "predicted_return_q95",
                   "predicted_price_low", COL_PRED, "predicted_price_high", "interval_width_pct"])
    df = df.sort_values("created_at").drop_duplicates(KEYS, keep="last")  # gana la ejecución más reciente
    # Etiqueta legible: "<model_name> v<versión>" (+ hash corto si dos versiones colisionan)
    ver = df[COL_MODEL_VERSION].str.extract(r"_v(\d+(?:\.\d+)*)", expand=False).fillna("?")
    df["model_label"] = df[COL_MODEL_NAME].fillna("modelo") + " v" + ver
    dup = df.groupby([COL_ASSET, "model_label"])[COL_MODEL_VERSION].transform("nunique") > 1
    df.loc[dup, "model_label"] += " · " + df.loc[dup, COL_MODEL_VERSION].str[-8:]
    return df.sort_values([COL_ASSET, COL_INFO_DATE]).reset_index(drop=True)


def load_evaluations(engine: Engine) -> pd.DataFrame:
    df = query_db(
        engine,
        f"""
        SELECT {', '.join(KEYS)}, {COL_ACTUAL}, actual_return_t1, forecast_error, absolute_error,
               inside_interval, direction_correct, record_type AS eval_record_type, evaluation_status
        FROM {SCHEMA}.ml_shadow_evaluations
        """,
        label="evaluations",
    )
    if df.empty:
        return df
    _to_date(df, [COL_INFO_DATE, COL_TARGET_DATE])
    _to_float(df, [COL_ACTUAL, "actual_return_t1", "forecast_error", "absolute_error"])
    return df.drop_duplicates(KEYS, keep="last")


def load_status(engine: Engine) -> pd.DataFrame:
    df = query_db(
        engine,
        f"SELECT {', '.join(KEYS)}, status, reason, checked_at FROM {SCHEMA}.ml_shadow_evaluation_status",
        label="evaluation_status",
    )
    if df.empty:
        return df
    _to_date(df, [COL_INFO_DATE, COL_TARGET_DATE])
    return df.sort_values("checked_at").drop_duplicates(KEYS, keep="last")


def load_features(engine: Engine) -> tuple[pd.DataFrame, list[str]]:
    """Expande el jsonb ``feature_values`` a columnas (una por feature)."""
    raw = require_rows(query_db(
        engine, f"SELECT {', '.join(KEYS)}, feature_values FROM {SCHEMA}.ml_shadow_features", label="features",
    ), "ml_shadow_features")
    _to_date(raw, [COL_INFO_DATE, COL_TARGET_DATE])
    values = raw["feature_values"].map(lambda v: json.loads(v) if isinstance(v, str) else (v or {}))
    wide = pd.json_normalize(values.tolist()).apply(pd.to_numeric, errors="coerce")
    features = sorted(wide.columns)
    out = pd.concat([raw[KEYS].reset_index(drop=True), wide], axis=1).drop_duplicates(KEYS, keep="last")
    return out, features


def build_panel(forecasts: pd.DataFrame, evaluations: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Une cada forecast con su valor real y calcula las métricas por fila.

    Real = ``actual_close_t1`` (oficial) o, si falta, el ``close_t`` del mismo activo en su
    ``target_date`` (reconstruido). Convención: ``error = real − predicción`` (> 0 ⇒ subestima).
    """
    realized = (
        forecasts[[COL_ASSET, COL_INFO_DATE, "close_t"]]
        .drop_duplicates([COL_ASSET, COL_INFO_DATE])
        .rename(columns={COL_INFO_DATE: COL_TARGET_DATE, "close_t": "actual_reconstructed"})
    )
    panel = forecasts.merge(realized, on=[COL_ASSET, COL_TARGET_DATE], how="left")
    if evaluations.empty:
        panel[COL_ACTUAL] = np.nan
        panel["forecast_error"] = np.nan
    else:
        panel = panel.merge(evaluations, on=KEYS, how="left")
    panel["actual"] = panel[COL_ACTUAL].fillna(panel["actual_reconstructed"])
    panel["actual_source"] = np.select(
        [panel[COL_ACTUAL].notna(), panel["actual_reconstructed"].notna()],
        ["evaluations", "reconstruido"], default="sin realizar",
    )

    qc: dict = {}
    both = panel.dropna(subset=[COL_ACTUAL, "actual_reconstructed"])
    if len(both):
        diff = (both[COL_ACTUAL] - both["actual_reconstructed"]).abs()
        qc.update(n_both_sources=len(both), max_diff_sources=float(diff.max()), n_diff_gt_001=int((diff > 0.01).sum()))

    panel = panel[panel["actual"].notna()].copy()
    panel["error"] = panel["actual"] - panel[COL_PRED]
    panel["abs_error"] = panel["error"].abs()
    panel["ape"] = panel["abs_error"] / panel["actual"].abs() * 100
    panel["err_pct"] = panel["error"] / panel["actual"].abs() * 100
    panel["rw_abs_error"] = (panel["actual"] - panel["close_t"]).abs()
    panel["rw_ape"] = panel["rw_abs_error"] / panel["actual"].abs() * 100
    panel["in_band"] = panel["actual"].between(panel["predicted_price_low"], panel["predicted_price_high"])
    real_move = np.sign(panel["actual"] - panel["close_t"])
    pred_move = np.sign(panel[COL_PRED] - panel["close_t"])
    panel["dir_hit"] = np.where(real_move.eq(0) | pred_move.eq(0), np.nan, (real_move == pred_move).astype(float))

    chk = panel.dropna(subset=["forecast_error"])
    if len(chk):
        qc["max_diff_forecast_error"] = float((chk["forecast_error"] - chk["error"]).abs().max())
    qc.update(
        n_panel=len(panel),
        sources=panel["actual_source"].value_counts().to_dict(),
        record_types=panel["record_type"].value_counts().to_dict(),
    )
    return panel.reset_index(drop=True), qc


# ═════════════════════════════════════════════════════════════════════════════
# Análisis
# ═════════════════════════════════════════════════════════════════════════════
def build_lifecycle(forecasts: pd.DataFrame, evaluations: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Estado de cada forecast: Evaluada / Pendiente · motivo / Sin rastro."""
    life = forecasts[KEYS + [COL_MODEL_NAME, "record_type"]].copy()
    ev_keys = evaluations[KEYS].assign(_evaluated=True) if not evaluations.empty else pd.DataFrame(columns=KEYS + ["_evaluated"])
    life = life.merge(ev_keys, on=KEYS, how="left")
    if status.empty:
        life = life.assign(status=np.nan, reason=np.nan)
    else:
        life = life.merge(status[KEYS + ["status", "reason"]], on=KEYS, how="left")
    life["_evaluated"] = life["_evaluated"].fillna(False).astype(bool)
    life["lifecycle"] = np.select(
        [life["_evaluated"], life["status"].notna()],
        ["Evaluada", "Pendiente · " + life["reason"].fillna("sin motivo")],
        default="Sin rastro",
    )
    return life


def build_calendar(forecasts: pd.DataFrame, life: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Calendario activo × día hábil (0 = sin forecast, 1 = pendiente, 2 = evaluada) y días con caída."""
    last_day = forecasts[COL_INFO_DATE].max()
    rows = [(tk, day) for tk, g in forecasts.groupby(COL_ASSET)
            for day in pd.bdate_range(g[COL_INFO_DATE].min(), last_day)]
    calendar = pd.DataFrame(rows, columns=[COL_ASSET, COL_INFO_DATE])
    day_state = (life.groupby([COL_ASSET, COL_INFO_DATE])["_evaluated"].max()
                 .map({True: 2, False: 1}).rename("state").reset_index())
    calendar = calendar.merge(day_state, on=[COL_ASSET, COL_INFO_DATE], how="left")
    calendar["state"] = calendar["state"].fillna(0)
    missing_share = calendar.assign(miss=calendar["state"].eq(0)).groupby(COL_INFO_DATE)["miss"].mean()
    return calendar, missing_share[missing_share >= 0.5]


def _paired_wilcoxon(a: pd.Series, b: pd.Series) -> float:
    d = (a - b).dropna()
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan
    return stats.wilcoxon(d).pvalue


def model_performance(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tk, lab), g in panel.groupby([COL_ASSET, "model_label"]):
        mae, mae_rw = g["abs_error"].mean(), g["rw_abs_error"].mean()
        rows.append({
            COL_ASSET: tk, "model_label": lab, COL_MODEL_NAME: g[COL_MODEL_NAME].iloc[0], "n": len(g),
            "desde": g[COL_TARGET_DATE].min().date(), "hasta": g[COL_TARGET_DATE].max().date(),
            "MAPE_%": g["ape"].mean(), "MAPE_RW_%": g["rw_ape"].mean(),
            "skill_vs_RW": 1 - mae / mae_rw if mae_rw > 0 else np.nan,
            "p_wilcoxon": _paired_wilcoxon(g["abs_error"], g["rw_abs_error"]),
            "cobertura_q05_q95_%": g["in_band"].mean() * 100,
            "acierto_direccional_%": g["dir_hit"].mean() * 100,
        })
    return pd.DataFrame(rows)


def select_champions(model_perf: pd.DataFrame, tickers: list[str], min_n: int = MIN_N_CHAMPION) -> pd.DataFrame:
    """Menor MAPE por activo entre las versiones con n ≥ min_n (si ninguna llega, compiten todas)."""
    ok_assets = model_perf.loc[model_perf["n"] >= min_n, COL_ASSET]
    eligible = model_perf[(model_perf["n"] >= min_n) | ~model_perf[COL_ASSET].isin(ok_assets)]
    return (eligible.sort_values("MAPE_%").groupby(COL_ASSET, as_index=False).first()
            .set_index(COL_ASSET).reindex(tickers))


def trend_test(d: pd.DataFrame) -> dict:
    """¿Crece el error con el tiempo? Distingue deterioro del modelo vs cambio de régimen (vs RW)."""
    d = d.sort_values(COL_TARGET_DATE)
    t = (d[COL_TARGET_DATE] - d[COL_TARGET_DATE].min()).dt.days.to_numpy(float)
    base = {"n": len(d), "MAPE_1a_mitad_%": np.nan, "MAPE_2a_mitad_%": np.nan, "slope_pp_30d": np.nan,
            "rho": np.nan, "p_trend": np.nan, "p_excess": np.nan, "p_mannwhitney": np.nan, "intercept": np.nan}
    if len(d) < 8 or len(np.unique(t)) < 3:
        return {**base, "veredicto": "Datos insuficientes (n<8)"}
    rho, p = stats.spearmanr(t, d["ape"])
    slope, intercept, *_ = stats.theilslopes(d["ape"], t)
    excess = d["ape"] - d["rw_ape"]
    # Si el modelo ES el random walk (naive), el exceso es constante y no hay drift relativo que medir
    rho_x, p_x = (np.nan, np.nan) if np.allclose(excess, excess.iloc[0]) else stats.spearmanr(t, excess)
    half = len(d) // 2
    first, second = d["ape"].iloc[:half], d["ape"].iloc[half:]
    p_mw = stats.mannwhitneyu(first, second, alternative="less").pvalue
    if rho > 0 and p < 0.05:
        verdict = ("🔴 DEGRADACIÓN: el error crece y también el exceso sobre el RW" if (rho_x > 0 and p_x < 0.05)
                   else "🟠 El error crece, pero igual que el RW → cambio de régimen de volatilidad, no del modelo")
    elif rho_x > 0 and p_x < 0.05:
        verdict = "🔴 DRIFT RELATIVO: el modelo empeora frente al benchmark"
    elif rho > 0:
        verdict = "🟡 Tendencia al alza no significativa → vigilar"
    elif rho < 0 and p < 0.05:
        verdict = "🟢 El error disminuye con el tiempo"
    else:
        verdict = "🟢 Estable: sin tendencia significativa"
    return {**base, "MAPE_1a_mitad_%": first.mean(), "MAPE_2a_mitad_%": second.mean(), "slope_pp_30d": slope * 30,
            "rho": rho, "p_trend": p, "p_excess": p_x, "p_mannwhitney": p_mw, "intercept": intercept,
            "veredicto": verdict}


def drift_table(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{COL_ASSET: tk, **trend_test(panel[panel[COL_ASSET] == tk])} for tk in tickers]).set_index(COL_ASSET)


def bias_report(d: pd.DataFrame, tk: str, model_label: str) -> dict:
    """Mean Error = media(real − pred): > 0 subestima, < 0 sobreestima; t-test H0: ME = 0."""
    me, me_pct = d["error"].mean(), d["err_pct"].mean()
    p = stats.ttest_1samp(d["err_pct"], 0).pvalue if len(d) >= 3 and d["err_pct"].std() > 0 else np.nan
    tendency = "subestimar" if me > 0 else "sobreestimar"
    if pd.isna(p):
        strength = f"pero con n={len(d)} no se puede evaluar la significancia"
    elif p < 0.05:
        strength = "de forma estadísticamente significativa"
    else:
        strength = "aunque el sesgo NO es estadísticamente significativo (puede ser ruido)"
    below = (d["actual"] < d["predicted_price_low"]).mean() * 100
    above = (d["actual"] > d["predicted_price_high"]).mean() * 100
    msg = (f"Para el activo {tk}, el modelo {model_label} tiene una tendencia a {tendency} "
           f"(ME = {me:+.3f} USD, {me_pct:+.3f}% | p = {fmt_p(p)}), {strength}. "
           f"Rupturas: {below:.0f}% bajo q05 vs {above:.0f}% sobre q95 (objetivo 5% c/u).")
    return {COL_ASSET: tk, "model_label": model_label, "n": len(d), "ME_usd": me, "ME_%": me_pct, "p_ttest": p,
            "tendencia": tendency, "%_subestima": (d["error"] > 0).mean() * 100,
            "rupturas_bajo_q05_%": below, "rupturas_sobre_q95_%": above, "texto": msg}


def bias_table(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([bias_report(g, tk, lab) for (tk, lab), g in panel.groupby([COL_ASSET, "model_label"])])


def feature_family(name: str) -> str:
    n = name.lower()
    if n.startswith(("volume", "obv", "log_volume")):
        return "Volumen"
    if any(k in n for k in ("volatility", "atr", "parkinson", "garman_klass", "daily_range", "bollinger_width")):
        return "Volatilidad"
    if n.startswith(("sma_", "ema_", "macd")):
        return "Tendencia (medias/MACD)"
    if n.startswith(("rsi", "bollinger_", "rolling_")):
        return "Osciladores / posición"
    if n.startswith(("return", "momentum", "gap", "open_close")):
        return "Retornos / momentum"
    return "Otras (¿fundamentales?)"


def feature_relevance(df: pd.DataFrame, target: str, features: list[str], min_n: int = 10) -> pd.DataFrame:
    """|ρ de Spearman| entre cada feature y ``target`` con q-valores de Benjamini-Hochberg.

    Es una APROXIMACIÓN a la importancia: la tabla guarda valores de features, no importancias.
    """
    y_all = df[target]
    if y_all.nunique() < 3:
        return pd.DataFrame()
    rows = []
    for f in features:
        m = df[f].notna() & y_all.notna()
        if m.sum() < min_n or df.loc[m, f].nunique() < 3:
            continue
        rho, p = stats.spearmanr(df.loc[m, f], y_all[m])
        if np.isfinite(rho):
            rows.append({"feature": f, "rho": rho, "abs_rho": abs(rho), "p": p, "n": int(m.sum())})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_bh"] = stats.false_discovery_control(out["p"].clip(upper=1))
    out["familia"] = out["feature"].map(feature_family)
    return out.sort_values("abs_rho", ascending=False).reset_index(drop=True)


@dataclass
class MLAnalysis:
    """Resultado completo de la auditoría; lo consumen las figuras y la exportación."""
    forecasts: pd.DataFrame
    evaluations: pd.DataFrame
    status: pd.DataFrame
    features: pd.DataFrame
    feature_names: list[str]
    panel: pd.DataFrame
    qc: dict
    life: pd.DataFrame
    calendar: pd.DataFrame
    outages: pd.Series
    model_perf: pd.DataFrame
    champion: pd.DataFrame
    drift: pd.DataFrame
    bias: pd.DataFrame
    feat_rank: dict
    model_of: pd.Series
    tickers: list[str]
    ticker_color: dict
    generated_at: pd.Timestamp

    def champion_rows(self, tk: str) -> pd.DataFrame:
        """Filas del panel del modelo campeón de un activo."""
        lab = self.champion.loc[tk, "model_label"]
        return self.panel[(self.panel[COL_ASSET] == tk) & (self.panel["model_label"] == lab)]

    def is_baseline(self, tk: str) -> bool:
        return self.model_of.get(tk) in BASELINE_MODELS


def run_analysis(engine: Engine) -> MLAnalysis:
    """Carga las 4 tablas y calcula todo el análisis por activo."""
    forecasts = load_forecasts(engine)
    evaluations = load_evaluations(engine)
    status = load_status(engine)
    features, feature_names = load_features(engine)

    panel, qc = build_panel(forecasts, evaluations)
    tickers = sorted(panel[COL_ASSET].unique())
    life = build_lifecycle(forecasts, evaluations, status)
    calendar, outages = build_calendar(forecasts, life)
    model_perf = model_performance(panel)

    fx_pred = features.merge(forecasts[KEYS + ["predicted_return_q50"]], on=KEYS, how="inner")
    fx_err = features.merge(panel[KEYS + ["err_pct"]], on=KEYS, how="inner")
    feat_rank = {
        tk: {
            "pred": feature_relevance(fx_pred[fx_pred[COL_ASSET] == tk], "predicted_return_q50", feature_names),
            "err": feature_relevance(fx_err[fx_err[COL_ASSET] == tk], "err_pct", feature_names),
            "pred_std": fx_pred.loc[fx_pred[COL_ASSET] == tk, "predicted_return_q50"].std(),
        }
        for tk in tickers
    }
    return MLAnalysis(
        forecasts=forecasts, evaluations=evaluations, status=status, features=features,
        feature_names=feature_names, panel=panel, qc=qc, life=life, calendar=calendar, outages=outages,
        model_perf=model_perf, champion=select_champions(model_perf, tickers),
        drift=drift_table(panel, tickers), bias=bias_table(panel), feat_rank=feat_rank,
        model_of=forecasts.groupby(COL_ASSET)[COL_MODEL_NAME].agg(lambda s: s.mode().iat[0]),
        tickers=tickers, ticker_color={tk: SERIES[i % len(SERIES)] for i, tk in enumerate(tickers)},
        generated_at=pd.Timestamp.now(),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Diagnósticos en texto (los imprime el notebook y los registra el script)
# ═════════════════════════════════════════════════════════════════════════════
def health_messages(a: MLAnalysis) -> list[str]:
    msgs = []
    if not a.status.empty:
        statuses = a.status["status"].value_counts().to_dict()
        msgs.append(f"Estados en ml_shadow_evaluation_status: {statuses}")
        if set(statuses) <= {"PENDING"}:
            msgs.append("ℹ️ La tabla de estado solo rastrea pendientes: el 'éxito' se infiere de ml_shadow_evaluations.")
        stale = a.status.merge(a.evaluations[KEYS], on=KEYS, how="inner") if not a.evaluations.empty else pd.DataFrame()
        if len(stale):
            msgs.append(f"⚠️ {len(stale)} registros siguen como PENDING pero YA tienen evaluación (status "
                        f"desactualizado): {stale[COL_ASSET].value_counts().to_dict()}")
    if a.outages.empty:
        msgs.append("✅ Ningún día hábil con ≥50% de activos sin forecast: no hay caídas masivas.")
    n_active = a.calendar.groupby(COL_INFO_DATE)[COL_ASSET].nunique()
    for day, share in a.outages.items():
        kind = "probable feriado de mercado (faltan TODOS)" if share == 1 else "⚠️ CAÍDA PARCIAL del pipeline"
        msgs.append(f"{day:%Y-%m-%d} ({day:%a}): {share:.0%} de {n_active[day]} activos sin forecast → {kind}")
    gaps = a.calendar[a.calendar["state"].eq(0) & ~a.calendar[COL_INFO_DATE].isin(a.outages.index)]
    for tk, g in gaps.groupby(COL_ASSET):
        msgs.append(f"Hueco aislado · {tk}: {len(g)} días → {', '.join(g[COL_INFO_DATE].dt.strftime('%m-%d'))}")
    return msgs


def qc_messages(a: MLAnalysis) -> list[str]:
    q = a.qc
    msgs = []
    if "n_both_sources" in q:
        msgs.append(f"🔬 Real oficial vs reconstruido en {q['n_both_sources']} filas: dif. máx = "
                    f"{q['max_diff_sources']:.4f} | filas con dif > 0.01: {q['n_diff_gt_001']}")
    if "max_diff_forecast_error" in q:
        msgs.append(f"🔬 forecast_error de la BD vs error recalculado: dif. máx = {q['max_diff_forecast_error']:.6f}")
    msgs.append(f"✅ Panel: {q['n_panel']:,} forecasts con valor real | {len(a.tickers)} activos | "
                f"fuentes: {q['sources']} | record_type: {q['record_types']}")
    return msgs


def champion_messages(a: MLAnalysis) -> list[str]:
    msgs = []
    small = a.model_perf[a.model_perf["n"] < MIN_N_CHAMPION]
    if len(small):
        msgs.append(f"ℹ️ Excluidas del campeonato por n < {MIN_N_CHAMPION}: "
                    + ", ".join(f"{r[COL_ASSET]} · {r['model_label']} (n={r['n']})" for _, r in small.iterrows()))
    for tk, r in a.champion.iterrows():
        sig = "" if pd.isna(r["p_wilcoxon"]) else (
            " (diferencia significativa)" if r["p_wilcoxon"] < 0.05 else f" (no significativa, p={r['p_wilcoxon']:.2f})")
        verdict = "✅ supera al random walk" if r["skill_vs_RW"] > 0 else "❌ NO supera al random walk"
        msgs.append(f"{tk:<6} campeón: {r['model_label']:<32} MAPE {r['MAPE_%']:.2f}% vs RW {r['MAPE_RW_%']:.2f}% "
                    f"| skill {r['skill_vs_RW']:+.1%} → {verdict}{sig}")
    shared = a.model_perf.groupby(COL_MODEL_NAME)[COL_ASSET].nunique()
    if (shared > 1).any():
        msgs.append(f"🧭 Algoritmos repetidos en varios activos: {shared[shared > 1].to_dict()}. Cada activo tiene su "
                    "propia versión entrenada, así que no hay un modelo único compitiendo en todos.")
    else:
        msgs.append("🧭 Ningún modelo compite en más de un activo: no puede haber un campeón universal; "
                    "la comparación válida es contra el benchmark.")
    n_lose = int((a.champion["skill_vs_RW"] <= 0).sum())
    msgs.append(f"{len(a.champion) - n_lose}/{len(a.champion)} activos tienen un modelo que le gana al random walk; "
                f"en {n_lose} el benchmark sería el campeón.")
    return msgs


def drift_messages(a: MLAnalysis) -> list[str]:
    out = []
    for tk, r in a.drift.iterrows():
        halves = ("" if pd.isna(r["MAPE_1a_mitad_%"])
                  else f" | 1ª mitad {r['MAPE_1a_mitad_%']:.2f}% → 2ª mitad {r['MAPE_2a_mitad_%']:.2f}%")
        out.append(f"{tk:<6} {r['veredicto']}{halves}")
    return out


def feature_messages(a: MLAnalysis) -> list[str]:
    fam_counts = pd.Series([feature_family(f) for f in a.feature_names]).value_counts()
    other = int(fam_counts.get("Otras (¿fundamentales?)", 0))
    msgs = [f"Universo: {len(a.feature_names)} features; {len(a.feature_names) - other} técnicas (precio/volumen) y "
            f"{other} sin clasificar. " + ("No hay variables fundamentales." if other == 0 else "Revisa las no clasificadas.")]
    for tk in a.tickers:
        r, re_, sd = a.feat_rank[tk]["pred"], a.feat_rank[tk]["err"], a.feat_rank[tk]["pred_std"]
        model = a.model_of.get(tk, "?")
        msgs.append(f"▸ {tk} ({model})")
        if r.empty:
            msgs.append(f"   La predicción es constante (σ={sd:.2e}): el modelo no reacciona a ninguna feature.")
        else:
            top = r.head(TOP_N)
            fam = top["familia"].value_counts(normalize=True).mul(100)
            sig = top[top["q_bh"] < FDR_Q]
            msgs.append(f"   Dominan: {', '.join(top['feature'].head(3))} | familias top-{TOP_N}: "
                        + ", ".join(f"{k} {v:.0f}%" for k, v in fam.items()))
            rest = "" if len(sig) == len(top) else " Las demás pueden ser espurias."
            msgs.append(f"   {len(sig)}/{len(top)} del top son significativas (q<{FDR_Q}).{rest}")
            if model in BASELINE_MODELS:
                msgs.append("   ⚠️ ESPURIAS POR CONSTRUCCIÓN: es un benchmark que no consume features.")
            prefixes = top["feature"].str.replace(r"_?\d+d?$", "", regex=True).value_counts()
            redundant = prefixes[prefixes >= 3]
            if len(redundant):
                msgs.append(f"   ℹ️ Señal redundante: {redundant.to_dict()} (variantes casi colineales).")
        if not re_.empty:
            sig_err = re_[re_["q_bh"] < FDR_Q]
            if len(sig_err):
                msgs.append(f"   🧩 Señal no capturada: el error correlaciona con {', '.join(sig_err['feature'].head(3))} "
                            f"(ρ={sig_err['rho'].head(3).round(2).tolist()}).")
            else:
                msgs.append("   ✅ Ninguna feature explica el error de forma significativa.")
    return msgs


# ═════════════════════════════════════════════════════════════════════════════
# Trazas reutilizables
# ═════════════════════════════════════════════════════════════════════════════
def _pred_traces(d: pd.DataFrame, color: str, visible: bool = True, legend: str | None = None,
                 showlegend: bool = True) -> list[go.Scatter]:
    """Banda q05–q95 + predicción + real + rupturas de banda."""
    d = d.sort_values(COL_TARGET_DATE)
    breach = d[~d["in_band"]]
    common = dict(visible=visible, **({"legend": legend} if legend else {}))
    return [
        go.Scatter(x=d[COL_TARGET_DATE], y=d["predicted_price_high"], mode="lines", line=dict(width=0),
                   showlegend=False, hoverinfo="skip", **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=d["predicted_price_low"], mode="lines", line=dict(width=0),
                   fill="tonexty", fillcolor=hex_to_rgba(color, 0.15), name="Intervalo q05–q95",
                   hoverinfo="skip", showlegend=showlegend, **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=d[COL_PRED], mode="lines+markers", name="Predicción (q50)",
                   line=dict(color=color, width=2, dash="dash"), marker=dict(size=6), showlegend=showlegend,
                   hovertemplate="%{x|%d %b %Y}<br>Predicción: %{y:.2f}<extra></extra>", **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=d["actual"], mode="lines+markers", name="Real",
                   line=dict(color=TEXT, width=2), marker=dict(size=6), showlegend=showlegend,
                   customdata=np.stack([d["error"], d["actual_source"]], axis=-1),
                   hovertemplate="%{x|%d %b %Y}<br>Real: %{y:.2f}<br>Error (real−pred): %{customdata[0]:+.2f}"
                                 "<br>fuente: %{customdata[1]}<extra></extra>", **common),
        go.Scatter(x=breach[COL_TARGET_DATE], y=breach["actual"], mode="markers", name="Fuera de banda",
                   marker=dict(symbol="x", size=11, color=STATUS["critical"], line=dict(width=1, color="#ffffff")),
                   hoverinfo="skip", showlegend=showlegend, **common),
    ]


def _drift_traces(d: pd.DataFrame, res: dict, color: str, tk: str, visible: bool = True,
                  legend: str | None = None) -> list[go.Scatter]:
    """APE diario + MAPE móvil del modelo + MAPE móvil del RW + tendencia Theil-Sen."""
    d = d.sort_values(COL_TARGET_DATE)
    common = dict(visible=visible, **({"legend": legend} if legend else {}))
    is_bf = d["record_type"].fillna("").str.contains("BACKFILL")
    t = (d[COL_TARGET_DATE] - d[COL_TARGET_DATE].min()).dt.days
    trend_y = (res["intercept"] + res["slope_pp_30d"] / 30 * t) if pd.notna(res["slope_pp_30d"]) else t * np.nan
    return [
        go.Scatter(x=d[COL_TARGET_DATE], y=d["ape"], mode="markers", name="APE diario (hueco = backfill)",
                   marker=dict(color=color, size=8, opacity=0.5, symbol=np.where(is_bf, "circle-open", "circle"),
                               line=dict(width=1.5, color=color)),
                   customdata=np.stack([d["model_label"], d["record_type"].fillna("—"), d["actual_source"]], axis=-1),
                   hovertemplate="%{x|%d %b %Y}<br>APE: %{y:.2f}%<br>%{customdata[0]}<br>%{customdata[1]} · "
                                 "real: %{customdata[2]}<extra></extra>", **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=d["ape"].rolling(ROLL, min_periods=3).mean(), mode="lines",
                   name=f"{tk} · MAPE móvil ({ROLL})", line=dict(color=color, width=2.5),
                   hovertemplate="%{x|%d %b}<br>MAPE móvil modelo: %{y:.2f}%<extra></extra>", **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=d["rw_ape"].rolling(ROLL, min_periods=3).mean(), mode="lines",
                   name=f"Random walk · MAPE móvil ({ROLL})", line=dict(color=NEUTRAL, width=2, dash="dash"),
                   hovertemplate="%{x|%d %b}<br>MAPE móvil RW: %{y:.2f}%<extra></extra>", **common),
        go.Scatter(x=d[COL_TARGET_DATE], y=trend_y, mode="lines", name="Tendencia (Theil-Sen)",
                   line=dict(color=TEXT_2, width=1.5, dash="dot"),
                   hovertemplate="Tendencia: %{y:.2f}%<extra></extra>", **common),
    ]


def _feature_bar(r: pd.DataFrame, visible: bool = True, side: str = "predicción",
                 legend: str | None = None) -> go.Bar:
    top = r.head(TOP_N).iloc[::-1] if not r.empty else pd.DataFrame(
        {"feature": ["(sin varianza: no aplica)"], "abs_rho": [0.0], "rho": [0.0], "q_bh": [1.0], "n": [0],
         "familia": ["—"]})
    return go.Bar(
        x=top["abs_rho"], y=top["feature"], orientation="h", visible=visible, showlegend=False,
        marker=dict(color=[FAMILY_COLOR.get(f, NEUTRAL) for f in top["familia"]],
                    opacity=np.where(top["q_bh"] < FDR_Q, 1.0, 0.4), line=dict(width=0)),
        text=[f"{v:+.2f}" for v in top["rho"]], textposition="outside", cliponaxis=False,
        customdata=np.stack([top["familia"], top["q_bh"], top["n"]], axis=-1),
        hovertemplate=("<b>%{y}</b><br>ρ = %{text}<br>%{customdata[0]}<br>q (BH) = %{customdata[1]:.3f}"
                       "<br>n = %{customdata[2]}<extra>" + side + "</extra>"),
        **({"legend": legend} if legend else {}),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Figuras globales (notebook) — prefijo fig_
# ═════════════════════════════════════════════════════════════════════════════
def fig_lifecycle_donut(a: MLAnalysis) -> go.Figure:
    counts = a.life["lifecycle"].value_counts()
    pending = sorted([l for l in counts.index if l.startswith("Pendiente")], key=lambda l: "TARGET_NOT_AVAILABLE" in l)
    palette = [STATUS["warning"], STATUS["serious"], "#c9a227", "#d9773f"]
    colors = {"Evaluada": STATUS["good"], "Sin rastro": STATUS["critical"]}
    for i, lab in enumerate(pending):  # TARGET_NOT_AVAILABLE = espera normal (gris), no un fallo
        colors[lab] = NEUTRAL if "TARGET_NOT_AVAILABLE" in lab else palette[i % len(palette)]
    rate = a.life["_evaluated"].mean()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values, hole=0.6, sort=False,
        marker=dict(colors=[colors[l] for l in counts.index], line=dict(color="#ffffff", width=2)),
        textinfo="label+percent", textposition="outside",
        hovertemplate="<b>%{label}</b><br>%{value} forecasts (%{percent})<extra></extra>",
    ))
    fig.update_layout(title=f"Ciclo de vida de {len(a.life):,} forecasts — {rate:.0%} evaluados", showlegend=False,
                      annotations=[dict(text=f"<b>{rate:.0%}</b><br>evaluados", x=0.5, y=0.5, showarrow=False, font_size=18)],
                      height=480)
    return fig


def health_by_asset(a: MLAnalysis) -> pd.DataFrame:
    t = (a.life.pivot_table(index=COL_ASSET, columns="lifecycle", values=COL_MODEL_VERSION, aggfunc="count", fill_value=0)
         .assign(total=lambda d: d.sum(axis=1)))
    t["% evaluado"] = (t.get("Evaluada", 0) / t["total"] * 100).round(1)
    return t.sort_values("% evaluado")


def fig_coverage_heatmap(a: MLAnalysis) -> go.Figure:
    mat = a.calendar.pivot(index=COL_ASSET, columns=COL_INFO_DATE, values="state")
    names = {0: "Sin forecast", 1: "Pendiente", 2: "Evaluada", -1: "Antes del inicio"}
    fig = go.Figure(go.Heatmap(
        z=mat.values, x=mat.columns, y=mat.index, zmin=-0.5, zmax=2.5, xgap=2, ygap=2,
        colorscale=[[0, STATUS["critical"]], [1 / 3, STATUS["critical"]], [1 / 3, STATUS["warning"]],
                    [2 / 3, STATUS["warning"]], [2 / 3, STATUS["good"]], [1, STATUS["good"]]],
        customdata=np.vectorize(names.get)(np.nan_to_num(mat.values, nan=-1)),
        hovertemplate="<b>%{y}</b> · %{x|%a %d %b %Y}<br>%{customdata}<extra></extra>",
        colorbar=dict(tickvals=[0, 1, 2], ticktext=["Sin forecast", "Pendiente", "Evaluada"], thickness=12),
    ))
    fig.update_layout(title="Cobertura diaria del pipeline por activo (días hábiles)", height=120 + 38 * len(mat),
                      xaxis=dict(showgrid=False), yaxis=dict(showgrid=False, autorange="reversed"))
    return fig


def fig_error_box(a: MLAnalysis) -> go.Figure:
    p = a.panel
    long_err = pd.concat([p.assign(fuente="Modelo", APE=p["ape"]),
                          p.assign(fuente="Random walk (benchmark)", APE=p["rw_ape"])])
    fig = px.box(
        long_err, x=COL_ASSET, y="APE", color="fuente", points="all",
        category_orders={COL_ASSET: a.tickers, "fuente": ["Modelo", "Random walk (benchmark)"]},
        color_discrete_sequence=[SERIES[0], SERIES[1]],
        hover_data={"model_label": True, COL_TARGET_DATE: "|%Y-%m-%d", "record_type": True, "fuente": False},
        labels={"APE": "Error absoluto porcentual (%)", COL_ASSET: "Activo", "fuente": ""},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.55), line=dict(width=1.5), jitter=0.35)
    fig.update_layout(title="¿Le gana el modelo al random walk? Distribución del APE por activo",
                      boxmode="group", height=520)
    return fig


def fig_mape_heatmap(a: MLAnalysis) -> go.Figure:
    """Activos × modelos (MAPE) + columna del benchmark random walk."""
    heat = a.model_perf.pivot(index=COL_ASSET, columns="model_label", values="MAPE_%")
    heat["random walk (benchmark)"] = a.panel.groupby(COL_ASSET)["rw_ape"].mean()
    heat = heat.reindex(a.tickers)
    n_obs = (a.model_perf.pivot(index=COL_ASSET, columns="model_label", values="n")
             .reindex(index=a.tickers, columns=heat.columns))
    n_obs["random walk (benchmark)"] = a.panel.groupby(COL_ASSET).size()
    fig = go.Figure(go.Heatmap(
        z=heat.values, x=heat.columns, y=heat.index,
        text=np.where(heat.notna(), heat.round(2).astype(str) + "%", ""), texttemplate="%{text}",
        customdata=n_obs.values, colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
        xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="<b>%{y}</b> · %{x}<br>MAPE: %{z:.2f}%<br>n = %{customdata}<extra></extra>",
        colorbar=dict(title="MAPE %", thickness=12),
    ))
    fig.update_layout(
        title=f"Modelos {REPORT_FAMILY} — MAPE por Activo × Modelo (más claro = mejor)",
        height=140 + 46 * len(heat), margin=dict(t=170),
        xaxis=dict(side="top", showgrid=False, tickangle=-25), yaxis=dict(showgrid=False, autorange="reversed"),
    )
    return fig


def _drift_title(a: MLAnalysis, tk: str) -> str:
    r = a.drift.loc[tk]
    slope = "" if pd.isna(r["slope_pp_30d"]) else f" · pendiente {r['slope_pp_30d']:+.2f} pp/30d"
    return f"Modelos {REPORT_FAMILY} — Evolución del error: <b>{tk}</b>{slope}<br><sup>{r['veredicto']}</sup>"


def fig_drift_dropdown(a: MLAnalysis) -> go.Figure:
    """Evolución del error con menú desplegable por activo (+ opción 'Todos')."""
    fig, per = go.Figure(), 4
    for i, tk in enumerate(a.tickers):
        d = a.panel[a.panel[COL_ASSET] == tk]
        res = trend_test(d)
        for tr in _drift_traces(d, res, a.ticker_color[tk], tk, visible=(i == 0)):
            fig.add_trace(tr)
    n = per * len(a.tickers)
    buttons = []
    for i, tk in enumerate(a.tickers):
        vis = [False] * n
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": _drift_title(a, tk)}]))
    buttons.append(dict(label="Todos (MAPE móvil)", method="update",
                        args=[{"visible": [j % per == 1 for j in range(n)]},
                              {"title.text": f"Modelos {REPORT_FAMILY} — MAPE móvil, todos los activos"}]))
    fig.update_layout(title=_drift_title(a, a.tickers[0]), updatemenus=_dropdown(buttons),
                      yaxis_title="Error absoluto porcentual (%)", xaxis_title="Fecha objetivo",
                      hovermode="x unified", height=560, margin=dict(t=140))
    return fig


def _pred_title(row) -> str:
    return (f"Predicción vs realidad — <b>{row[COL_ASSET]}</b> · {row['model_label']}"
            f"<br><sup>Tiende a {row['tendencia']} · ME {row['ME_%']:+.3f}% · p={fmt_p(row['p_ttest'])}</sup>")


def fig_pred_dropdown(a: MLAnalysis) -> go.Figure:
    """Predicción vs realidad con un desplegable 'Activo · Modelo' (solo pares que existen)."""
    fig, per = go.Figure(), 5
    for i, row in a.bias.iterrows():
        d = a.panel[(a.panel[COL_ASSET] == row[COL_ASSET]) & (a.panel["model_label"] == row["model_label"])]
        for tr in _pred_traces(d, a.ticker_color[row[COL_ASSET]], visible=(i == 0)):
            fig.add_trace(tr)
    n = per * len(a.bias)
    buttons = []
    for i, row in a.bias.iterrows():
        vis = [False] * n
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=f"{row[COL_ASSET]} · {row['model_label']}", method="update",
                            args=[{"visible": vis}, {"title.text": _pred_title(row)}]))
    fig.update_layout(title=_pred_title(a.bias.iloc[0]), updatemenus=_dropdown(buttons), yaxis_title="Precio",
                      xaxis_title="Fecha objetivo", hovermode="x unified", height=560, margin=dict(t=140))
    return fig


def _feat_title(a: MLAnalysis, tk: str) -> str:
    return (f"Top {TOP_N} features — <b>{tk}</b> ({a.model_of.get(tk, '?')})"
            f"<br><sup>Opaco = significativo (q<{FDR_Q}) · tenue = posible espuria</sup>")


def fig_features_dropdown(a: MLAnalysis) -> go.Figure:
    """Dos paneles por activo: qué mueve la predicción y qué explica el error."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.22,
                        subplot_titles=("¿Qué mueve la predicción?  |ρ| con predicted_return_q50",
                                        "¿Qué explica el error?  |ρ| con (real − pred) %"))
    for i, tk in enumerate(a.tickers):
        fig.add_trace(_feature_bar(a.feat_rank[tk]["pred"], i == 0, "predicción"), row=1, col=1)
        fig.add_trace(_feature_bar(a.feat_rank[tk]["err"], i == 0, "error"), row=1, col=2)
    n_data = 2 * len(a.tickers)
    present = {feature_family(f) for f in a.feature_names}
    for fam in FAMILIES:
        if fam in present:
            fig.add_trace(go.Bar(x=[None], y=[None], name=fam, marker_color=FAMILY_COLOR[fam], showlegend=True))
    n_legend = len(fig.data) - n_data
    buttons = []
    for i, tk in enumerate(a.tickers):
        vis = [False] * n_data + [True] * n_legend
        vis[2 * i] = vis[2 * i + 1] = True
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": _feat_title(a, tk)}]))
    fig.update_layout(title=_feat_title(a, a.tickers[0]), updatemenus=_dropdown(buttons, y=1.25), height=600,
                      barmode="overlay", margin=dict(t=170, l=170),
                      legend=dict(orientation="h", y=-0.12, x=0, yanchor="top"))
    fig.update_xaxes(range=[0, 1.15], title_text="|ρ de Spearman|")
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Dashboard por activo (3 gráficos en una sola figura con make_subplots)
# ═════════════════════════════════════════════════════════════════════════════
def asset_report_title(tk: str) -> str:
    return f"Análisis de Modelos {REPORT_FAMILY} - Activo: {tk}"


def fig_asset_dashboard(a: MLAnalysis, tk: str) -> go.Figure:
    """Dashboard de un activo con 3 paneles.

    Fila 1 (ancho completo): Predicción vs realidad del modelo campeón + banda q05–q95 + sesgo.
    Fila 2 izquierda:        Evolución del error (drift) del activo vs random walk.
    Fila 2 derecha:          Top 10 features correlacionadas con la predicción (aprox. importancia).
    Cada panel tiene su propia leyenda (legend / legend2 / legend3).
    """
    champ = a.champion.loc[tk]
    lab = champ["model_label"]
    d_champ = a.champion_rows(tk)
    bias = a.bias[(a.bias[COL_ASSET] == tk) & (a.bias["model_label"] == lab)].iloc[0]
    drift = a.drift.loc[tk]
    color = a.ticker_color[tk]
    feats = a.feat_rank[tk]["pred"]

    slope = "" if pd.isna(drift["slope_pp_30d"]) else f" · {drift['slope_pp_30d']:+.2f} pp/30d"
    feat_note = ("espurias: el modelo es un benchmark" if a.is_baseline(tk)
                 else f"opaco = significativo (q<{FDR_Q})")
    fig = make_subplots(
        rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]],
        row_heights=[0.56, 0.44], vertical_spacing=0.2, horizontal_spacing=0.2,
        subplot_titles=(
            f"<b>Predicción vs realidad</b> · {lab} — tiende a {bias['tendencia']} "
            f"(ME {bias['ME_%']:+.2f}%, p={fmt_p(bias['p_ttest'])})",
            f"<b>Evolución del error (drift)</b>{slope}",
            f"<b>Top {TOP_N} variables correlacionadas</b> ({feat_note})",
        ),
    )
    for tr in _pred_traces(d_champ, color, legend="legend"):
        fig.add_trace(tr, row=1, col=1)
    for tr in _drift_traces(a.panel[a.panel[COL_ASSET] == tk], trend_test(a.panel[a.panel[COL_ASSET] == tk]),
                            color, tk, legend="legend2"):
        fig.add_trace(tr, row=2, col=1)
    if not feats.empty:
        fig.add_trace(_feature_bar(feats, legend="legend3"), row=2, col=2)
    else:  # traza vacía: sin ella el panel pierde sus ejes y Plotly descuadra los demás
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="markers", marker=dict(opacity=0), hoverinfo="skip",
                                 showlegend=False), row=2, col=2)
    families = feats.head(TOP_N)["familia"].unique() if not feats.empty else []
    for fam in FAMILIES:  # leyenda de familias solo con las presentes en el top
        if fam in families:
            fig.add_trace(go.Bar(x=[None], y=[None], name=fam, marker_color=FAMILY_COLOR[fam], legend="legend3"),
                          row=2, col=2)
    if feats.empty:
        fig.add_annotation(text="Predicción constante:<br>no reacciona a ninguna variable", showarrow=False,
                           xref="x3 domain", yref="y3 domain", x=0.5, y=0.5, font=dict(color=TEXT_2, size=14))
        fig.update_xaxes(visible=False, row=2, col=2)
        fig.update_yaxes(visible=False, row=2, col=2)

    # Posición de cada leyenda bajo su panel (dominios calculados por make_subplots)
    y1, y2, x2, x3 = fig.layout.yaxis.domain, fig.layout.yaxis2.domain, fig.layout.xaxis2.domain, fig.layout.xaxis3.domain
    legend_style = dict(yanchor="top", xanchor="left", font=dict(size=11), bgcolor="rgba(0,0,0,0)",
                        traceorder="normal")
    fig.update_layout(
        title=dict(text=f"{asset_report_title(tk)}<br><sup>{a.model_of.get(tk, '?')} · {drift['veredicto']}</sup>",
                   font=dict(size=20)),
        height=1100, hovermode="closest", barmode="overlay", margin=dict(t=120, l=70, r=40, b=150),
        legend=dict(**legend_style, orientation="h", x=0, y=y1[0] - 0.045),
        # Leyendas verticales bajo cada panel inferior: las horizontales se desbordan al panel vecino
        legend2=dict(**legend_style, orientation="v", x=x2[0], y=y2[0] - 0.07),
        legend3=dict(**legend_style, orientation="v", x=x3[0] - 0.12, y=y2[0] - 0.07),
    )
    fig.update_yaxes(title_text="Precio", row=1, col=1)
    fig.update_yaxes(title_text="APE (%)", row=2, col=1)
    fig.update_xaxes(range=[0, 1.15], title_text="|ρ de Spearman| con la predicción", row=2, col=2)
    fig.update_yaxes(tickfont=dict(size=11), row=2, col=2)
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Exportación
# ═════════════════════════════════════════════════════════════════════════════
_CSS = REPORT_CSS


def _kpi(label: str, value: str) -> str:
    return f'<div class="kpi"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div></div>'


def render_asset_report_html(a: MLAnalysis, tk: str, plotlyjs: str | bool = "cdn") -> str:
    """Página HTML completa del dashboard de un activo."""
    ch, dr = a.champion.loc[tk], a.drift.loc[tk]
    bias = a.bias[(a.bias[COL_ASSET] == tk) & (a.bias["model_label"] == ch["model_label"])].iloc[0]
    fig = fig_asset_dashboard(a, tk)
    fig_html = fig.to_html(full_html=False, include_plotlyjs=plotlyjs, config={"displaylogo": False, "responsive": True})
    title = asset_report_title(tk)

    notes = []
    if a.is_baseline(tk):
        notes.append(f"<b>{html.escape(str(a.model_of[tk]))}</b> es un modelo de referencia (benchmark) que no consume "
                     "variables: su comparación con el random walk y sus correlaciones deben leerse como línea base, "
                     "no como rendimiento de un modelo ML entrenado.")
    others = a.model_perf[(a.model_perf[COL_ASSET] == tk) & (a.model_perf["model_label"] != ch["model_label"])]
    if len(others):
        notes.append("Otras versiones del modelo en el periodo (no mostradas por muestra pequeña): "
                     + ", ".join(f"{html.escape(r['model_label'])} (n={r['n']})" for _, r in others.iterrows()) + ".")
    err = a.feat_rank[tk]["err"]
    sig_err = err[err["q_bh"] < FDR_Q] if not err.empty else err
    signal = (f"El error correlaciona con <b>{html.escape(', '.join(sig_err['feature'].head(3)))}</b>: "
              "señal que el modelo no captura." if len(sig_err) else "Ninguna variable explica el error de forma significativa.")

    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>
<span class="tag">{REPORT_FAMILY}</span><span class="tag">Shadow</span>
<h1>{html.escape(title)}</h1>
<p class="sub">Modelo campeón: <b>{html.escape(str(ch['model_label']))}</b> · periodo {ch['desde']} → {ch['hasta']}
· n = {int(ch['n'])} forecasts realizados · <a href="index.html">← todos los activos</a></p>
{"".join(f'<div class="warn">{n}</div>' for n in notes)}
<div class="kpis">
{_kpi("MAPE modelo", fmt(ch["MAPE_%"], ".2f", "%"))}
{_kpi("MAPE random walk", fmt(ch["MAPE_RW_%"], ".2f", "%"))}
{_kpi("Skill vs random walk", fmt(ch["skill_vs_RW"], "+.1%"))}
{_kpi("Cobertura q05–q95 (obj. 90%)", fmt(ch["cobertura_q05_q95_%"], ".1f", "%"))}
{_kpi("Acierto direccional", fmt(ch["acierto_direccional_%"], ".1f", "%"))}
{_kpi("Pendiente del error", fmt(dr["slope_pp_30d"], "+.2f", " pp/30d"))}
</div>
<div class="verdicts">
<div class="verdict"><b>Rendimiento:</b> {"supera" if ch["skill_vs_RW"] > 0 else "NO supera"} al random walk
(p Wilcoxon = {fmt_p(ch["p_wilcoxon"])}).</div>
<div class="verdict"><b>Drift:</b> {html.escape(dr["veredicto"])}</div>
<div class="verdict"><b>Sesgo:</b> {html.escape(bias["texto"])}</div>
<div class="verdict"><b>Señal no capturada:</b> {signal}</div>
</div>
{fig_html}
<footer>Generado {a.generated_at:%Y-%m-%d %H:%M} · fuente {SCHEMA} · real = actual_close_t1 o close_t reconstruido.
Las variables se ordenan por correlación de Spearman con la predicción: es una <b>aproximación</b>, no la importancia
interna del modelo. Ver docs/auditoria_modelos_shadow.md.</footer>
</body></html>"""


def _index_html(a: MLAnalysis, tickers: list[str]) -> str:
    rows = "".join(
        f'<tr><td><a href="{tk}.html"><b>{html.escape(tk)}</b></a></td>'
        f"<td>{html.escape(str(a.champion.loc[tk, 'model_label']))}</td>"
        f"<td>{fmt(a.champion.loc[tk, 'MAPE_%'], '.2f', '%')}</td>"
        f"<td>{fmt(a.champion.loc[tk, 'skill_vs_RW'], '+.1%')}</td>"
        f"<td>{html.escape(a.drift.loc[tk, 'veredicto'])}</td></tr>"
        for tk in tickers
    )
    return (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Modelos {REPORT_FAMILY} — '
            f'reportes por activo</title><style>{_CSS}</style></head><body><span class="tag">{REPORT_FAMILY}</span>'
            f"<h1>Análisis de Modelos {REPORT_FAMILY} — Reportes por activo</h1>"
            f'<p class="sub">Generado {a.generated_at:%Y-%m-%d %H:%M} · '
            f'<a href="../heatmap_mape_activo_modelo.html">heatmap global</a> · '
            f'<a href="../drift_error_por_activo.html">drift global</a></p>'
            f"<table><tr><th>Activo</th><th>Modelo campeón</th><th>MAPE</th><th>Skill vs RW</th><th>Drift</th></tr>"
            f"{rows}</table></body></html>")


def export_reports(a: MLAnalysis, output_dir: str | Path = DEFAULT_OUTPUT_DIR, *,
                   plotlyjs: str | bool = "cdn", tickers: list[str] | None = None) -> tuple[list[Path], list[tuple]]:
    """Escribe los HTML en ``output_dir`` (por defecto ``output/ml/``).

    - ``heatmap_mape_activo_modelo.html`` y ``drift_error_por_activo.html``
    - ``reportes_por_activo/<TICKER>.html`` (dashboard) + ``index.html``

    ``plotlyjs="cdn"`` = archivos livianos (requieren internet); ``True`` = offline (~4.5 MB c/u).
    Un error en un activo no detiene al resto. Devuelve (generados, fallidos).
    """
    output_dir = Path(output_dir)
    reports_dir = output_dir / REPORTS_SUBDIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    failed: list[tuple] = []

    for builder, name in [(fig_mape_heatmap, "heatmap_mape_activo_modelo.html"),
                          (fig_drift_dropdown, "drift_error_por_activo.html")]:
        try:
            builder(a).write_html(output_dir / name, include_plotlyjs=plotlyjs, full_html=True)
            generated.append(output_dir / name)
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue
            log.exception("Falló %s", name)
            failed.append((name, exc))

    selected = [tk for tk in (tickers or a.tickers) if tk in a.tickers]
    for tk in selected:
        try:
            path = reports_dir / f"{tk}.html"
            path.write_text(render_asset_report_html(a, tk, plotlyjs), encoding="utf-8")
            generated.append(path)
        except Exception as exc:  # noqa: BLE001
            log.exception("Falló el reporte de %s", tk)
            failed.append((tk, exc))

    ok = [tk for tk in a.tickers if (reports_dir / f"{tk}.html").exists()]
    (reports_dir / "index.html").write_text(_index_html(a, ok), encoding="utf-8")
    generated.append(reports_dir / "index.html")
    return generated, failed
