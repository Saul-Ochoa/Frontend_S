"""Auditoría de modelos de **Markov** en shadow (esquema ``markov``).

Dos familias de modelo, ambas por activo:

* **MSGARCH (volatilidad)** — ``msgarch_shadow_forecasts`` + ``msgarch_shadow_evaluations``.
  Pronostica la volatilidad diaria de la próxima sesión y la probabilidad de régimen LOW_VOL/HIGH_VOL.
* **Régimen de precios** — ``price_regime_forecast_history`` + ``price_regime_shadow_evaluation``.
  Pronostica el régimen BEAR/NORMAL/BULL de la próxima sesión.

Lo usan ``notebooks/EDA_msgarch.ipynb`` y ``scripts/generate_markov_reports.py``.

Unidades (verificadas en la Fase 1 contra precios independientes):
``realized_return`` es log-retorno en %, ``forecast_vol_daily`` y ``realized_vol_*`` son desviaciones
estándar diarias en %. ``forecast_error = r² − σ²`` y ``qlike = ln σ² + r²/σ²`` están en unidades consistentes.

Benchmarks (el equivalente al *random walk* del análisis de ML):
* Volatilidad → volatilidad histórica de 20 sesiones conocida al pronosticar.
* Régimen     → persistencia: "mañana sigue el régimen de hoy".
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
from scipy import stats
from sqlalchemy.engine import Engine

from . import common
from .common import (  # noqa: F401  (re-exportados para el notebook: mkr.get_engine, mkr.query_db…)
    NEUTRAL, OUTPUT_ROOT, PROJECT_ROOT, REPORT_CSS, SEQ_BLUE, SERIES, STATUS, TEXT, TEXT_2,
    dropdown, fmt, fmt_p, get_engine, hex_to_rgba, query_db, require_rows, to_date,
)

log = logging.getLogger(__name__)

# ═════════════════════════════════════════════════════════════════════════════
# Configuración
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_OUTPUT_DIR = OUTPUT_ROOT / "markov"   # separado de output/ml/
REPORT_FAMILY = "Markov"

SCHEMA = "markov"
TABLES = [
    "msgarch_shadow_evaluations",
    "msgarch_shadow_forecasts",
    "price_regime_forecast_history",
    "price_regime_shadow_evaluation",
]

# ── Nombres de columnas ──────────────────────────────────────────────────────
# ⚠️ Verificados contra information_schema (Fase 1 del notebook). Si el esquema cambia,
#    ajusta SOLO estas constantes: el resto del módulo las usa por nombre.
COL_ASSET = "ticker"
COL_INFO_DATE = "information_date"        # fecha con la que se genera el pronóstico (t)
COL_TARGET_DATE = "forecast_for_date"     # sesión pronosticada (t+1)

# MSGARCH (volatilidad)
COL_VOL_FORECAST = "forecast_vol_daily"   # σ pronosticada, % diario
COL_RETURN = "realized_return"            # log-retorno realizado en t+1, en %
COL_VOL_PROXY = "realized_vol_5d"         # desv. estándar de 5 sesiones (incluye t+1), % diario
COL_VOL_HIST = "realized_vol_20d"         # desv. estándar de 20 sesiones, % diario
COL_PROB_LOW, COL_PROB_HIGH = "forecast_prob_low", "forecast_prob_high"
COL_FILT_HIGH = "filtered_prob_high"      # P(HIGH_VOL) filtrada en t → régimen vigente
COL_VOL_REGIME_FC = "forecast_regime"     # LOW_VOL / HIGH_VOL pronosticado
COL_VOL_REGIME_REAL = "realized_filtered_regime"
COL_VOL_HIT = "regime_hit"

# Régimen de precios
COL_RUN_ID = "run_id"                     # llave entre history y evaluation
COL_CURRENT = "current_regime"            # régimen vigente en t
COL_PR_PRED = "predicted_regime"          # = forecast_regime de history
COL_PR_REAL = "next_filtered_regime"      # régimen realizado en t+1 (posterior filtrado)
COL_PR_CORRECT = "correct"
COL_PR_VALID = "valid_for_metrics"
COL_PR_EVAL_DATE = "evaluation_date"
PRICE_PROB_COLS = {"BEAR": "forecast_prob_bear", "NORMAL": "forecast_prob_normal", "BULL": "forecast_prob_bull"}

VOL_REGIMES = ["LOW_VOL", "HIGH_VOL"]
PRICE_REGIMES = ["BEAR", "NORMAL", "BULL"]
VOL_REGIME_COLOR = {"LOW_VOL": SERIES[0], "HIGH_VOL": SERIES[1]}
PRICE_REGIME_COLOR = {"BEAR": "#ec4647", "NORMAL": NEUTRAL, "BULL": "#008a17"}

Z_95 = 1.96             # banda ±1.96σ → se espera ~5% de excedencias
CALIB_OK = (0.8, 1.25)  # rango aceptable de media(r²/σ²) (ideal = 1)
EXCEED_OK = 8.0         # % máximo aceptable de días fuera de ±1.96σ


# ═════════════════════════════════════════════════════════════════════════════
# Fase 1
# ═════════════════════════════════════════════════════════════════════════════
def load_schema_profile(engine: Engine) -> pd.DataFrame:
    return common.load_schema_profile(engine, SCHEMA, TABLES)


def load_table_sample(engine: Engine, table: str, n: int = 5) -> pd.DataFrame:
    if table not in TABLES:
        raise ValueError(f"Tabla fuera de la lista blanca: {table}")
    sample = query_db(engine, f"SELECT * FROM {SCHEMA}.{table} LIMIT :n", {"n": n}, label=table)
    for c in sample.columns:
        if sample[c].map(lambda v: isinstance(v, (dict, list))).any():
            sample[c] = sample[c].map(lambda v: (json.dumps(v)[:80] + "…") if isinstance(v, (dict, list)) else v)
    return sample


# ═════════════════════════════════════════════════════════════════════════════
# Carga
# ═════════════════════════════════════════════════════════════════════════════
def load_vol(engine: Engine) -> pd.DataFrame:
    """Pronósticos MSGARCH con su evaluación y métricas por fila (incluye benchmark de vol. histórica)."""
    df = require_rows(query_db(
        engine,
        f"""
        SELECT f.{COL_ASSET}, f.{COL_INFO_DATE}, f.{COL_TARGET_DATE}, f.model_version, f.model, f.distribution,
               f.record_origin, f.run_timestamp, f.filtered_prob_low, f.{COL_FILT_HIGH},
               f.{COL_PROB_LOW}, f.{COL_PROB_HIGH}, f.{COL_VOL_REGIME_FC}, f.forecast_operational_regime,
               f.forecast_confidence, f.switch_probability, f.{COL_VOL_FORECAST},
               e.{COL_VOL_REGIME_REAL}, e.{COL_VOL_HIT}, e.{COL_RETURN}, e.{COL_VOL_PROXY}, e.{COL_VOL_HIST},
               e.qlike AS qlike_db, e.evaluated
        FROM {SCHEMA}.msgarch_shadow_forecasts f
        LEFT JOIN {SCHEMA}.msgarch_shadow_evaluations e USING ({COL_ASSET}, {COL_INFO_DATE})
        """,
        label="msgarch",
    ), "msgarch_shadow_forecasts")
    to_date(df, [COL_INFO_DATE, COL_TARGET_DATE])
    df = (df.sort_values("run_timestamp").drop_duplicates([COL_ASSET, COL_INFO_DATE], keep="last")
          .sort_values([COL_ASSET, COL_TARGET_DATE]).reset_index(drop=True))

    df["current_regime"] = np.where(df[COL_FILT_HIGH] > 0.5, "HIGH_VOL", "LOW_VOL")
    df["predicts_change"] = df[COL_VOL_REGIME_FC] != df["current_regime"]
    df["is_evaluated"] = df["evaluated"].fillna(False).astype(bool) & df[COL_RETURN].notna()
    sigma, r = df[COL_VOL_FORECAST], df[COL_RETURN]
    df["abs_return"] = r.abs()
    df["z2"] = r ** 2 / sigma ** 2                    # ideal: media ≈ 1
    df["exceed"] = df["abs_return"] > Z_95 * sigma
    df["qlike_model"] = np.log(sigma ** 2) + df["z2"]  # pérdida QLIKE (Patton): menor es mejor

    # Benchmark: vol. histórica de 20 sesiones conocida en t = realized_vol_20d de la fila anterior,
    # solo si esa fila cerró exactamente en t (si hay huecos no se usa, para no mezclar ventanas).
    prev_target = df.groupby(COL_ASSET)[COL_TARGET_DATE].shift(1)
    prev_vol20 = df.groupby(COL_ASSET)[COL_VOL_HIST].shift(1)
    df["bench_vol"] = np.where(prev_target == df[COL_INFO_DATE], prev_vol20, np.nan)
    df["qlike_bench"] = np.log(df["bench_vol"] ** 2) + r ** 2 / df["bench_vol"] ** 2

    ev = df["is_evaluated"]
    df["persistence_hit"] = np.where(ev, df["current_regime"] == df[COL_VOL_REGIME_REAL], np.nan)
    df["is_transition"] = np.where(ev, df["current_regime"] != df[COL_VOL_REGIME_REAL], np.nan)
    return df


def load_price_regime(engine: Engine) -> pd.DataFrame:
    """Historial de pronósticos de régimen de precio unido a su evaluación (llave: ticker + run_id)."""
    prob_cols = ", ".join(f"h.{c}" for c in PRICE_PROB_COLS.values())
    df = require_rows(query_db(
        engine,
        f"""
        SELECT h.{COL_ASSET}, h.{COL_RUN_ID}, h.{COL_INFO_DATE}, h.{COL_TARGET_DATE}, h.{COL_CURRENT},
               {prob_cols}, h.forecast_regime, h.forecast_operational_regime, h.forecast_confidence,
               h.probability_switch, h.pipeline_version, h.record_origin, h.forecast_created_at,
               e.{COL_PR_EVAL_DATE}, e.{COL_PR_PRED}, e.{COL_PR_REAL}, e.next_filtered_confidence,
               e.log_loss, e.brier_score, e.{COL_PR_CORRECT}, e.{COL_PR_VALID}
        FROM {SCHEMA}.price_regime_forecast_history h
        LEFT JOIN {SCHEMA}.price_regime_shadow_evaluation e USING ({COL_ASSET}, {COL_RUN_ID})
        """,
        label="price_regime",
    ), "price_regime_forecast_history")
    to_date(df, [COL_INFO_DATE, COL_TARGET_DATE, COL_PR_EVAL_DATE])
    df = (df.sort_values("forecast_created_at").drop_duplicates([COL_ASSET, COL_INFO_DATE], keep="last")
          .reset_index(drop=True))
    # forecast_for_date viene nulo en parte del historial: se usa la fecha de evaluación como respaldo
    df["target_date"] = df[COL_TARGET_DATE].fillna(df[COL_PR_EVAL_DATE])
    df["predicts_change"] = df["forecast_regime"] != df[COL_CURRENT]
    df["is_evaluated"] = df[COL_PR_CORRECT].notna()
    df["is_valid"] = df["is_evaluated"] & df[COL_PR_VALID].fillna(False).astype(bool)
    ev = df["is_evaluated"]
    df["persistence_hit"] = np.where(ev, df[COL_CURRENT] == df[COL_PR_REAL], np.nan)
    df["is_transition"] = np.where(ev, df[COL_CURRENT] != df[COL_PR_REAL], np.nan)
    return df.sort_values([COL_ASSET, COL_INFO_DATE]).reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════
# Métricas por activo
# ═════════════════════════════════════════════════════════════════════════════
def _paired_wilcoxon(diff: pd.Series) -> float:
    d = diff.dropna()
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan
    return stats.wilcoxon(d).pvalue


def vol_summary(vol: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tk, g in vol.groupby(COL_ASSET):
        e = g[g["is_evaluated"]]
        both = e.dropna(subset=["qlike_bench"])
        trans = e[e["is_transition"] == 1]
        calib, exceed = e["z2"].mean(), e["exceed"].mean() * 100
        if calib > CALIB_OK[1] or exceed > EXCEED_OK:
            calib_txt = "subestima la volatilidad (la realidad se mueve más de lo pronosticado)"
        elif calib < CALIB_OK[0]:
            calib_txt = "sobreestima la volatilidad (bandas demasiado anchas)"
        else:
            calib_txt = "bien calibrado"
        d_qlike = (both["qlike_model"] - both["qlike_bench"]).mean()
        p = _paired_wilcoxon(both["qlike_model"] - both["qlike_bench"])
        rows.append({
            COL_ASSET: tk, "modelo": g["model"].mode().iat[0], "distribución": g["distribution"].mode().iat[0],
            "n": len(g), "n_evaluadas": len(e),
            "vol_pronosticada_%": e[COL_VOL_FORECAST].mean(), "vol_realizada_20d_%": e[COL_VOL_HIST].mean(),
            "calibración_r2/σ2": calib, "excedencias_1.96σ_%": exceed, "calibración": calib_txt,
            "QLIKE_modelo": both["qlike_model"].mean(), "QLIKE_vol_hist": both["qlike_bench"].mean(),
            "ΔQLIKE": d_qlike, "p_wilcoxon": p, "n_vs_bench": len(both),
            "supera_vol_hist": bool(d_qlike < 0) if pd.notna(d_qlike) else None,
            "acierto_régimen_%": e[COL_VOL_HIT].mean() * 100,
            "acierto_persistencia_%": e["persistence_hit"].mean() * 100,
            "%_pronostica_cambio": g["predicts_change"].mean() * 100,
            "cambios_reales": len(trans), "cambios_acertados": int(trans[COL_VOL_HIT].sum()),
        })
    return pd.DataFrame(rows).set_index(COL_ASSET)


def _balanced_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    recalls = [(y_pred[y_true == c] == c).mean() for c in y_true.unique()]
    return float(np.mean(recalls)) if recalls else np.nan


def price_summary(price: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tk, g in price.groupby(COL_ASSET):
        v = g[g["is_valid"]]
        trans = v[v["is_transition"] == 1]
        majority = v[COL_PR_REAL].value_counts(normalize=True)
        rows.append({
            COL_ASSET: tk, "pipeline": g["pipeline_version"].mode().iat[0], "n": len(g),
            "n_evaluadas": int(g["is_evaluated"].sum()), "n_válidas": len(v),
            "exactitud_%": v[COL_PR_CORRECT].mean() * 100,
            "exactitud_persistencia_%": v["persistence_hit"].mean() * 100,
            "exactitud_clase_mayoritaria_%": majority.iloc[0] * 100 if len(majority) else np.nan,
            "clase_mayoritaria": majority.index[0] if len(majority) else None,
            "exactitud_balanceada_%": _balanced_accuracy(v[COL_PR_REAL], v[COL_PR_PRED]) * 100 if len(v) else np.nan,
            "%_pronostica_cambio": g["predicts_change"].mean() * 100,
            "cambios_reales": len(trans), "cambios_acertados": int(trans[COL_PR_CORRECT].sum()),
            "log_loss": v["log_loss"].mean(), "brier": v["brier_score"].mean(),
        })
    return pd.DataFrame(rows).set_index(COL_ASSET)


@dataclass
class MarkovAnalysis:
    vol: pd.DataFrame
    vol_summary: pd.DataFrame
    price: pd.DataFrame
    price_summary: pd.DataFrame
    vol_tickers: list[str]
    price_tickers: list[str]
    ticker_color: dict
    generated_at: pd.Timestamp


def run_analysis(engine: Engine) -> MarkovAnalysis:
    vol, price = load_vol(engine), load_price_regime(engine)
    vol_tk, price_tk = sorted(vol[COL_ASSET].unique()), sorted(price[COL_ASSET].unique())
    all_tk = sorted(set(vol_tk) | set(price_tk))
    return MarkovAnalysis(
        vol=vol, vol_summary=vol_summary(vol), price=price, price_summary=price_summary(price),
        vol_tickers=vol_tk, price_tickers=price_tk,
        ticker_color={tk: SERIES[i % len(SERIES)] for i, tk in enumerate(all_tk)},
        generated_at=pd.Timestamp.now(),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Diagnósticos en texto
# ═════════════════════════════════════════════════════════════════════════════
def data_messages(a: MarkovAnalysis) -> list[str]:
    v, p = a.vol, a.price
    msgs = [
        f"MSGARCH: {len(v)} pronósticos de {len(a.vol_tickers)} activos, {int(v['is_evaluated'].sum())} evaluados | "
        f"origen: {v['record_origin'].value_counts().to_dict()} | modelos: {v['model'].value_counts().to_dict()}",
        f"Régimen de precio: {len(p)} pronósticos de {len(a.price_tickers)} activos, {int(p['is_evaluated'].sum())} "
        f"evaluados, {int(p['is_valid'].sum())} válidos para métricas | origen: {p['record_origin'].value_counts().to_dict()}",
    ]
    only_vol = sorted(set(a.vol_tickers) - set(a.price_tickers))
    if only_vol:
        msgs.append(f"ℹ️ Activos con modelo de volatilidad pero sin modelo de régimen de precio: {only_vol}")
    e = p[p["is_evaluated"]]
    if len(e) and not (e[COL_PR_PRED] == e["forecast_regime"]).all():
        msgs.append("⚠️ predicted_regime (evaluación) no coincide siempre con forecast_regime (historial).")
    n_null = int(p[COL_TARGET_DATE].isna().sum())
    if n_null:
        msgs.append(f"ℹ️ {n_null} pronósticos de régimen sin forecast_for_date: se usa evaluation_date como fecha objetivo.")
    return msgs


def vs_bench_text(r: pd.Series) -> str:
    """Veredicto frente a la vol. histórica de 20 sesiones (QLIKE), con su significancia."""
    if r["supera_vol_hist"] is None:
        return "sin comparación (faltan datos)"
    p = r["p_wilcoxon"]
    sig = pd.notna(p) and p < 0.05
    if r["supera_vol_hist"]:
        return "✅ mejor que la vol. histórica" + (f" (significativo, p={p:.2f})" if sig else f" (no significativo, p={fmt_p(p)})")
    return ("❌ significativamente PEOR que la vol. histórica" + f" (p={p:.2f})" if sig
            else f"❌ no mejora a la vol. histórica (no significativo, p={fmt_p(p)})")


def vol_messages(a: MarkovAnalysis) -> list[str]:
    s = a.vol_summary
    msgs = []
    for tk, r in s.iterrows():
        bench = vs_bench_text(r)
        msgs.append(f"{tk:<6} {r['modelo']:<22} calibración r²/σ² = {r['calibración_r2/σ2']:.2f}, "
                    f"excedencias {r['excedencias_1.96σ_%']:.0f}% → {r['calibración']} | {bench}")
    n_better = int((s["supera_vol_hist"] == True).sum())  # noqa: E712
    msgs.append(f"🧭 {n_better}/{len(s)} activos mejoran a la volatilidad histórica de 20 sesiones (QLIKE).")
    msgs.append(f"🧭 Régimen de volatilidad: acierto medio {s['acierto_régimen_%'].mean():.1f}% vs persistencia "
                f"{s['acierto_persistencia_%'].mean():.1f}%; cambios reales acertados: "
                f"{int(s['cambios_acertados'].sum())}/{int(s['cambios_reales'].sum())}.")
    return msgs


def price_messages(a: MarkovAnalysis) -> list[str]:
    s = a.price_summary
    msgs = []
    for tk, r in s.iterrows():
        edge = r["exactitud_%"] - r["exactitud_persistencia_%"]
        msgs.append(f"{tk:<6} exactitud {r['exactitud_%']:.1f}% | persistencia {r['exactitud_persistencia_%']:.1f}% "
                    f"({edge:+.1f} pp) | clase mayoritaria {r['clase_mayoritaria']} {r['exactitud_clase_mayoritaria_%']:.0f}% "
                    f"| cambios acertados {r['cambios_acertados']}/{r['cambios_reales']}")
    if (s["%_pronostica_cambio"] == 0).all():
        msgs.append("⚠️ El modelo NUNCA pronostica un cambio de régimen: siempre repite el régimen vigente. Su exactitud "
                    "es, por construcción, la de la persistencia, y no puede anticipar ninguna transición.")
    v = a.price[a.price["is_valid"]]
    msgs.append(f"🧭 Global: exactitud {v[COL_PR_CORRECT].mean():.1%} vs persistencia {v['persistence_hit'].mean():.1%}; "
                f"exactitud balanceada {_balanced_accuracy(v[COL_PR_REAL], v[COL_PR_PRED]):.1%}; "
                f"distribución real {v[COL_PR_REAL].value_counts(normalize=True).round(3).to_dict()}.")
    return msgs


# ═════════════════════════════════════════════════════════════════════════════
# Figuras — volatilidad (MSGARCH)
# ═════════════════════════════════════════════════════════════════════════════
def _title(text: str) -> str:
    return f"Modelos {REPORT_FAMILY} — {text}"


def _vol_title(a: MarkovAnalysis, tk: str) -> str:
    r = a.vol_summary.loc[tk]
    return _title(f"Volatilidad pronosticada vs realizada: <b>{tk}</b> ({r['modelo']})<br>"
                  f"<sup>r²/σ² = {r['calibración_r2/σ2']:.2f} · excedencias ±1.96σ {r['excedencias_1.96σ_%']:.0f}% "
                  f"(obj. 5%) → {r['calibración']}</sup>")


def _legend_kw(legend: str | None) -> dict:
    return {"legend": legend} if legend else {}


def _vol_traces(a: MarkovAnalysis, tk: str, visible: bool = True, legend: str | None = None) -> list[go.Scatter]:
    """Las 5 trazas de volatilidad de un activo (|r|, vol. 5d, σ pronosticada, benchmark, excedencias)."""
    g = a.vol[a.vol[COL_ASSET] == tk]
    e = g[g["is_evaluated"]]
    color, kw = a.ticker_color[tk], _legend_kw(legend)
    ex = e[e["exceed"]]
    return [
        go.Scatter(x=e[COL_TARGET_DATE], y=e["abs_return"], mode="markers", visible=visible,
                   name="|retorno| diario (proxy ruidoso)", marker=dict(color=NEUTRAL, size=6, opacity=0.6),
                   hovertemplate="%{x|%d %b %Y}<br>|r| = %{y:.2f}%<extra></extra>", **kw),
        go.Scatter(x=e[COL_TARGET_DATE], y=e[COL_VOL_PROXY], mode="lines", visible=visible,
                   name="Vol. realizada 5 sesiones", line=dict(color=TEXT, width=2),
                   hovertemplate="%{x|%d %b %Y}<br>Vol. realizada 5d: %{y:.2f}%<extra></extra>", **kw),
        go.Scatter(x=g[COL_TARGET_DATE], y=g[COL_VOL_FORECAST], mode="lines+markers", visible=visible,
                   name="Vol. pronosticada (MSGARCH)", line=dict(color=color, width=2.5), marker=dict(size=5),
                   hovertemplate="%{x|%d %b %Y}<br>σ pronosticada: %{y:.2f}%<extra></extra>", **kw),
        go.Scatter(x=g[COL_TARGET_DATE], y=g["bench_vol"], mode="lines", visible=visible,
                   name="Benchmark: vol. histórica 20d", line=dict(color=NEUTRAL, width=2, dash="dash"),
                   hovertemplate="%{x|%d %b %Y}<br>Vol. hist. 20d: %{y:.2f}%<extra></extra>", **kw),
        go.Scatter(x=ex[COL_TARGET_DATE], y=ex["abs_return"], mode="markers", visible=visible,
                   name="|r| > 1.96σ (excedencia)",
                   marker=dict(symbol="x", size=10, color=STATUS["critical"], line=dict(width=1, color="#fff")),
                   hovertemplate="%{x|%d %b %Y}<br>Excedencia: |r| = %{y:.2f}%<extra></extra>", **kw),
    ]


def fig_vol_forecast_vs_realized(a: MarkovAnalysis, initial: str | None = None) -> go.Figure:
    """σ pronosticada vs proxies de volatilidad realizada, con menú por activo."""
    fig, per = go.Figure(), 5
    tickers = a.vol_tickers
    first = initial if initial in tickers else tickers[0]
    for tk in tickers:
        for tr in _vol_traces(a, tk, visible=tk == first):
            fig.add_trace(tr)
    n = per * len(tickers)
    buttons = []
    for i, tk in enumerate(tickers):
        vis = [False] * n
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": _vol_title(a, tk)}]))
    fig.update_layout(title=_vol_title(a, first), updatemenus=dropdown(buttons, active=tickers.index(first)),
                      height=560, margin=dict(t=150),
                      yaxis_title="Volatilidad diaria (%)", xaxis_title="Sesión pronosticada", hovermode="x unified")
    return fig


def _regime_prob_title(a: MarkovAnalysis, tk: str) -> str:
    r = a.vol_summary.loc[tk]
    return _title(f"Probabilidad de régimen de volatilidad: <b>{tk}</b><br><sup>Acierto {r['acierto_régimen_%']:.0f}% "
                  f"vs persistencia {r['acierto_persistencia_%']:.0f}% · cambios acertados "
                  f"{r['cambios_acertados']}/{r['cambios_reales']}</sup>")


VOL_PROB_YAXIS = dict(range=[0, 1.17], tickvals=[0, 0.25, 0.5, 0.75, 1, 1.06, 1.12],
                      ticktext=["0%", "25%", "50%", "75%", "100%", "Realizado", "Fallos"])


def _vol_prob_traces(a: MarkovAnalysis, tk: str, visible: bool = True, legend: str | None = None) -> list[go.Scatter]:
    """Las 5 trazas de régimen de volatilidad: P(LOW)/P(HIGH) apiladas, realizado (y=1.06) y fallos (y=1.12)."""
    g = a.vol[a.vol[COL_ASSET] == tk]
    e = g[g["is_evaluated"]]
    kw = _legend_kw(legend)
    traces = [go.Scatter(
        x=g[COL_TARGET_DATE], y=g[col], mode="lines", stackgroup=f"vol_{tk}", visible=visible,
        name=f"P({reg}) pronosticada", line=dict(width=0.5, color=VOL_REGIME_COLOR[reg]),
        fillcolor=hex_to_rgba(VOL_REGIME_COLOR[reg], 0.55),
        hovertemplate="%{x|%d %b %Y}<br>P(" + reg + ") = %{y:.1%}<extra></extra>", **kw)
        for reg, col in [("LOW_VOL", COL_PROB_LOW), ("HIGH_VOL", COL_PROB_HIGH)]]
    for reg in VOL_REGIMES:
        r = e[e[COL_VOL_REGIME_REAL] == reg]
        traces.append(go.Scatter(
            x=r[COL_TARGET_DATE], y=[1.06] * len(r), mode="markers", visible=visible, name=f"Realizado: {reg}",
            marker=dict(symbol="square", size=9, color=VOL_REGIME_COLOR[reg], line=dict(width=1, color="#fff")),
            hovertemplate="%{x|%d %b %Y}<br>Régimen realizado: " + reg + "<extra></extra>", **kw))
    miss = e[e[COL_VOL_HIT] == False]  # noqa: E712
    traces.append(go.Scatter(
        x=miss[COL_TARGET_DATE], y=[1.12] * len(miss), mode="markers", visible=visible, name="Pronóstico fallido",
        marker=dict(symbol="x", size=10, color=STATUS["critical"]),
        hovertemplate="%{x|%d %b %Y}<br>Fallo de régimen<extra></extra>", **kw))
    return traces


def fig_vol_regime_probability(a: MarkovAnalysis, initial: str | None = None) -> go.Figure:
    """Áreas apiladas P(LOW_VOL)/P(HIGH_VOL) pronosticadas + régimen realizado y fallos."""
    fig, per = go.Figure(), 5
    tickers = a.vol_tickers
    first = initial if initial in tickers else tickers[0]
    for tk in tickers:
        for tr in _vol_prob_traces(a, tk, visible=tk == first):
            fig.add_trace(tr)
    n = per * len(tickers)
    buttons = []
    for i, tk in enumerate(tickers):
        vis = [False] * n
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": _regime_prob_title(a, tk)}]))
    fig.update_layout(title=_regime_prob_title(a, first), updatemenus=dropdown(buttons, active=tickers.index(first)),
                      height=540, margin=dict(t=150, l=90),
                      yaxis=dict(**VOL_PROB_YAXIS, title="Probabilidad pronosticada"),
                      xaxis_title="Sesión pronosticada", hovermode="x unified")
    return fig


def fig_vol_summary(a: MarkovAnalysis) -> go.Figure:
    """Calibración por activo: media r²/σ² (ideal 1) y % de excedencias (ideal 5%), en dos paneles."""
    s = a.vol_summary.sort_values("calibración_r2/σ2")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Media r²/σ² (ideal = 1)", "Días fuera de ±1.96σ (ideal ≈ 5%)"))
    out_cal = ~s["calibración_r2/σ2"].between(*CALIB_OK)
    out_exc = s["excedencias_1.96σ_%"] > EXCEED_OK
    ok_c, bad_c = SERIES[0], STATUS["serious"]  # color = estado (con texto), no identidad del activo
    colors_cal = np.where(out_cal, bad_c, ok_c)
    colors_exc = np.where(out_exc, bad_c, ok_c)
    fig.add_trace(go.Bar(x=s["calibración_r2/σ2"], y=s.index, orientation="h", marker_color=colors_cal, showlegend=False,
                         text=s["calibración_r2/σ2"].round(2), textposition="outside", cliponaxis=False,
                         hovertemplate="%{y}: r²/σ² = %{x:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=s["excedencias_1.96σ_%"], y=s.index, orientation="h", marker_color=colors_exc, showlegend=False,
                         text=s["excedencias_1.96σ_%"].round(1).astype(str) + "%", textposition="outside",
                         cliponaxis=False, hovertemplate="%{y}: %{x:.1f}% de excedencias<extra></extra>"), row=1, col=2)
    fig.add_vline(x=1, line=dict(color=TEXT_2, dash="dash", width=1.5), row=1, col=1)
    fig.add_vline(x=5, line=dict(color=TEXT_2, dash="dash", width=1.5), row=1, col=2)
    fig.update_layout(title=_title("Calibración de la volatilidad MSGARCH por activo<br><sup>Naranja = fuera de rango "
                                   f"(r²/σ² fuera de {CALIB_OK[0]}–{CALIB_OK[1]} o excedencias > {EXCEED_OK:.0f}%) · "
                                   "a la derecha de la línea = subestima la volatilidad</sup>"),
                      height=140 + 34 * len(s), margin=dict(t=130, r=60))
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Figuras — régimen de precios
# ═════════════════════════════════════════════════════════════════════════════
def _confusion(v: pd.DataFrame) -> pd.DataFrame:
    return (pd.crosstab(v[COL_PR_PRED], v[COL_PR_REAL])
            .reindex(index=PRICE_REGIMES, columns=PRICE_REGIMES, fill_value=0))


def _confusion_title(a: MarkovAnalysis, key: str) -> str:
    if key == "Todos":
        v = a.price[a.price["is_valid"]]
        acc, pers = v[COL_PR_CORRECT].mean() * 100, v["persistence_hit"].mean() * 100
    else:
        r = a.price_summary.loc[key]
        acc, pers = r["exactitud_%"], r["exactitud_persistencia_%"]
    return _title(f"Régimen de precio — matriz de confusión: <b>{key}</b><br>"
                  f"<sup>Exactitud {acc:.1f}% · persistencia {pers:.1f}% · % por fila = de lo pronosticado, cuánto se cumplió</sup>")


def fig_price_confusion(a: MarkovAnalysis, initial: str = "Todos") -> go.Figure:
    """Matriz pronosticado × realizado (conteos y % por fila), con menú 'Todos' + cada activo."""
    keys = ["Todos", *a.price_tickers]
    first = initial if initial in keys else "Todos"
    fig = go.Figure()
    for key in keys:
        v = a.price[a.price["is_valid"] & ((a.price[COL_ASSET] == key) | (key == "Todos"))]
        cm = _confusion(v)
        pct = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0) * 100
        txt = np.where(cm.values > 0, cm.astype(str).values + "<br>" + pct.round(0).fillna(0).astype(int).astype(str).values + "%", "0")
        fig.add_trace(go.Heatmap(
            z=pct.values, x=[f"Real: {c}" for c in PRICE_REGIMES], y=[f"Pronóstico: {c}" for c in PRICE_REGIMES],
            text=txt, texttemplate="%{text}", zmin=0, zmax=100, visible=key == first, xgap=3, ygap=3,
            colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)],
            colorbar=dict(title="% de la fila", thickness=12), customdata=cm.values,
            hovertemplate="%{y} → %{x}<br>%{customdata} casos (%{z:.0f}% de la fila)<extra></extra>"))
    buttons = []
    for i, key in enumerate(keys):
        vis = [j == i for j in range(len(keys))]
        buttons.append(dict(label=key, method="update", args=[{"visible": vis}, {"title.text": _confusion_title(a, key)}]))
    fig.update_layout(title=_confusion_title(a, first), updatemenus=dropdown(buttons, active=keys.index(first)),
                      height=520, margin=dict(t=150),
                      xaxis=dict(side="bottom", showgrid=False), yaxis=dict(showgrid=False, autorange="reversed"))
    return fig


def fig_price_accuracy_vs_baselines(a: MarkovAnalysis) -> go.Figure:
    """Exactitud del modelo vs persistencia y clase mayoritaria, por activo."""
    s = a.price_summary
    fig = go.Figure()
    series = [("exactitud_%", "Modelo", SERIES[0]), ("exactitud_persistencia_%", "Persistencia (régimen de hoy)", SERIES[1]),
              ("exactitud_clase_mayoritaria_%", "Siempre la clase mayoritaria", SERIES[2]),
              ("exactitud_balanceada_%", "Modelo · exactitud balanceada", SERIES[3])]
    for col, name, color in series:
        fig.add_trace(go.Bar(x=s.index, y=s[col], name=name, marker_color=color,
                             customdata=np.stack([s["cambios_acertados"], s["cambios_reales"], s["n_válidas"]], axis=-1),
                             hovertemplate="<b>%{x}</b> · " + name + ": %{y:.1f}%<br>cambios de régimen acertados: "
                                           "%{customdata[0]}/%{customdata[1]} · n = %{customdata[2]}<extra></extra>"))
    fig.update_layout(title=_title("Régimen de precio — ¿el modelo aporta algo sobre la persistencia?<br><sup>Si la barra "
                                   "azul es igual a la naranja, el modelo solo repite el régimen vigente</sup>"),
                      barmode="group", bargap=0.25, bargroupgap=0.08, height=520, margin=dict(t=150),
                      yaxis=dict(title="Exactitud (%)", range=[0, 105]), xaxis_title="Activo")
    return fig


_TRACKS = ["Vigente al pronosticar (t)", "Pronóstico (t+1)", "Realizado (t+1)"]


def _price_timeline_traces(a: MarkovAnalysis, tk: str, visible: bool = True
                           ) -> tuple[list[go.Scatter], list[go.Scatter]]:
    """(4 trazas de pistas de régimen + fallos, 3 trazas de probabilidades apiladas) de un activo, sin leyenda."""
    g = a.price[a.price[COL_ASSET] == tk].sort_values("target_date")
    tracks = []
    for d, col, label in [(g, COL_CURRENT, _TRACKS[0]), (g, "forecast_regime", _TRACKS[1]),
                          (g[g["is_evaluated"]], COL_PR_REAL, _TRACKS[2])]:
        tracks.append(go.Scatter(
            x=d["target_date"], y=[label] * len(d), mode="markers", visible=visible, showlegend=False,
            marker=dict(symbol="square", size=11, color=d[col].map(PRICE_REGIME_COLOR).fillna(NEUTRAL)),
            customdata=d[col], hovertemplate="%{x|%d %b %Y}<br>" + label + ": %{customdata}<extra></extra>"))
    miss = g[g["is_evaluated"] & (g[COL_PR_CORRECT] == False)]  # noqa: E712
    tracks.append(go.Scatter(
        x=miss["target_date"], y=[_TRACKS[1]] * len(miss), mode="markers", visible=visible, showlegend=False,
        marker=dict(symbol="x-thin", size=14, color=TEXT, line=dict(width=2.5, color=TEXT)),
        customdata=miss[COL_PR_REAL],
        hovertemplate="%{x|%d %b %Y}<br>Fallo: el realizado fue %{customdata}<extra></extra>"))
    probs = [go.Scatter(
        x=g["target_date"], y=g[PRICE_PROB_COLS[reg]], mode="lines", stackgroup=f"price_{tk}", visible=visible,
        showlegend=False, line=dict(width=0.5, color=PRICE_REGIME_COLOR[reg]),
        fillcolor=hex_to_rgba(PRICE_REGIME_COLOR[reg], 0.6),
        hovertemplate="%{x|%d %b %Y}<br>P(" + reg + ") = %{y:.1%}<extra></extra>") for reg in PRICE_REGIMES]
    return tracks, probs


def _timeline_title(a: MarkovAnalysis, tk: str) -> str:
    r = a.price_summary.loc[tk]
    return _title(f"Timeline de régimen de precio: <b>{tk}</b><br><sup>Exactitud {r['exactitud_%']:.0f}% · "
                  f"pronostica cambio en {r['%_pronostica_cambio']:.0f}% de los días · cambios reales acertados "
                  f"{r['cambios_acertados']}/{r['cambios_reales']}</sup>")


def fig_price_regime_timeline(a: MarkovAnalysis, initial: str | None = None) -> go.Figure:
    """Fila 1: régimen vigente, pronosticado y realizado por fecha objetivo. Fila 2: probabilidades apiladas."""
    tickers = a.price_tickers
    first = initial if initial in tickers else tickers[0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.38, 0.62], vertical_spacing=0.08,
                        subplot_titles=("Régimen por sesión (✕ = pronóstico fallido)",
                                        "Probabilidad pronosticada de cada régimen"))
    per = 7
    for tk in tickers:
        tracks, probs = _price_timeline_traces(a, tk, visible=tk == first)
        for tr in tracks:
            fig.add_trace(tr, row=1, col=1)
        for tr in probs:
            fig.add_trace(tr, row=2, col=1)
    n_data = per * len(tickers)
    for reg in PRICE_REGIMES:  # leyenda común
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=reg,
                                 marker=dict(symbol="square", size=11, color=PRICE_REGIME_COLOR[reg])), row=1, col=1)
    n_legend = len(fig.data) - n_data
    buttons = []
    for i, tk in enumerate(tickers):
        vis = [False] * n_data + [True] * n_legend
        vis[i * per:(i + 1) * per] = [True] * per
        buttons.append(dict(label=tk, method="update", args=[{"visible": vis}, {"title.text": _timeline_title(a, tk)}]))
    fig.update_layout(title=_timeline_title(a, first), updatemenus=dropdown(buttons, y=1.2, active=tickers.index(first)),
                      height=640,
                      margin=dict(t=150, l=190), hovermode="closest")
    fig.update_yaxes(categoryorder="array", categoryarray=_TRACKS[::-1], showgrid=False, row=1, col=1)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", row=2, col=1)
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Dashboard por activo (4 paneles con eje temporal compartido, make_subplots)
# ═════════════════════════════════════════════════════════════════════════════
REPORTS_SUBDIR = "reportes_por_activo"


def asset_report_title(tk: str) -> str:
    return f"Análisis de Modelos {REPORT_FAMILY} - Activo: {tk}"


def all_tickers(a: MarkovAnalysis) -> list[str]:
    return sorted(set(a.vol_tickers) | set(a.price_tickers))


def fig_asset_dashboard(a: MarkovAnalysis, tk: str) -> go.Figure:
    """Dashboard de un activo: paneles apilados que comparten el eje de fechas (zoom sincronizado).

    MSGARCH (si el activo lo tiene):
      · Volatilidad pronosticada vs realizada, benchmark y excedencias.        → legend
      · Probabilidad de régimen de volatilidad + régimen realizado y fallos.  → legend2
    Régimen de precio (si el activo lo tiene):
      · Timeline vigente / pronóstico / realizado.                             → legend3
      · Probabilidad pronosticada BEAR / NORMAL / BULL.                        (usa legend3)
    Un activo sin uno de los modelos (AMZN, PLTR) muestra solo los paneles que tiene.
    """
    has_vol, has_price = tk in a.vol_tickers, tk in a.price_tickers
    panels: list[tuple[str, str, float]] = []   # (clave, subtítulo, altura relativa)
    if has_vol:
        rv = a.vol_summary.loc[tk]
        panels += [
            ("vol", f"<b>Volatilidad pronosticada vs realizada</b> · {rv['modelo']} — r²/σ² = "
                    f"{rv['calibración_r2/σ2']:.2f}, excedencias {rv['excedencias_1.96σ_%']:.0f}% (obj. 5%)", 0.33),
            ("vol_prob", f"<b>Régimen de volatilidad</b> — acierto {rv['acierto_régimen_%']:.0f}% vs persistencia "
                         f"{rv['acierto_persistencia_%']:.0f}% · cambios acertados "
                         f"{rv['cambios_acertados']}/{rv['cambios_reales']}", 0.22),
        ]
    if has_price:
        rp = a.price_summary.loc[tk]
        panels += [
            ("price", f"<b>Régimen de precio por sesión</b> (✕ = fallo) — exactitud {rp['exactitud_%']:.0f}% vs "
                      f"persistencia {rp['exactitud_persistencia_%']:.0f}% · cambios acertados "
                      f"{rp['cambios_acertados']}/{rp['cambios_reales']}", 0.17),
            ("price_prob", "<b>Probabilidad pronosticada de régimen de precio</b>", 0.28),
        ]
    if not panels:
        raise ValueError(f"{tk} no tiene datos de ningún modelo de Markov")
    row = {key: i + 1 for i, (key, _, _) in enumerate(panels)}
    total = sum(h for *_, h in panels)
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True,
                        row_heights=[h / total for *_, h in panels],
                        vertical_spacing=0.3 / len(panels), subplot_titles=[t for _, t, _ in panels])
    for ann in fig.layout.annotations:   # separa cada subtítulo del borde superior de su panel
        ann.yshift = 8

    if has_vol:
        for tr in _vol_traces(a, tk, legend="legend"):
            fig.add_trace(tr, row=row["vol"], col=1)
        for tr in _vol_prob_traces(a, tk, legend="legend2"):
            fig.add_trace(tr, row=row["vol_prob"], col=1)
        fig.update_yaxes(title_text="Volatilidad diaria (%)", rangemode="tozero", row=row["vol"], col=1)
        fig.update_yaxes(**VOL_PROB_YAXIS, title_text="Probabilidad", row=row["vol_prob"], col=1)
    if has_price:
        tracks, probs = _price_timeline_traces(a, tk)
        for tr in tracks:
            fig.add_trace(tr, row=row["price"], col=1)
        for tr in probs:
            fig.add_trace(tr, row=row["price_prob"], col=1)
        for reg in PRICE_REGIMES:  # leyenda de colores de régimen
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=reg, legend="legend3",
                                     marker=dict(symbol="square", size=11, color=PRICE_REGIME_COLOR[reg])),
                          row=row["price"], col=1)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Pronóstico fallido", legend="legend3",
                                 marker=dict(symbol="x-thin", size=12, color=TEXT, line=dict(width=2.5, color=TEXT))),
                      row=row["price"], col=1)
        fig.update_yaxes(categoryorder="array", categoryarray=_TRACKS[::-1], showgrid=False, row=row["price"], col=1)
        fig.update_yaxes(range=[0, 1], tickformat=".0%", title_text="Probabilidad", row=row["price_prob"], col=1)

    # Cada leyenda a la derecha de su panel (dominios calculados por make_subplots)
    def top(key: str) -> float:
        return fig.layout[f"yaxis{'' if row[key] == 1 else row[key]}"].domain[1]

    legend_style = dict(orientation="v", xanchor="left", yanchor="top", x=1.01, font=dict(size=11),
                        bgcolor="rgba(0,0,0,0)", traceorder="normal")
    legends = {}
    if has_vol:
        legends.update(legend=dict(**legend_style, y=top("vol")), legend2=dict(**legend_style, y=top("vol_prob")))
    if has_price:
        legends["legend3"] = dict(**legend_style, y=top("price"))
    fig.update_layout(
        title=dict(text=asset_report_title(tk), font=dict(size=20)),
        height=170 + 295 * len(panels), hovermode="x unified", margin=dict(t=90, l=190, r=230, b=60), **legends,
    )
    fig.update_xaxes(showticklabels=True)  # fechas visibles en cada panel, no solo en el último
    return fig


def _kpi(label: str, value: str) -> str:
    return f'<div class="kpi"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div></div>'


def price_verdict(r: pd.Series) -> str:
    """Veredicto del régimen de precio de un activo frente a la persistencia."""
    if r["%_pronostica_cambio"] == 0:
        return ("❌ nunca pronostica un cambio de régimen: repite el régimen vigente, así que su exactitud "
                f"({r['exactitud_%']:.1f}%) es la de la persistencia y anticipa {r['cambios_acertados']} de "
                f"{r['cambios_reales']} cambios reales.")
    edge = r["exactitud_%"] - r["exactitud_persistencia_%"]
    return (f"{'✅' if edge > 0 else '❌'} {edge:+.1f} pp frente a la persistencia; cambios acertados "
            f"{r['cambios_acertados']}/{r['cambios_reales']}.")


def render_asset_report_html(a: MarkovAnalysis, tk: str, plotlyjs: str | bool = "cdn") -> str:
    """Página HTML completa del dashboard de un activo."""
    has_vol, has_price = tk in a.vol_tickers, tk in a.price_tickers
    fig_html = fig_asset_dashboard(a, tk).to_html(full_html=False, include_plotlyjs=plotlyjs,
                                                  config={"displaylogo": False, "responsive": True})
    title = asset_report_title(tk)

    sub, kpis, verdicts = [], [], []
    notes = ['El <b>régimen "realizado"</b> es el posterior filtrado del propio modelo en la sesión siguiente, no una '
             "etiqueta externa de mercado: los aciertos miden coherencia interna del modelo. La referencia justa es "
             "la persistencia (repetir el régimen de hoy)."]
    if has_vol:
        rv, g = a.vol_summary.loc[tk], a.vol[a.vol[COL_ASSET] == tk]
        sub.append(f"MSGARCH: <b>{html.escape(str(rv['modelo']))}</b> ({html.escape(str(rv['distribución']))}) · "
                   f"{g[COL_TARGET_DATE].min():%Y-%m-%d} → {g[COL_TARGET_DATE].max():%Y-%m-%d} · "
                   f"n = {int(rv['n_evaluadas'])} evaluados")
        kpis += [_kpi("Calibración r²/σ² (ideal 1)", fmt(rv["calibración_r2/σ2"], ".2f")),
                 _kpi("Excedencias ±1.96σ (obj. 5%)", fmt(rv["excedencias_1.96σ_%"], ".1f", "%")),
                 _kpi("ΔQLIKE vs vol. hist. 20d (<0 mejor)", fmt(rv["ΔQLIKE"], "+.3f")),
                 _kpi("Acierto régimen vol. / persistencia",
                      f"{fmt(rv['acierto_régimen_%'], '.0f', '%')} / {fmt(rv['acierto_persistencia_%'], '.0f', '%')}")]
        verdicts += [f"<b>Calibración de la volatilidad:</b> {html.escape(rv['calibración'])}.",
                     f"<b>Frente a la vol. histórica 20d (QLIKE):</b> {html.escape(vs_bench_text(rv))}.",
                     f"<b>Régimen de volatilidad:</b> acierta {rv['acierto_régimen_%']:.1f}% vs "
                     f"{rv['acierto_persistencia_%']:.1f}% de la persistencia; anticipa {rv['cambios_acertados']} de "
                     f"{rv['cambios_reales']} cambios reales."]
    else:
        notes.append("Este activo no tiene modelo MSGARCH de volatilidad.")
    if has_price:
        rp = a.price_summary.loc[tk]
        sub.append(f"Régimen de precio: <b>{html.escape(str(rp['pipeline']))}</b> · n = {int(rp['n_válidas'])} válidos")
        kpis += [_kpi("Exactitud régimen precio", fmt(rp["exactitud_%"], ".1f", "%")),
                 _kpi("Exactitud persistencia", fmt(rp["exactitud_persistencia_%"], ".1f", "%")),
                 _kpi("Cambios de régimen acertados", f"{rp['cambios_acertados']}/{rp['cambios_reales']}")]
        verdicts.append(f"<b>Régimen de precio:</b> {html.escape(price_verdict(rp))}")
    else:
        notes.append("Este activo no tiene modelo de régimen de precio (BEAR/NORMAL/BULL): el dashboard muestra "
                     "solo los paneles de volatilidad.")

    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{REPORT_CSS}</style></head><body>
<span class="tag">{REPORT_FAMILY}</span><span class="tag">Shadow</span>
<h1>{html.escape(title)}</h1>
<p class="sub">{" · ".join(sub)} · <a href="index.html">← todos los activos</a></p>
{"".join(f'<div class="warn">{n}</div>' for n in notes)}
<div class="kpis">{"".join(kpis)}</div>
<div class="verdicts">{"".join(f'<div class="verdict">{v}</div>' for v in verdicts)}</div>
{fig_html}
<footer>Generado {a.generated_at:%Y-%m-%d %H:%M} · esquema {SCHEMA} · volatilidades en % diario · benchmark de
volatilidad = vol. histórica de 20 sesiones conocida al pronosticar. Ver docs/auditoria_markov.md.</footer>
</body></html>"""


def _asset_index_html(a: MarkovAnalysis, tickers: list[str]) -> str:
    vs, ps = a.vol_summary, a.price_summary
    rows = []
    for tk in tickers:
        v = vs.loc[tk] if tk in vs.index else None
        p = ps.loc[tk] if tk in ps.index else None
        rows.append(
            f'<tr><td><a href="{tk}.html"><b>{html.escape(tk)}</b></a></td>'
            f"<td>{fmt(v['calibración_r2/σ2'], '.2f') if v is not None else '—'}</td>"
            f"<td>{fmt(v['excedencias_1.96σ_%'], '.1f', '%') if v is not None else '—'}</td>"
            f"<td>{html.escape(vs_bench_text(v)) if v is not None else '—'}</td>"
            f"<td>{fmt(p['exactitud_%'], '.1f', '%') if p is not None else '—'}</td>"
            f"<td>{f'{p.cambios_acertados}/{p.cambios_reales}' if p is not None else '—'}</td></tr>")
    return (f'<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Modelos {REPORT_FAMILY} — '
            f'reportes por activo</title><style>{REPORT_CSS}</style></head><body><span class="tag">{REPORT_FAMILY}</span>'
            f"<h1>Análisis de Modelos {REPORT_FAMILY} — Reportes por activo</h1>"
            f'<p class="sub">Generado {a.generated_at:%Y-%m-%d %H:%M} · <a href="../index.html">resumen global</a></p>'
            "<table><tr><th>Activo</th><th>r²/σ² (ideal 1)</th><th>Excedencias (obj. 5%)</th>"
            "<th>vs vol. histórica 20d</th><th>Exactitud régimen precio</th><th>Cambios de precio acertados</th></tr>"
            f"{''.join(rows)}</table></body></html>")


# ═════════════════════════════════════════════════════════════════════════════
# Exportación
# ═════════════════════════════════════════════════════════════════════════════
GLOBAL_FIGURES = {
    "vol_pronosticada_vs_realizada.html": fig_vol_forecast_vs_realized,
    "vol_probabilidad_regimen.html": fig_vol_regime_probability,
    "vol_calibracion_por_activo.html": fig_vol_summary,
    "regimen_precio_matriz_confusion.html": fig_price_confusion,
    "regimen_precio_vs_persistencia.html": fig_price_accuracy_vs_baselines,
    "regimen_precio_timeline.html": fig_price_regime_timeline,
}


def _index_html(a: MarkovAnalysis, files: list[str]) -> str:
    vs, ps = a.vol_summary, a.price_summary
    vol_rows = "".join(
        f"<tr><td><b>{html.escape(tk)}</b></td><td>{html.escape(r['modelo'])}</td>"
        f"<td>{fmt(r['calibración_r2/σ2'], '.2f')}</td><td>{fmt(r['excedencias_1.96σ_%'], '.1f', '%')}</td>"
        f"<td>{html.escape(r['calibración'])}</td>"
        f"<td>{'sí' if r['supera_vol_hist'] else ('no' if r['supera_vol_hist'] is not None else '—')}</td>"
        f"<td>{fmt(r['acierto_régimen_%'], '.1f', '%')} / {fmt(r['acierto_persistencia_%'], '.1f', '%')}</td></tr>"
        for tk, r in vs.iterrows())
    price_rows = "".join(
        f"<tr><td><b>{html.escape(tk)}</b></td><td>{fmt(r['exactitud_%'], '.1f', '%')}</td>"
        f"<td>{fmt(r['exactitud_persistencia_%'], '.1f', '%')}</td><td>{fmt(r['exactitud_balanceada_%'], '.1f', '%')}</td>"
        f"<td>{fmt(r['%_pronostica_cambio'], '.0f', '%')}</td><td>{r['cambios_acertados']}/{r['cambios_reales']}</td></tr>"
        for tk, r in ps.iterrows())
    links = "".join(f'<li><a href="{f}">{html.escape(f)}</a></li>' for f in files)
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Análisis de Modelos {REPORT_FAMILY}</title><style>{REPORT_CSS}</style></head><body>
<span class="tag">{REPORT_FAMILY}</span><span class="tag">Shadow</span>
<h1>Análisis de Modelos {REPORT_FAMILY}</h1>
<p class="sub">Generado {a.generated_at:%Y-%m-%d %H:%M} · esquema {SCHEMA} · MSGARCH (volatilidad) y régimen de precios
· <a href="{REPORTS_SUBDIR}/index.html">dashboards por activo →</a></p>
<h3>Gráficos</h3><ul>{links}</ul>
<h3>Volatilidad (MSGARCH)</h3>
<table><tr><th>Activo</th><th>Modelo</th><th>r²/σ² (ideal 1)</th><th>Excedencias ±1.96σ (ideal ≈5%)</th>
<th>Calibración</th><th>¿Mejora vol. hist. 20d?</th><th>Acierto régimen modelo / persistencia</th></tr>{vol_rows}</table>
<h3>Régimen de precios</h3>
<table><tr><th>Activo</th><th>Exactitud</th><th>Persistencia</th><th>Exactitud balanceada</th>
<th>% días que pronostica cambio</th><th>Cambios acertados</th></tr>{price_rows}</table>
<footer>Los regímenes "realizados" son el posterior filtrado del propio modelo en la sesión siguiente, no una etiqueta
externa de mercado. Ver Readme.md.</footer></body></html>"""


def export_reports(a: MarkovAnalysis, output_dir: str | Path = DEFAULT_OUTPUT_DIR, *,
                   plotlyjs: str | bool = "cdn", tickers: list[str] | None = None) -> tuple[list[Path], list[tuple]]:
    """Escribe los HTML en ``output_dir`` (por defecto ``output/markov/``).

    - los 6 gráficos globales (``GLOBAL_FIGURES``) + ``index.html``
    - ``reportes_por_activo/<TICKER>.html`` (dashboard) + ``index.html``

    ``plotlyjs="cdn"`` = archivos livianos (requieren internet); ``True`` = offline (~4.5 MB c/u).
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

    universe = all_tickers(a)
    for tk in [t for t in (tickers or universe) if t in universe]:
        try:
            path = reports_dir / f"{tk}.html"
            path.write_text(render_asset_report_html(a, tk, plotlyjs), encoding="utf-8")
            generated.append(path)
        except Exception as exc:  # noqa: BLE001
            log.exception("Falló el reporte de %s", tk)
            failed.append((tk, exc))
    ok = [tk for tk in universe if (reports_dir / f"{tk}.html").exists()]
    (reports_dir / "index.html").write_text(_asset_index_html(a, ok), encoding="utf-8")
    generated.append(reports_dir / "index.html")
    return generated, failed
