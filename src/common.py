"""Utilidades compartidas por las ramas de análisis (``ml_reporting`` y ``markov_reporting``).

- Conexión a PostgreSQL desde el ``.env`` y consultas robustas (``get_engine``, ``query_db``).
- Conversión de tipos (NUMERIC → float, fechas).
- Estilo visual común de Plotly (paleta, plantilla ``audit``) y formateo de números.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dotenv import find_dotenv, load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "output"   # output/ml/ y output/markov/ cuelgan de aquí

# ═════════════════════════════════════════════════════════════════════════════
# Base de datos
# ═════════════════════════════════════════════════════════════════════════════
REQUIRED_VARS = ["DB_USER", "DB_PASS", "DB_HOST", "DB_PORT", "DB_NAME"]


def get_engine(env_path: str | Path | None = None) -> Engine:
    """Crea el motor SQLAlchemy a partir del ``.env`` (raíz del proyecto por defecto)."""
    if env_path is None:
        default = PROJECT_ROOT / ".env"
        env_path = default if default.is_file() else find_dotenv(usecwd=True)
    if not env_path or not Path(env_path).is_file():
        raise FileNotFoundError("No se encontró el archivo .env (debe estar en la raíz del proyecto).")
    load_dotenv(env_path, override=False)
    missing = [v for v in REQUIRED_VARS if not os.getenv(v)]
    if missing:
        raise ValueError(f"Faltan variables en el .env: {', '.join(missing)}")
    return create_engine(
        URL.create(
            drivername="postgresql+psycopg",
            username=os.getenv("DB_USER"),
            password=os.getenv("DB_PASS"),
            host=os.getenv("DB_HOST"),
            port=int(os.getenv("DB_PORT")),
            database=os.getenv("DB_NAME"),
        ),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 10},
    )


def query_db(engine: Engine, sql: str, params: dict | None = None, *, retries: int = 2,
             label: str = "") -> pd.DataFrame:
    """Consulta de solo lectura → DataFrame.

    Reintenta cortes de conexión con backoff; los errores de SQL no se reintentan.
    Nunca lanza: si falla devuelve un DataFrame vacío con el motivo en ``df.attrs["error"]``.
    """
    tag = f"[{label}] " if label else ""
    error = "error desconocido"
    for attempt in range(retries + 1):
        try:
            with engine.connect() as conn:
                return pd.read_sql(text(sql), conn, params=params or {})
        except OperationalError as exc:
            msg = str(getattr(exc, "orig", exc)).strip().splitlines()[0]
            if attempt < retries:
                wait = 2 ** attempt
                log.warning("%sError de conexión (%s). Reintento %d/%d en %ds…", tag, msg, attempt + 1, retries, wait)
                time.sleep(wait)
                continue
            error = f"Conexión fallida tras {retries + 1} intentos: {msg}"
        except ProgrammingError as exc:
            error = "Error de SQL (¿nombre de tabla/columna?): " + str(getattr(exc, "orig", exc)).strip().splitlines()[0]
        except SQLAlchemyError as exc:
            error = f"Error de base de datos: {exc.__class__.__name__}: {exc}"
        break
    log.error("%s%s", tag, error)
    empty = pd.DataFrame()
    empty.attrs["error"] = error
    return empty


def require_rows(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Lanza un error legible si la consulta falló o vino vacía."""
    if df.empty:
        raise RuntimeError(f"Sin datos para «{name}»: {df.attrs.get('error', 'la consulta no devolvió filas')}")
    return df


def to_float(df: pd.DataFrame, cols) -> pd.DataFrame:
    """PostgreSQL NUMERIC llega como Decimal (dtype object): lo pasamos a float."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def to_date(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.normalize()
    return df


def load_schema_profile(engine: Engine, schema: str, tables: list[str]) -> pd.DataFrame:
    """Columnas y tipos (information_schema) de ``tables`` + número de filas de cada una."""
    schema_df = require_rows(query_db(
        engine,
        """
        SELECT table_name, ordinal_position, column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_schema = :schema AND table_name = ANY(:tables)
        ORDER BY table_name, ordinal_position
        """,
        {"schema": schema, "tables": tables},
        label="information_schema",
    ), "information_schema.columns")
    counts = {}
    for t in schema_df["table_name"].unique():  # nombres de una lista blanca → seguro en el FROM
        n = query_db(engine, f"SELECT COUNT(*) AS n FROM {schema}.{t}", label=t)
        counts[t] = int(n.at[0, "n"]) if not n.empty else float("nan")
    schema_df["table_rows"] = schema_df["table_name"].map(counts)
    return schema_df


# ═════════════════════════════════════════════════════════════════════════════
# Estilo
# ═════════════════════════════════════════════════════════════════════════════
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#ececec", "#9c9c9c"


def apply_plot_theme() -> None:
    """Registra la plantilla ``audit`` y la deja por defecto."""
    pio.templates["audit"] = go.layout.Template(
        layout=dict(
            font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=TEXT),
            title=dict(font=dict(size=17), x=0.01, xanchor="left"),
            colorway=SERIES,
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            xaxis=dict(gridcolor=GRID, linecolor="#d0d0d0", zeroline=False),
            yaxis=dict(gridcolor=GRID, linecolor="#d0d0d0", zeroline=False),
            hoverlabel=dict(bgcolor="#ffffff", font_color=TEXT, bordercolor="#d0d0d0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=60, r=30, t=110, b=50),
        )
    )
    pio.templates.default = "plotly_white+audit"


apply_plot_theme()


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def fmt(v, spec: str, suffix: str = "") -> str:
    return "—" if v is None or pd.isna(v) else f"{v:{spec}}{suffix}"


def fmt_p(p) -> str:
    return "n/d" if p is None or pd.isna(p) else f"{p:.3f}"


def dropdown(buttons: list[dict], y: float = 1.22, active: int = 0) -> list[dict]:
    """Menú desplegable estándar (arriba a la derecha); ``active`` = índice de la opción visible al abrir."""
    return [dict(buttons=buttons, direction="down", x=1.0, xanchor="right", y=y, yanchor="top",
                 bgcolor="#ffffff", bordercolor="#d0d0d0", showactive=True, active=active)]


REPORT_CSS = """
body{font-family:Inter,Segoe UI,Arial,sans-serif;color:#191919;max-width:1240px;margin:28px auto;padding:0 20px}
h1{margin:0 0 4px;font-size:26px} .sub{color:#666;margin:0 0 6px}
.tag{display:inline-block;background:#eaf2fd;color:#1757ac;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:600;margin-right:6px}
.warn{background:#fff6e0;border-left:4px solid #fbb315;padding:8px 12px;border-radius:4px;margin:10px 0;font-size:14px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:16px 0}
.kpi{border:1px solid #e3e3e3;border-radius:10px;padding:10px 14px}
.kpi .v{font-size:22px;font-weight:600} .kpi .l{color:#666;font-size:12.5px}
.verdicts{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:10px;margin-bottom:8px}
.verdict{background:#f6f8fb;border-left:4px solid #257de0;padding:9px 13px;border-radius:4px;font-size:14px}
table{border-collapse:collapse;font-size:13px} td,th{border-bottom:1px solid #eee;padding:5px 10px;text-align:left}
footer{color:#888;font-size:12px;margin-top:20px;border-top:1px solid #eee;padding-top:10px}
a{color:#1757ac}
"""
