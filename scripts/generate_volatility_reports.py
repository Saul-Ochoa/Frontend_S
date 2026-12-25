"""Genera los reportes HTML de la auditoría de modelos de Volatilidad (volatility.forecast_history).

Lee PostgreSQL (credenciales del .env de la raíz), reconstruye la volatilidad realizada, recalcula el
análisis por activo y escribe, sin abrir Jupyter:

* output/volatility/                     → gráficos globales + index.html
* output/volatility/reportes_por_activo/ → un dashboard por activo ("Análisis de Volatilidad - Activo: <TICKER>")

Usa la misma lógica que notebooks/EDA_volatility.ipynb (src/volatility_reporting.py).

Ejemplos (desde la raíz del proyecto, con el .venv activado):
    python scripts/generate_volatility_reports.py
    python scripts/generate_volatility_reports.py --tickers NVDA SMH --horizon 10
    python scripts/generate_volatility_reports.py --offline --quiet

Códigos de salida: 0 = OK · 1 = error de configuración o de datos · 2 = algún reporte falló.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import volatility_reporting as vr  # noqa: E402  (requiere el sys.path de arriba)

log = logging.getLogger("generate_volatility_reports")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera los reportes HTML de la auditoría de modelos de Volatilidad en output/volatility/.")
    parser.add_argument("--output-dir", type=Path, default=vr.DEFAULT_OUTPUT_DIR,
                        help=f"Carpeta de salida (por defecto: {vr.DEFAULT_OUTPUT_DIR.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="Ruta del .env con las credenciales (por defecto: .env de la raíz del proyecto)")
    parser.add_argument("--tickers", nargs="+", default=None, metavar="TICKER",
                        help="Generar dashboards solo para estos activos (por defecto: todos)")
    parser.add_argument("--horizon", type=int, choices=vr.HORIZONS, default=vr.DEFAULT_HORIZON,
                        help=f"Horizonte (sesiones) de los gráficos y dashboards (por defecto: {vr.DEFAULT_HORIZON})")
    parser.add_argument("--offline", action="store_true",
                        help="Incrustar plotly.js en cada HTML (~4.5 MB c/u) para verlos sin internet")
    parser.add_argument("--quiet", action="store_true", help="Mostrar solo advertencias y errores")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # emojis/acentos en consolas Windows (cp1252), también en --help
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    started = time.perf_counter()
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir

    engine = None
    try:
        engine = vr.get_engine(args.env_file)
        log.info("Cargando %s.%s y reconstruyendo la volatilidad realizada…", vr.SCHEMA, vr.TABLE)
        analysis = vr.run_analysis(engine, horizon=args.horizon)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    finally:
        if engine is not None:
            engine.dispose()

    for section, messages in [("Datos", vr.data_messages(analysis)),
                              (f"Resumen por activo (horizonte {args.horizon})", vr.summary_messages(analysis))]:
        log.info("── %s", section)
        for msg in messages:
            log.info("   %s", msg)

    tickers = [t.upper() for t in args.tickers] if args.tickers else None
    if tickers:
        unknown = sorted(set(tickers) - set(analysis.tickers))
        if unknown:
            log.warning("Activos sin datos de volatilidad (se omiten): %s. Disponibles: %s", unknown, analysis.tickers)
    generated, failed = vr.export_reports(analysis, output_dir, plotlyjs=True if args.offline else "cdn",
                                          tickers=tickers)
    log.info("── %d archivos generados en %s (%.1fs)", len(generated), output_dir, time.perf_counter() - started)
    for path in generated:
        log.info("   %s", path.relative_to(output_dir))
    for name, exc in failed:
        log.error("   ❌ %s: %s: %s", name, exc.__class__.__name__, exc)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
