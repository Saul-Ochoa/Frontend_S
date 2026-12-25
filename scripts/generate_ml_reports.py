"""Genera los reportes HTML de la auditoría de modelos Machine Learning en shadow.

Lee PostgreSQL (credenciales del .env de la raíz), recalcula todo el análisis por activo
y escribe en output/ml/ sin abrir Jupyter. Usa la misma lógica que el notebook
(src/ml_reporting.py).

Ejemplos (desde la raíz del proyecto, con el .venv activado):
    python scripts/generate_ml_reports.py
    python scripts/generate_ml_reports.py --offline
    python scripts/generate_ml_reports.py --tickers NVDA ORCL --output-dir output/ml_prueba
    python scripts/generate_ml_reports.py --quiet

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

from src import ml_reporting as mlr  # noqa: E402  (requiere el sys.path de arriba)

log = logging.getLogger("generate_ml_reports")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera los reportes HTML de la auditoría de modelos ML shadow en output/ml/.")
    parser.add_argument("--output-dir", type=Path, default=mlr.DEFAULT_OUTPUT_DIR,
                        help=f"Carpeta de salida (por defecto: {mlr.DEFAULT_OUTPUT_DIR.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="Ruta del .env con las credenciales (por defecto: .env de la raíz del proyecto)")
    parser.add_argument("--tickers", nargs="+", metavar="TICKER",
                        help="Generar dashboards solo para estos activos (los globales siempre se generan)")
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

    try:
        engine = mlr.get_engine(args.env_file)
        log.info("Cargando datos de %s y calculando el análisis por activo…", mlr.SCHEMA)
        analysis = mlr.run_analysis(engine)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    finally:
        if "engine" in locals():
            engine.dispose()

    if args.tickers:
        wanted = [t.upper() for t in args.tickers]
        unknown = sorted(set(wanted) - set(analysis.tickers))
        if unknown:
            log.warning("Activos sin datos (se ignoran): %s. Disponibles: %s", unknown, analysis.tickers)
        wanted = [t for t in wanted if t in analysis.tickers]
        if not wanted:
            log.error("Ninguno de los activos pedidos tiene datos.")
            return 1
    else:
        wanted = None

    for section, messages in [("Calidad del panel", mlr.qc_messages(analysis)),
                              ("Salud del pipeline", mlr.health_messages(analysis)),
                              ("Campeón por activo", mlr.champion_messages(analysis)),
                              ("Drift", mlr.drift_messages(analysis))]:
        log.info("── %s", section)
        for msg in messages:
            log.info("   %s", msg)

    generated, failed = mlr.export_reports(analysis, output_dir, plotlyjs=True if args.offline else "cdn",
                                           tickers=wanted)
    log.info("── %d archivos generados en %s (%.1fs)", len(generated), output_dir, time.perf_counter() - started)
    for path in generated:
        log.info("   %s", path.relative_to(output_dir))
    for name, exc in failed:
        log.error("   ❌ %s: %s: %s", name, exc.__class__.__name__, exc)
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
