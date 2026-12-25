"""Acceso de SOLO LECTURA al grafo para la app del analista (``app/analista.py``).

Dos fuentes con la misma interfaz:

* :class:`FuenteNeo4j`: consulta el grafo de trabajo. Todas las consultas son constantes de este módulo
  (el analista no escribe Cypher) y corren en modo de acceso READ: el servidor rechaza cualquier escritura
  (``Neo.ClientError.Statement.AccessMode``).
* :class:`FuenteDemo`: lee un JSON exportado del grafo (``data/demo/analista_demo.json``) para mirar la app
  o correr los tests sin Neo4j.

Credenciales (nunca se imprimen ni se escriben):

1. ``--env-file <ruta>`` si se pasa (igual que ``scripts/build_graph.py``);
2. si no, las variables ``NEO4J_*`` de la sesión, cuando ``NEO4J_URI`` está definida;
3. si no, ``.env.neo4j`` en la raíz del repo (lo recomendado en ``docs/README_grafo.md`` §3.3).

Uso como script, para regenerar el JSON de demo desde un grafo cargado::

    python -m src.analista_datos --exportar-demo data/demo/analista_demo.json --env-file .env.neo4j
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE_DEFAULT = ROOT / ".env.neo4j"
DEMO_FILE_DEFAULT = ROOT / "data" / "demo" / "analista_demo.json"
NEO4J_REQUIRED = ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD")

# Casos que se exportan al JSON de demo: los dos del smoke test y uno por cada caso borde de la UI.
CASOS_DEMO: tuple[tuple[str, str], ...] = (
    ("AAPL", "2026-12-10"),   # smoke test: 7 campeones, excedencias, LOSS de ML
    ("GOOGL", "2026-12-23"),  # smoke test: día calmo, h=5/10/20 pendientes
    ("BAP", "2026-12-23"),    # campeón de ML baseline → TIE por BASELINE_MODEL
    ("AMZN", "2026-12-23"),   # sin ML ni régimen de precio (fuera de alcance por diseño)
    ("AVGO", "2026-12-23"),   # solo Volatilidad
    ("GOOGL", "2026-10-14"),  # REPORTED_MISMATCH en régimen de precio
    ("GOOGL", "2026-11-03"),  # V7: retornos de Markov y Volatilidad difieren > 5 pb
    ("AAPL", "2026-09-21"),   # markov_vol sin benchmark (NOT_COMPARABLE); ML antes de su inicio
    ("AAPL", "2026-12-28"),   # destino futuro: todo pendiente
)


class ConfigError(RuntimeError):
    """Configuración de Neo4j incompleta o inválida (mensaje apto para mostrar al analista)."""


@dataclass(frozen=True)
class Neo4jSettings:
    uri: str
    user: str
    password: str = field(repr=False)          # nunca aparece en repr() ni en logs
    database: str = "neo4j"
    origen: str = ""                           # de dónde salió la configuración (para mostrar, sin secretos)


def neo4j_settings(env_file: Path | None = None) -> Neo4jSettings:
    """Resuelve la conexión según el orden documentado arriba. No escribe nada en disco."""
    from dotenv import dotenv_values

    if env_file is not None:
        if not env_file.is_file():
            raise ConfigError(f"--env-file {env_file} no existe")
        values = {k: v for k, v in dotenv_values(env_file).items() if k.startswith("NEO4J_") and v}
        origen = f"archivo {env_file.name}"
    elif os.environ.get("NEO4J_URI"):
        values = {k: v for k, v in os.environ.items() if k.startswith("NEO4J_") and v}
        origen = "variables de entorno NEO4J_*"
    elif ENV_FILE_DEFAULT.is_file():
        values = {k: v for k, v in dotenv_values(ENV_FILE_DEFAULT).items() if k.startswith("NEO4J_") and v}
        origen = f"archivo {ENV_FILE_DEFAULT.name}"
    else:
        raise ConfigError("No hay configuración de Neo4j: creá .env.neo4j en la raíz del repo "
                          "(ver docs/README_grafo.md, sección 3.3) o definí NEO4J_URI, NEO4J_USER y NEO4J_PASSWORD.")
    missing = [k for k in NEO4J_REQUIRED if not values.get(k)]
    if missing:
        raise ConfigError(f"Faltan {', '.join(missing)} en {origen}.")
    return Neo4jSettings(values["NEO4J_URI"], values["NEO4J_USER"], values["NEO4J_PASSWORD"],
                         values.get("NEO4J_DATABASE") or "neo4j", origen)


# ═════════════════════════════════════════════════════════════════════════════
# Consultas (solo MATCH; parámetros siempre por $param, nunca concatenados)
# ═════════════════════════════════════════════════════════════════════════════
CYPHER_ULTIMO_RUN = """
MATCH (r:Run)
RETURN properties(r) AS run
ORDER BY r.started_at DESC
LIMIT 1"""

CYPHER_ACTIVOS = """
MATCH (a:Asset)
OPTIONAL MATCH (a)-[s:IN_SCOPE]->(b:Branch)
WITH a, b, s ORDER BY b.id
RETURN a.ticker AS ticker,
       [x IN collect(CASE WHEN b IS NULL THEN null ELSE
          {branch: b.id, first_target: s.first_target, last_target: s.last_target,
           n_forecasts: s.n_forecasts} END) WHERE x IS NOT NULL] AS ramas
ORDER BY ticker"""

# Fechas destino disponibles para un activo, con cuántos campeones hay, cuántos están evaluados y de qué ramas.
CYPHER_FECHAS = """
MATCH (:Asset {ticker: $ticker})-[:HAS_DAY]->(d:AssetDay)
OPTIONAL MATCH (d)-[:HAS_FORECAST]->(f:Forecast {role: 'champion'})
WITH d, f ORDER BY f.branch
WITH d, collect(f) AS campeones, collect(DISTINCT f.branch) AS ramas
RETURN toString(d.target_date) AS date,
       size(campeones) AS n_campeones,
       size([c IN campeones WHERE c.is_evaluated]) AS n_evaluados,
       ramas
ORDER BY date DESC"""

# Todo el activo-día en UNA consulta: el AssetDay, el alcance del activo y cada pronóstico con su modelo,
# su arista EVALUATED_AGAINST (si existe) y el id del benchmark. Q1 no alcanza porque no trae las propiedades
# propias de cada rama (q05/q95 de ML, probabilidades de régimen, horizontes de Volatilidad, etc.).
CYPHER_ACTIVO_DIA = """
MATCH (a:Asset {ticker: $ticker})-[:HAS_DAY]->(d:AssetDay {target_date: date($fecha)})
OPTIONAL MATCH (a)-[s:IN_SCOPE]->(br:Branch)
WITH a, d, [x IN collect(CASE WHEN br IS NULL THEN null ELSE
              {branch: br.id, benchmark: br.benchmark, first_target: s.first_target,
               last_target: s.last_target, n_forecasts: s.n_forecasts} END) WHERE x IS NOT NULL] AS alcance
OPTIONAL MATCH (d)-[:HAS_FORECAST]->(f:Forecast)
OPTIONAL MATCH (f)-[:PRODUCED_BY]->(m:Model)
OPTIONAL MATCH (f)-[e:EVALUATED_AGAINST]->(b:Forecast)
WITH d, alcance, f, m, e, b
ORDER BY f.branch, f.horizon_sessions, f.role
RETURN properties(d) AS day, alcance,
       collect(CASE WHEN f IS NULL THEN null ELSE
         {f: properties(f), labels: labels(f), model: properties(m), edge: properties(e), bench_id: b.id}
       END) AS forecasts"""


def _nativo(valor: Any) -> Any:
    """neo4j.time.* → texto ISO (fechas 'YYYY-MM-DD'), recursivo. Así el payload es JSON puro."""
    if hasattr(valor, "iso_format"):
        return valor.iso_format()
    if isinstance(valor, (date, datetime)):
        return valor.isoformat()
    if isinstance(valor, dict):
        return {k: _nativo(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_nativo(v) for v in valor]
    return valor


class Fuente(Protocol):
    """Interfaz común de las dos fuentes de datos de la app."""

    descripcion: str

    def ultimo_run(self) -> dict | None: ...
    def activos(self) -> list[dict]: ...
    def fechas(self, ticker: str) -> list[dict]: ...
    def activo_dia(self, ticker: str, fecha: str) -> dict | None: ...


class FuenteNeo4j:
    """Lectura del grafo con un driver compartido (la app lo cachea con ``st.cache_resource``)."""

    def __init__(self, settings: Neo4jSettings, timeout_s: float = 8.0):
        from neo4j import GraphDatabase

        self._db = settings.database
        self.descripcion = f"Neo4j {settings.uri} · base {settings.database} ({settings.origen})"
        self._driver = GraphDatabase.driver(settings.uri, auth=(settings.user, settings.password),
                                            connection_timeout=timeout_s, notifications_min_severity="OFF")
        try:
            self._driver.verify_connectivity()
        except Exception:
            self._driver.close()
            raise

    def close(self) -> None:
        self._driver.close()

    def _leer(self, query: str, **params: Any) -> list[dict]:
        from neo4j import RoutingControl

        records, _, _ = self._driver.execute_query(query, params, database_=self._db,
                                                   routing_=RoutingControl.READ)
        return [_nativo(r.data()) for r in records]

    def ultimo_run(self) -> dict | None:
        rows = self._leer(CYPHER_ULTIMO_RUN)
        return rows[0]["run"] if rows else None

    def activos(self) -> list[dict]:
        return self._leer(CYPHER_ACTIVOS)

    def fechas(self, ticker: str) -> list[dict]:
        return self._leer(CYPHER_FECHAS, ticker=ticker)

    def activo_dia(self, ticker: str, fecha: str) -> dict | None:
        try:
            date.fromisoformat(fecha)
        except ValueError:
            return None
        rows = self._leer(CYPHER_ACTIVO_DIA, ticker=ticker, fecha=fecha)
        if not rows:
            return None
        row = rows[0]
        return {"ticker": ticker, "fecha": fecha, "day": row["day"], "alcance": row["alcance"],
                "forecasts": row["forecasts"]}


class FuenteDemo:
    """Mismos métodos que :class:`FuenteNeo4j`, leyendo el JSON exportado por :func:`exportar_demo`."""

    def __init__(self, ruta: Path = DEMO_FILE_DEFAULT):
        with ruta.open(encoding="utf-8") as fh:
            self._data = json.load(fh)
        self.descripcion = (f"Demo sin conexión ({ruta.name}, exportado {self._data.get('exportado', '—')}): "
                            "solo algunos activos-día")

    def ultimo_run(self) -> dict | None:
        return self._data.get("run")

    def activos(self) -> list[dict]:
        return self._data.get("activos", [])

    def fechas(self, ticker: str) -> list[dict]:
        return self._data.get("fechas", {}).get(ticker, [])

    def activo_dia(self, ticker: str, fecha: str) -> dict | None:
        return self._data.get("dias", {}).get(f"{ticker}|{fecha}")


def exportar_demo(fuente: FuenteNeo4j, ruta: Path, casos: tuple[tuple[str, str], ...] = CASOS_DEMO) -> dict:
    """Escribe el JSON de demo con el último :Run, los activos de los casos y sus activos-día."""
    tickers = sorted({t for t, _ in casos})
    dias, fechas = {}, {}
    for ticker, fecha in casos:
        dia = fuente.activo_dia(ticker, fecha)
        if dia is None:
            raise SystemExit(f"{ticker} {fecha}: no existe ese activo-día en el grafo")
        dias[f"{ticker}|{fecha}"] = dia
    for ticker in tickers:
        incluidas = {f for t, f in casos if t == ticker}
        fechas[ticker] = [f for f in fuente.fechas(ticker) if f["date"] in incluidas]
    run = fuente.ultimo_run() or {}
    run = {k: v for k, v in run.items() if k != "report_path"}   # ruta local de quien exportó: no se versiona
    data = {"exportado": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "run": run,
            "activos": [a for a in fuente.activos() if a["ticker"] in tickers], "fechas": fechas, "dias": dias}
    ruta.parent.mkdir(parents=True, exist_ok=True)
    # Una línea por activo-día: compacto, pero un cambio de datos se ve en el diff por activo-día.
    cuerpo = ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}"
                        for k, v in sorted(dias.items()))
    cabecera = json.dumps({k: v for k, v in data.items() if k != "dias"}, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"))
    ruta.write_text(cabecera[:-1] + ',\n"dias": {\n' + cuerpo + "\n}}\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exporta el JSON de demo de la app del analista (solo lectura).")
    p.add_argument("--exportar-demo", type=Path, required=True, help="ruta del JSON a escribir")
    p.add_argument("--env-file", type=Path, default=None, help="archivo con NEO4J_* (ver docstring del módulo)")
    args = p.parse_args(argv)
    try:
        fuente = FuenteNeo4j(neo4j_settings(args.env_file))
    except ConfigError as exc:
        print(f"Error de configuración: {exc}", file=sys.stderr)
        return 1
    try:
        data = exportar_demo(fuente, args.exportar_demo)
    finally:
        fuente.close()
    print(f"{len(data['dias'])} activos-día exportados a {args.exportar_demo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
