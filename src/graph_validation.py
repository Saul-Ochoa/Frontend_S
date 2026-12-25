"""Validaciones posteriores a la carga del grafo (plan §5) y conciliación de indicadores (plan §6, Q5).

* ``run_validations``: ejecuta ``queries/validations/*.cypher`` (V1–V7, R8–R10 y S1) y devuelve los Issue.
* ``reconcile_kpis``: compara Q5 (``queries/q5.cypher``) con los DataFrames de ``run_analysis()`` y con los
  ``index.html`` regenerados en la misma corrida.
* ``report_json``: escribe ``output/graph/runs/<run_id>/validation.json``.

Las dos primeras devuelven ``CheckedIssues``: una ``list[Issue]`` que además lleva ``.checks`` (resultado por
check) para el JSON y para la tabla del orquestador. Solo leen el grafo.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .graph_common import PROJECT_ROOT, GraphRunReport, Issue, ScopeConfig, TradingCalendar, read_query

log = logging.getLogger(__name__)

QUERIES_DIR = PROJECT_ROOT / "queries"
VALIDATIONS_DIR = QUERIES_DIR / "validations"
SAMPLE_MAX = 20                 # filas de muestra por check en validation.json
ISSUES_PER_CHECK = 500          # Issue por fila como máximo en cada check (V7 llegó a 52 el 2026-12-25)
REL_TOL = 1e-9                  # grafo vs DataFrame
ABS_TOL = 1e-12

# Severidad de cada check (plan §5.2). S1 es agregada: usa el calendario que recibe run_validations.
SEVERITY = {"v1": "ERROR", "v2a": "ERROR", "v2b": "ERROR", "s1": "ERROR", "v3a": "ERROR", "v3b": "ERROR",
            "v3c": "ERROR", "v4": "ERROR", "v5": "ERROR", "v7": "WARNING", "r8a": "ERROR", "r8b": "WARNING",
            "r9": "WARNING", "r10": "INFO"}
STRUCTURAL = ("v2a", "v2b", "s1", "v3a", "v3b", "v3c", "v4", "v5")     # se omiten si V1 falla (fail-fast)
MARKOV_VOL = "markov_vol"


# ═════════════════════════════════════════════════════════════════════════════
# Tipos
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class CheckResult:
    id: str
    severity: str
    passed: bool | None            # None = no se ejecutó (fail-fast de V1)
    n_rows: int = 0
    sample: list[dict] = field(default_factory=list)
    detail: str = ""


class CheckedIssues(list):
    """``list[Issue]`` con el resultado de cada check en ``.checks``."""

    def __init__(self, issues: Iterable[Issue] = (), checks: Iterable[CheckResult] = ()) -> None:
        super().__init__(issues)
        self.checks: list[CheckResult] = list(checks)


# ═════════════════════════════════════════════════════════════════════════════
# Utilidades
# ═════════════════════════════════════════════════════════════════════════════
def load_query(name: str | Path) -> str:
    """Lee ``queries/<name>.cypher`` o ``queries/validations/<name>.cypher`` (o una ruta) sin el ';' final."""
    path = Path(name)
    if not path.suffix:
        path = next((p for p in (QUERIES_DIR / f"{name}.cypher", VALIDATIONS_DIR / f"{name}.cypher") if p.is_file()),
                    VALIDATIONS_DIR / f"{name}.cypher")
    text = path.read_text(encoding="utf-8").strip()
    return text[:-1].rstrip() if text.endswith(";") else text


def native(value: Any) -> Any:
    """neo4j.time.Date/DateTime → date/datetime de Python; listas y dicts recursivo."""
    if hasattr(value, "to_native"):
        return value.to_native()
    if isinstance(value, list):
        return [native(v) for v in value]
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    return value


def plain(value: Any) -> Any:
    """Valor apto para JSON: fechas en ISO, NaN/inf → None."""
    value = native(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple, set)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "item"):                 # escalares de numpy
        return plain(value.item())
    return str(value)


def _num(value: Any) -> float | None:
    """Número finito o None (NaN, None, pd.NA)."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _issue_from_row(check_id: str, severity: str, row: Mapping[str, Any]) -> Issue:
    made_on = native(row.get("made_on"))
    return Issue(severity, check_id.upper(), str(row.get("rama") or "graph"),
                 row.get("activo") if isinstance(row.get("activo"), str) else None,
                 made_on if type(made_on) is date else None,
                 json.dumps(plain(dict(row)), ensure_ascii=False))


def _row_check(check_id: str, rows: list[dict], limit: int | None = None) -> tuple[CheckResult, list[Issue]]:
    sev = SEVERITY[check_id]
    issues = [_issue_from_row(check_id, sev, r) for r in rows[:ISSUES_PER_CHECK]]
    detail = f"tope LIMIT {limit} alcanzado: puede haber más filas" if limit and len(rows) >= limit else ""
    return CheckResult(check_id, sev, not rows, len(rows), plain(rows[:SAMPLE_MAX]), detail), issues


_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.I)


def _query_limit(cypher: str) -> int | None:
    m = _LIMIT.search(cypher)
    return int(m.group(1)) if m else None


# ═════════════════════════════════════════════════════════════════════════════
# Checks con lógica en Python
# ═════════════════════════════════════════════════════════════════════════════
def _expected_counts(reports: Sequence[GraphRunReport]) -> dict[tuple[str, str, str], int]:
    out: dict[tuple[str, str, str], int] = {}
    for rep in reports:
        for key, n in rep.expected.items():
            out[key] = out.get(key, 0) + int(n)
    return out


def _check_v1(rows: list[dict], reports: Sequence[GraphRunReport]) -> tuple[CheckResult, list[Issue]]:
    expected = _expected_counts(reports)
    graph = {(r["rama"], r["activo"], r["rol"]): int(r["n"]) for r in rows}
    diffs = [{"rama": k[0], "activo": k[1], "rol": k[2], "grafo": graph.get(k, 0), "esperado": expected.get(k, 0)}
             for k in sorted(set(graph) | set(expected)) if graph.get(k, 0) != expected.get(k, 0)]
    total_g, total_e = sum(graph.values()), sum(expected.values())
    by_branch: dict[str, int] = {}
    for (b, _, _), n in graph.items():
        by_branch[b] = by_branch.get(b, 0) + n
    detail = f"grafo {total_g} · esperado {total_e} · por rama {dict(sorted(by_branch.items()))}"
    issues = [Issue("ERROR", "V1", d["rama"], d["activo"], None,
                    f"rol {d['rol']}: grafo {d['grafo']} · esperado {d['esperado']}") for d in diffs[:ISSUES_PER_CHECK]]
    if not expected:
        issues.append(Issue("ERROR", "V1", "graph", None, None, "los reportes de carga no traen conteos esperados"))
    passed = not diffs and bool(expected)
    return CheckResult("v1", "ERROR", passed, len(rows), plain(diffs[:SAMPLE_MAX] if diffs else rows[:SAMPLE_MAX]),
                       detail), issues


def _check_v2a(rows: list[dict], scope: ScopeConfig) -> tuple[CheckResult, list[Issue]]:
    graph = {r["activo"]: set(r["ramas"]) for r in rows}
    expected: dict[str, set[str]] = {}
    for bid, b in scope.branches.items():
        for t in b.tickers:
            expected.setdefault(t, set()).add(bid)
    diffs = [{"activo": t, "grafo": sorted(graph.get(t, set())), "esperado": sorted(expected.get(t, set()))}
             for t in sorted(set(graph) | set(expected)) if graph.get(t, set()) != expected.get(t, set())]
    n_assets, n_edges = len(graph), sum(len(v) for v in graph.values())
    n_branches = len({b for v in graph.values() for b in v})
    exp_branches = len({b for v in expected.values() for b in v})
    detail = (f"grafo {n_assets} Asset · {n_branches} Branch · {n_edges} IN_SCOPE · esperado {len(expected)} · "
              f"{exp_branches} · {sum(len(v) for v in expected.values())}")
    issues = [Issue("ERROR", "V2A", "graph", d["activo"], None, f"ramas grafo {d['grafo']} · toml {d['esperado']}")
              for d in diffs[:ISSUES_PER_CHECK]]
    return CheckResult("v2a", "ERROR", not diffs, len(rows), plain(diffs[:SAMPLE_MAX] or rows[:SAMPLE_MAX]),
                       detail), issues


def _check_s1(rows: list[dict], calendar: TradingCalendar) -> tuple[CheckResult, list[Issue]]:
    r = native(rows[0]) if rows else {}
    desde, hasta = r.get("desde"), r.get("hasta")
    problems: list[str] = []
    if desde is None or hasta is None:
        problems.append("no hay pronósticos: no se puede calcular el rango")
    else:
        n_days = (hasta - desde).days + 1
        try:
            n_trading = sum(d.is_trading_day for d in calendar.days_between(desde, hasta))
        except Exception as exc:  # noqa: BLE001 - CalendarError u otro: se reporta
            n_trading = None
            problems.append(f"calendario: {exc}")
        if r.get("primera") != desde or r.get("ultima") != hasta:
            problems.append(f"sesiones {r.get('primera')} → {r.get('ultima')} ≠ rango {desde} → {hasta}")
        if r.get("n_sesiones") != n_days:
            problems.append(f"{r.get('n_sesiones')} :Session ≠ {n_days} días de calendario")
        if n_trading is not None and r.get("n_habiles") != n_trading:
            problems.append(f"{r.get('n_habiles')} sesiones hábiles ≠ {n_trading} del calendario")
    detail = (f"{r.get('n_sesiones')} :Session ({r.get('n_habiles')} hábiles) · {desde} → {hasta}"
              + (f" · {'; '.join(problems)}" if problems else ""))
    issues = [Issue("ERROR", "S1", "graph", None, None, p) for p in problems]
    return CheckResult("s1", "ERROR", not problems, len(rows), plain(rows[:1]), detail), issues


def _check_v5(rows: list[dict], expected_gap: Mapping[str, int] | None) -> tuple[CheckResult, list[Issue]]:
    issues: list[Issue] = []
    gap = 0
    for r in rows:
        rama, activo, n, con = r["rama"], r["activo"], int(r["sin_benchmark"]), int(r["con_benchmark"])
        if rama == MARKOV_VOL:
            gap += n
            if con:
                issues.append(Issue("ERROR", "V5", rama, activo, None,
                                    f"{con} campeones evaluados con benchmark pero sin EVALUATED_AGAINST"))
        else:
            issues.append(Issue("ERROR", "V5", rama, activo, None, f"{n} campeones evaluados sin benchmark"))
    want = (expected_gap or {}).get(MARKOV_VOL)
    if want is not None and gap != want:
        issues.append(Issue("ERROR", "V5", MARKOV_VOL, None, None,
                            f"hueco de benchmark {gap} ≠ esperado {want} (evaluados con bench_vol nulo)"))
    issues = issues[:ISSUES_PER_CHECK]
    passed = not issues
    issues.append(Issue("INFO", "V5_MARKOV_VOL_GAP", MARKOV_VOL, None, None,
                        f"{gap} campeones evaluados sin vol. histórica comparable"
                        + (f" (esperado {want})" if want is not None else "")))
    detail = f"markov_vol {gap}" + (f" (esperado {want})" if want is not None else "") + \
             f" · otras ramas {sum(int(r['sin_benchmark']) for r in rows if r['rama'] != MARKOV_VOL)}"
    return CheckResult("v5", "ERROR", passed, len(rows), plain(rows[:SAMPLE_MAX]), detail), issues


def _check_v7(rows: list[dict], limit: int | None) -> tuple[CheckResult, list[Issue]]:
    """Diferencias de retorno entre fuentes: WARNING por fila (quedan todas en validation.json → issues)."""
    res, issues = _row_check("v7", rows, limit)
    for issue, row in zip(issues, rows):
        issue.ticker = str(row["clave"]).split("|")[0]
        issue.branch = "markov_vol|volatility"
    by_ticker = Counter(str(r["clave"]).split("|")[0] for r in rows)
    first = min((str(r["clave"]).split("|")[1] for r in rows), default=None)
    res.detail = "; ".join(x for x in (
        f"{len(rows)} AssetDay con |return_log_pct/100 − return_log_vol| > 5 pb en {len(by_ticker)} tickers "
        f"{dict(sorted(by_ticker.items()))} desde {first}: diferencias reales de fuente entre Markov y "
        "Volatilidad (no del grafo), a investigar por el equipo de datos" if rows else "", res.detail) if x)
    return res, issues


def _count_issues(reports: Sequence[GraphRunReport], code: str) -> int:
    return sum(1 for rep in reports for i in rep.issues if i.code == code)


def _check_r9(rows: list[dict], reports: Sequence[GraphRunReport]) -> tuple[CheckResult, list[Issue]]:
    res, issues = _row_check("r9", rows)
    want = _count_issues(reports, "REPORTED_MISMATCH")
    res.detail = f"{len(rows)} filas · reportes de carga {want}"
    if len(rows) != want:
        issues.append(Issue("WARNING", "R9", "graph", None, None, f"{len(rows)} filas ≠ {want} REPORTED_MISMATCH de la carga"))
    return res, issues


def _check_r10(rows: list[dict], reports: Sequence[GraphRunReport]) -> tuple[CheckResult, list[Issue]]:
    total = sum(int(r["n"]) for r in rows)
    want = _count_issues(reports, "REPORTED_MISSING")
    by_origin: dict[str, int] = {}
    for r in rows:
        by_origin[str(r["origen"])] = by_origin.get(str(r["origen"]), 0) + int(r["n"])
    issues = [Issue("INFO", "R10", r["rama"], r["activo"], None, f"{r['n']} sin fecha reportada ({r['origen']})")
              for r in rows[:ISSUES_PER_CHECK]]
    if total != want:
        issues.append(Issue("WARNING", "R10", "graph", None, None,
                            f"{total} pronósticos sin fecha reportada ≠ {want} REPORTED_MISSING de la carga"))
    return CheckResult("r10", "INFO", total == want, len(rows), plain(rows[:SAMPLE_MAX]),
                       f"{total} pronósticos {dict(sorted(by_origin.items()))} · reportes de carga {want}"), issues


# ═════════════════════════════════════════════════════════════════════════════
# run_validations
# ═════════════════════════════════════════════════════════════════════════════
def run_validations(driver, database: str, run_id: str, reports: Sequence[GraphRunReport],
                    calendar: TradingCalendar, scope: ScopeConfig, *,
                    expected_v5: Mapping[str, int] | None = None) -> CheckedIssues:
    """V1 (fail-fast) → V2a, V2b, S1, V3a–c, V4, V5 → V7, R8a, R8b, R9, R10.

    ``expected_v5``: hueco esperado por sub-rama (hoy solo ``markov_vol``, calculado por el orquestador desde
    ``a.vol``); sin él, V5 en markov_vol solo exige que la arista falte porque falta el benchmark.
    """
    out = CheckedIssues()

    def add(res: CheckResult, issues: list[Issue]) -> None:
        out.checks.append(res)
        out.extend(issues)
        log.info("%-4s %-7s %-7s filas=%d %s", res.id, res.severity,
                 "omitido" if res.passed is None else ("pasa" if res.passed else "FALLA"), res.n_rows, res.detail)

    def q(check_id: str) -> list[dict]:
        return read_query(driver, database, load_query(check_id))

    def rows_check(check_id: str) -> tuple[CheckResult, list[Issue]]:
        cypher = load_query(check_id)
        return _row_check(check_id, read_query(driver, database, cypher), _query_limit(cypher))

    v1 = _check_v1(q("v1"), reports)
    add(*v1)
    if v1[0].passed:
        add(*_check_v2a(q("v2a"), scope))
        add(*rows_check("v2b"))
        add(*_check_s1(q("s1"), calendar))
        for cid in ("v3a", "v3b", "v3c", "v4"):
            add(*rows_check(cid))
        add(*_check_v5(q("v5"), expected_v5))
    else:
        for cid in STRUCTURAL:
            add(CheckResult(cid, SEVERITY[cid], None, 0, [], "omitido: V1 falló (fail-fast)"), [])
    v7 = load_query("v7")
    add(*_check_v7(read_query(driver, database, v7), _query_limit(v7)))
    for cid in ("r8a", "r8b"):
        add(*rows_check(cid))
    add(*_check_r9(q("r9"), reports))
    add(*_check_r10(q("r10"), reports))
    log.info("Validaciones de %s: %d ERROR · %d WARNING · %d INFO", run_id, *(sum(i.severity == s for i in out)
                                                                            for s in ("ERROR", "WARNING", "INFO")))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Conciliación Q5 (plan §6)
# ═════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class KpiSpec:
    rama: str           # rama de Q5
    module: str         # clave en ``analyses`` y subcarpeta del HTML
    kpi: str            # indicador de Q5 (= columna del DataFrame)
    frame: str          # atributo del análisis con la columna
    html_file: str      # relativo a html_dir/<module>
    html_header: str    # encabezado de la columna (prefijo antes de un espacio)
    scale: float = 1.0  # valor mostrado = valor × scale ('+.1%' multiplica por 100)


KPI_SPECS: tuple[KpiSpec, ...] = (
    KpiSpec("ml", "ml", "MAPE_%", "champion", "reportes_por_activo/index.html", "MAPE"),
    KpiSpec("ml", "ml", "skill_vs_RW", "champion", "reportes_por_activo/index.html", "Skill vs RW", 100.0),
    KpiSpec("markov_vol", "markov", "calibración_r2/σ2", "vol_summary", "reportes_por_activo/index.html", "r²/σ²"),
    KpiSpec("markov_vol", "markov", "excedencias_1.96σ_%", "vol_summary", "reportes_por_activo/index.html",
            "Excedencias"),
    KpiSpec("markov_regime", "markov", "exactitud_%", "price_summary", "reportes_por_activo/index.html",
            "Exactitud régimen precio"),
    KpiSpec("volatility", "volatility", "MAE_pp", "summary", "index.html", "MAE"),
    KpiSpec("volatility", "volatility", "ME_pp", "summary", "index.html", "Sesgo (ME)"),
    KpiSpec("volatility", "volatility", "calibración_RV/σ2", "summary", "index.html", "RV/σ²"),
    KpiSpec("volatility", "volatility", "excedencias_%", "summary", "index.html", "Excedencias"),
)
N_SOURCE = {"ml": ("champion", "n"), "markov_vol": ("vol_summary", "n_evaluadas"),
            "markov_regime": ("price_summary", "n_válidas"), "volatility": ("by_horizon", "n_evaluables")}
EMPTY_CELLS = {"", "—", "-", "n/d"}
_NUMBER = re.compile(r"[-+]?\d+(?:\.(\d+))?")


class _TableParser(HTMLParser):
    """Tablas de un HTML como listas de filas de texto (stdlib ``html.parser``)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._table is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_tables(path: str | Path) -> list[list[list[str]]]:
    parser = _TableParser()
    parser.feed(Path(path).read_text(encoding="utf-8"))
    parser.close()
    return parser.tables


def _header_matches(text: str, key: str) -> bool:
    return text == key or text.startswith(key + " ")


def html_column(tables: list[list[list[str]]], header: str) -> dict[str, str] | None:
    """{activo: texto de la celda} de la primera tabla con columnas 'Activo' y ``header``."""
    for table in tables:
        if not table:
            continue
        head = table[0]
        if "Activo" not in head:
            continue
        idx = next((i for i, h in enumerate(head) if _header_matches(h, header)), None)
        if idx is None:
            continue
        i_tk = head.index("Activo")
        return {row[i_tk]: row[idx] for row in table[1:] if len(row) > max(idx, i_tk)}
    return None


def parse_display(text: str | None) -> tuple[float | None, int]:
    """'12.34%' → (12.34, 2) · '+1.2 pp' → (1.2, 1) · '—' → (None, 0)."""
    if text is None or text.strip() in EMPTY_CELLS:
        return None, 0
    m = _NUMBER.search(text.replace("−", "-"))
    if not m:
        raise ValueError(f"valor no numérico en el HTML: {text!r}")
    return float(m.group(0)), len(m.group(1) or "")


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _html_ok(graph: float | None, shown: float | None, decimals: int, scale: float) -> bool:
    if graph is None or shown is None:
        return graph is None and shown is None
    return abs(graph * scale - shown) <= 0.5 * 10 ** (-decimals) + 1e-9


def _frame_value(analysis: Any, frame: str, col: str, key: Any) -> Any:
    df = getattr(analysis, frame)
    if key not in df.index or col not in df.columns:
        return None
    return df.loc[key, col]


def reconcile_kpis(driver, database: str, run_id: str, analyses: Mapping[str, Any], html_dir: str | Path,
                   scope: ScopeConfig, vol_horizon: int = 5) -> CheckedIssues:
    """V6/Q5: grafo vs DataFrame (tolerancia relativa 1e-9) y grafo vs index.html (media unidad del último decimal).

    ``analyses``: {'ml': MLAnalysis, 'markov': MarkovAnalysis, 'volatility': VolatilityAnalysis}.
    ``html_dir``: carpeta con ``<module>/...`` escrita por cada ``export_reports()`` en esta corrida.
    Solo tickers en alcance (BTC-USD queda fuera).
    """
    html_dir = Path(html_dir)
    out = CheckedIssues()
    q5 = read_query(driver, database, load_query("q5"), h=int(vol_horizon))
    graph = {(r["rama"], r["activo"], r["indicador"]): (_num(r["valor"]), int(r["n"])) for r in q5}
    graph_n = {(r["rama"], r["activo"]): int(r["n"]) for r in q5}

    df_diffs: list[dict] = []
    html_diffs: list[dict] = []
    n_compared = 0
    tables_cache: dict[Path, list | None] = {}
    vol = analyses.get("volatility")
    if vol is not None and getattr(vol, "horizon", vol_horizon) != vol_horizon:
        out.append(Issue("ERROR", "Q5_HORIZON", "volatility", None, None,
                         f"el análisis usa horizon={vol.horizon} y la conciliación {vol_horizon}"))

    for spec in KPI_SPECS:
        analysis = analyses.get(spec.module)
        if analysis is None:
            out.append(Issue("ERROR", "Q5_NO_ANALYSIS", spec.rama, None, None, f"falta el análisis '{spec.module}'"))
            continue
        path = html_dir / spec.module / spec.html_file
        if path not in tables_cache:
            tables_cache[path] = html_tables(path) if path.is_file() else None
            if tables_cache[path] is None:
                out.append(Issue("ERROR", "Q5_HTML_MISSING", spec.rama, None, None, f"no existe {path}"))
        tables = tables_cache[path]
        column = html_column(tables, spec.html_header) if tables is not None else None
        if tables is not None and column is None:
            out.append(Issue("ERROR", "Q5_HTML_COLUMN", spec.rama, None, None,
                             f"{path.name}: no hay columna '{spec.html_header}'"))

        for tk in scope.tickers_for(spec.rama):
            n_compared += 1
            g_val, g_n = graph.get((spec.rama, tk, spec.kpi), (None, None))
            d_val = _num(_frame_value(analysis, spec.frame, spec.kpi, tk))
            frame_n, col_n = N_SOURCE[spec.rama]
            n_key = (tk, vol_horizon) if spec.rama == "volatility" else tk
            d_n = int(_num(_frame_value(analysis, frame_n, col_n, n_key)) or 0)
            text = column.get(tk) if column is not None else None
            try:
                h_val, decimals = parse_display(text)
                parse_error = None
            except ValueError as exc:
                h_val, decimals, parse_error = None, 0, str(exc)
            row = {"rama": spec.rama, "activo": tk, "indicador": spec.kpi, "grafo": g_val, "dataframe": d_val,
                   "html": text, "n_grafo": g_n or 0, "n_dataframe": d_n}
            detail = (f"{spec.rama} · {tk} · {spec.kpi}: grafo={g_val!r} · DataFrame={d_val!r} · HTML={text!r} · "
                      f"n grafo={g_n or 0} / DataFrame={d_n}")
            if not _same(g_val, d_val):
                df_diffs.append(row)
            html_bad = column is not None and (parse_error is not None or tk not in column
                                               or not _html_ok(g_val, h_val, decimals, spec.scale))
            if html_bad:
                html_diffs.append(row)
            if not _same(g_val, d_val) or html_bad:
                out.append(Issue("ERROR", "Q5_MISMATCH", spec.rama, tk, None,
                                 detail + (f" · {parse_error}" if parse_error else "")))

    # n por (rama, activo): una vez por par
    n_diffs: list[dict] = []
    for rama, (frame_n, col_n) in N_SOURCE.items():
        module = "markov" if rama.startswith("markov") else rama
        analysis = analyses.get(module)
        if analysis is None:
            continue
        for tk in scope.tickers_for(rama):
            n_key = (tk, vol_horizon) if rama == "volatility" else tk
            d_n = int(_num(_frame_value(analysis, frame_n, col_n, n_key)) or 0)
            g_n = graph_n.get((rama, tk), 0)
            if g_n != d_n:
                n_diffs.append({"rama": rama, "activo": tk, "n_grafo": g_n, "n_dataframe": d_n})
                out.append(Issue("ERROR", "Q5_N_MISMATCH", rama, tk, None, f"{rama} · {tk}: n grafo={g_n} · "
                                                                             f"DataFrame ({frame_n}.{col_n})={d_n}"))

    out.checks.append(CheckResult("q5_dataframe", "ERROR", not df_diffs and not n_diffs, len(df_diffs) + len(n_diffs),
                                  plain((df_diffs + n_diffs)[:SAMPLE_MAX]),
                                  f"{n_compared} valores y {sum(len(scope.tickers_for(r)) for r in N_SOURCE)} n "
                                  f"comparados · {len(q5)} filas de Q5"))
    html_struct = [i for i in out if i.code in ("Q5_HTML_MISSING", "Q5_HTML_COLUMN")]
    out.checks.append(CheckResult("q5_html", "ERROR", not html_diffs and not html_struct,
                                  len(html_diffs) + len(html_struct), plain(html_diffs[:SAMPLE_MAX]),
                                  f"{n_compared} celdas comparadas contra {html_dir}"))
    for res in out.checks:
        log.info("%-12s %-7s %-5s discrepancias=%d %s", res.id, res.severity, "pasa" if res.passed else "FALLA",
                 res.n_rows, res.detail)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# validation.json (plan §5.2)
# ═════════════════════════════════════════════════════════════════════════════
def _issue_dict(issue: Issue, source: str) -> dict:
    d = plain(asdict(issue))
    d["source"] = source
    return d


def report_json(run_id: str, status: str, reports: Sequence[GraphRunReport], validation_issues: Sequence[Issue],
                reconcile_issues: Sequence[Issue], out_path: str | Path) -> Path:
    """Escribe ``{run_id, status, checks, issues, generated_at}`` (+ ``branches``: resumen de cada carga)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checks = [plain(asdict(c)) for c in (getattr(validation_issues, "checks", []) + getattr(reconcile_issues, "checks", []))]
    issues = ([_issue_dict(i, f"load:{rep.branch}") for rep in reports for i in rep.issues]
              + [_issue_dict(i, "validation") for i in validation_issues]
              + [_issue_dict(i, "reconcile") for i in reconcile_issues])
    branches = [{"branch": rep.branch, "ok": rep.ok, "rows_source": rep.rows_source,
                 "rows_excluded": rep.rows_excluded, "forecasts_written": rep.forecasts_written,
                 "edges_evaluated_against": rep.edges_evaluated_against, "assetdays_merged": rep.assetdays_merged,
                 "data_as_of": plain(rep.data_as_of), "errors": rep.count("ERROR"), "warnings": rep.count("WARNING"),
                 "duration_s": round(rep.duration_s, 2)} for rep in reports]
    doc = {"run_id": run_id, "status": status, "checks": checks, "issues": issues, "branches": branches,
           "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
