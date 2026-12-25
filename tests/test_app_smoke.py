"""Smoke tests de la app del analista (``app/analista.py``).

* Lógica pura (``src/analista_vista.py`` y ``src/analista_graficos.py``) contra los activos-día reales del JSON
  de demo (``data/demo/analista_demo.json``, exportado del grafo): no necesita Neo4j ni PostgreSQL.
* La app entera con ``streamlit.testing.v1.AppTest`` en modo demo, y sin Neo4j (debe mostrar un error, no romper).
* Lectura real: solo si existe ``TEST_NEO4J_URI`` (+ ``TEST_NEO4J_USER``/``TEST_NEO4J_PASSWORD``). Estos tests
  SOLO LEEN (modo de acceso READ); no borran ni escriben nada.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import analista_graficos as graf  # noqa: E402
from src import analista_vista as vista  # noqa: E402
from src.analista_datos import (CASOS_DEMO, ConfigError, FuenteDemo, FuenteNeo4j, Neo4jSettings,  # noqa: E402
                                neo4j_settings)

APP = ROOT / "app" / "analista.py"


@pytest.fixture(scope="module")
def demo() -> FuenteDemo:
    return FuenteDemo()


def _dia(demo: FuenteDemo, ticker: str, fecha: str) -> dict:
    dia = demo.activo_dia(ticker, fecha)
    assert dia is not None, f"{ticker} {fecha} no está en el JSON de demo"
    return dia


def _ver(dia: dict) -> dict[str, vista.Veredicto]:
    return {v.rama: v for v in vista.veredictos(dia)}


def _titulos(dia: dict, severidad: str | None = None) -> list[str]:
    return [a.titulo for a in vista.alertas(dia) if severidad is None or a.severidad == severidad]


# ═════════════════════════════════════════════════════════════════════════════
# Datos de demo
# ═════════════════════════════════════════════════════════════════════════════
def test_demo_trae_todos_los_casos(demo):
    for ticker, fecha in CASOS_DEMO:
        assert demo.activo_dia(ticker, fecha) is not None
        assert fecha in [f["date"] for f in demo.fechas(ticker)]
    assert demo.ultimo_run()["status"] == "PUBLISHED"
    assert "report_path" not in demo.ultimo_run()          # ruta local de quien exportó: no se versiona


# ═════════════════════════════════════════════════════════════════════════════
# Casos del smoke test pedido
# ═════════════════════════════════════════════════════════════════════════════
def test_aapl_2026_12_10(demo):
    dia = _dia(demo, "AAPL", "2026-12-10")
    campeones = vista.pronosticos(dia, rol="champion")
    assert len(campeones) == 7
    assert sorted(r["f"]["horizon_sessions"] for r in campeones if r["f"]["branch"] == "volatility") == [1, 5, 10, 20]
    assert vista.ramas_presentes(dia) == list(vista.RAMAS)
    assert round(vista.retorno_ref_pct(dia), 2) == -3.13
    assert vista.jornada(vista.retorno_ref_pct(dia)) == "fuerte"

    ml = vista.campeon(dia, "ml")
    assert round(ml["f"]["loss"], 2) == 3.35 and ml["edge"]["outcome"] == "LOSS" and ml["f"]["exceeded"] is True
    assert vista.campeon(dia, "markov_vol")["f"]["exceeded"] is True
    vol1 = vista.campeon(dia, "volatility", 1)
    assert vol1["f"]["exceeded"] is True and vol1["edge"]["outcome"] == "WIN"

    ver = _ver(dia)
    assert ver["ml"].estado == ver["markov_vol"].estado == ver["volatility"].estado == vista.PROBLEMA
    assert ver["markov_regime"].estado == vista.OK
    assert "APE 3.35 %" in ver["ml"].lineas and "vs random walk: LOSS" in ver["ml"].lineas

    errores = _titulos(dia, "error")
    assert any(t.startswith("ML:") for t in errores)
    assert any(t.startswith("Markov vol.") for t in errores)
    assert any(t.startswith("Volatilidad h=1") for t in errores)
    assert "ML: pierde contra random walk" in _titulos(dia, "warning")
    sev = [a.severidad for a in vista.alertas(dia)]
    assert sev == sorted(sev, key=vista.ORDEN_SEVERIDAD.get)          # priorizadas

    md = vista.resumen_markdown(dia)
    for esperado in ("APE **3.35 %**", "**LOSS**", "**fuera de banda**", "Jornada **fuerte**",
                     "#### Markov régimen de precio", "coincide con el régimen actual", "h=20", "**pendiente**",
                     "Consistentes"):
        assert esperado in md, esperado


def test_googl_2026_12_23(demo):
    dia = _dia(demo, "GOOGL", "2026-12-23")
    assert vista.jornada(vista.retorno_ref_pct(dia)) == "calma"
    ver = _ver(dia)
    assert ver["ml"].etiqueta == "Dentro de banda" and ver["ml"].estado == vista.ATENCION   # dentro, pero LOSS
    assert ver["markov_vol"].estado == ver["markov_regime"].estado == ver["volatility"].estado == vista.OK
    assert not _titulos(dia, "error")
    md = vista.resumen_markdown(dia)
    assert "h=5: σ 39.08 % — **pendiente**, vence 2026-12-30" in md
    pend = [a for a in vista.alertas(dia) if a.titulo == "Volatilidad: horizontes pendientes"]
    assert pend and "h=10 vence 2027-01-07" in pend[0].detalle


# ═════════════════════════════════════════════════════════════════════════════
# Casos borde
# ═════════════════════════════════════════════════════════════════════════════
def test_campeon_baseline_bap(demo):
    dia = _dia(demo, "BAP", "2026-12-23")
    assert vista.campeon(dia, "ml")["edge"]["outcome_reason"] == "BASELINE_MODEL"
    assert "ML: el campeón es un modelo baseline" in _titulos(dia, "info")
    assert "modelo baseline" in vista.resumen_markdown(dia)
    assert "baseline" in " ".join(_ver(dia)["ml"].lineas)


def test_rama_fuera_de_alcance_amzn(demo):
    dia = _dia(demo, "AMZN", "2026-12-23")
    ver = _ver(dia)
    assert ver["ml"].estado == ver["markov_regime"].estado == vista.SIN_DATO
    assert "no está en el alcance" in ver["ml"].lineas[0]
    md = vista.resumen_markdown(dia)
    assert md.count("**Sin cobertura**") == 2
    assert graf.fig_ml(dia) is None
    reg = graf.fig_regimen(dia)                       # sin régimen de precio: cae a LOW_VOL/HIGH_VOL
    assert reg is not None and "LOW_VOL" in " ".join(map(str, reg.data[0].x))


def test_solo_volatilidad_avgo(demo):
    dia = _dia(demo, "AVGO", "2026-12-23")
    assert [v.estado for v in vista.veredictos(dia)].count(vista.SIN_DATO) == 3
    fig = graf.fig_retorno_vs_bandas(dia)
    assert fig is not None and len({tuple(t.y) for t in fig.data if t.mode == "lines"}) == 1
    assert graf.fig_regimen(dia) is None


def test_reported_mismatch(demo):
    dia = _dia(demo, "GOOGL", "2026-10-14")
    assert "Régimen: REPORTED_MISMATCH" in _titulos(dia, "warning")
    assert "`REPORTED_MISMATCH`" in vista.resumen_markdown(dia)


def test_v7_retornos_distintos(demo):
    dia = _dia(demo, "GOOGL", "2026-11-03")
    assert vista.diferencia_v7(dia) > vista.V7_UMBRAL
    assert "V7: los retornos de Markov y Volatilidad difieren" in _titulos(dia, "warning")
    assert "Difieren" in vista.resumen_markdown(dia)


def test_not_comparable_y_rama_antes_de_su_inicio(demo):
    dia = _dia(demo, "AAPL", "2026-09-21")
    assert "Markov vol.: sin benchmark comparable (NOT_COMPARABLE)" in _titulos(dia, "info")
    assert "NOT_COMPARABLE" in " ".join(_ver(dia)["markov_vol"].lineas)
    assert "anterior al inicio de la rama" in vista.motivo_sin_cobertura(dia, "ml")


def test_destino_futuro_todo_pendiente(demo):
    dia = _dia(demo, "AAPL", "2026-12-28")
    assert {v.estado for v in vista.veredictos(dia)} == {vista.PENDIENTE}
    assert not _titulos(dia, "error") and not _titulos(dia, "warning")
    assert graf.fig_volatilidad(dia) is not None


def test_activo_dia_vacio_no_rompe():
    dia = {"ticker": "XYZ", "fecha": "2026-01-02", "day": {}, "alcance": [], "forecasts": []}
    assert {v.estado for v in vista.veredictos(dia)} == {vista.SIN_DATO}
    assert vista.alertas(dia) == []
    assert vista.resumen_markdown(dia).count("**Sin cobertura**") == 4
    assert vista.tabla_detalle(dia) == []
    for fn in (graf.fig_ml, graf.fig_retorno_vs_bandas, graf.fig_volatilidad, graf.fig_regimen):
        assert fn(dia) is None


# ═════════════════════════════════════════════════════════════════════════════
# Formato, tabla y fechas
# ═════════════════════════════════════════════════════════════════════════════
def test_nulos_se_muestran_como_guion():
    assert vista.num(None) == vista.usd(None) == vista.pct(None) == vista.pct_dec(None) == "—"
    assert vista.pct_dec(0.2346) == "23.46 %" and vista.usd(-11.4523, signo=True) == "-11.45 USD"


def test_tabla_detalle(demo):
    dia = _dia(demo, "AAPL", "2026-12-10")
    filas = vista.tabla_detalle(dia)
    assert list(filas[0]) == list(vista.COLUMNAS_TABLA)
    assert [f["Rama"] for f in filas][:2] == ["ML", "ML"] and filas[-1]["Rama"] == "Volatilidad"
    assert all(f["Rol"] != "retador" for f in filas)
    con_retadores = vista.tabla_detalle(dia, incluir_retadores=True)
    assert len(con_retadores) > len(filas) and any(f["Rol"] == "retador" for f in con_retadores)
    ml = next(f for f in filas if f["Rama"] == "ML" and f["Rol"] == "campeón")
    assert ml["vs Benchmark"] == "LOSS" and ml["Excedencia"] == "Sí" and ml["Motivo"] == "—"


def test_seleccion_de_fechas(demo):
    fechas = demo.fechas("AAPL")
    assert vista.fecha_por_defecto(fechas) == "2026-12-10"      # 12-28 no tiene nada evaluado
    assert vista.fechas_cercanas(fechas, "2026-11-26")[0] == "2026-12-10"
    assert vista.etiqueta_fecha(fechas[0]).startswith("2026-12-28 (lun) · pendiente")


# ═════════════════════════════════════════════════════════════════════════════
# Configuración de Neo4j (sin conectarse)
# ═════════════════════════════════════════════════════════════════════════════
def test_neo4j_settings_orden_y_secretos(tmp_path, monkeypatch):
    for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        monkeypatch.delenv(k, raising=False)
    archivo = tmp_path / "x.env"
    archivo.write_text("NEO4J_URI=bolt://archivo:7687\nNEO4J_USER=u\nNEO4J_PASSWORD=secreto-archivo\n", encoding="utf-8")
    monkeypatch.setenv("NEO4J_URI", "bolt://entorno:7687")
    monkeypatch.setenv("NEO4J_USER", "u2")
    monkeypatch.setenv("NEO4J_PASSWORD", "secreto-entorno")
    assert neo4j_settings(archivo).uri == "bolt://archivo:7687"          # --env-file gana
    s = neo4j_settings()
    assert s.uri == "bolt://entorno:7687" and s.database == "neo4j"     # si no, el entorno
    assert "secreto" not in repr(s)
    monkeypatch.delenv("NEO4J_PASSWORD")
    with pytest.raises(ConfigError, match="NEO4J_PASSWORD"):
        neo4j_settings()
    with pytest.raises(ConfigError, match="no existe"):
        neo4j_settings(tmp_path / "no-existe.env")


# ═════════════════════════════════════════════════════════════════════════════
# App completa (AppTest, sin navegador)
# ═════════════════════════════════════════════════════════════════════════════
def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=60)


def test_app_modo_demo():
    at = _app()
    at.session_state["fuente"] = "Demo sin conexión"
    at.run()
    assert not at.exception
    assert at.title[0].value == "AAPL · 2026-12-10"
    metricas = {m.label: m.value for m in at.metric}
    assert metricas["Log-retorno (Markov)"] == "-3.13 %" and metricas["Campeones evaluados"] == "6 de 7"
    assert len(at.error) >= 3                                   # las tres excedencias
    assert len(at.get("plotly_chart")) == 4

    at.selectbox(key="activo").select("AMZN").run()
    assert not at.exception
    assert at.title[0].value == "AMZN · 2026-12-23"
    assert any("Sin cobertura" in c.value for c in at.caption)  # el gráfico de ML se reemplaza por el motivo

    at.selectbox(key="activo").select("GOOGL").run()
    at.selectbox(key="fecha").select("2026-11-03").run()
    assert not at.exception
    assert at.title[0].value == "GOOGL · 2026-11-03"
    assert any("V7" in w.proto.title for w in at.warning)


def test_app_sin_neo4j_muestra_error_y_no_rompe(monkeypatch):
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")      # puerto cerrado: conexión rechazada
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "no-importa")
    at = _app()
    at.session_state["fuente"] = "Neo4j"
    at.run()
    assert not at.exception
    assert at.error and "Neo4j no responde" in at.error[0].proto.title
    assert "no-importa" not in str(at.error[0].value)


# ═════════════════════════════════════════════════════════════════════════════
# Lectura real (opcional): solo con TEST_NEO4J_URI. SOLO LEE.
# ═════════════════════════════════════════════════════════════════════════════
@pytest.fixture(scope="module")
def fuente_real():
    uri = os.environ.get("TEST_NEO4J_URI")
    if not uri:
        pytest.skip("TEST_NEO4J_URI no definido: se omite la lectura real del grafo")
    fuente = FuenteNeo4j(Neo4jSettings(uri, os.environ.get("TEST_NEO4J_USER", "neo4j"),
                                       os.environ.get("TEST_NEO4J_PASSWORD", ""),
                                       os.environ.get("TEST_NEO4J_DATABASE", "neo4j"), "tests"))
    yield fuente
    fuente.close()


def test_consultas_reales(fuente_real):
    activos = fuente_real.activos()
    if not activos:
        pytest.skip("la base de TEST_NEO4J_URI no tiene un grafo cargado")
    ticker = activos[0]["ticker"]
    fechas = fuente_real.fechas(ticker)
    assert fechas and all({"date", "n_campeones", "n_evaluados", "ramas"} <= set(f) for f in fechas)
    dia = fuente_real.activo_dia(ticker, vista.fecha_por_defecto(fechas))
    assert dia is not None and dia["day"]["ticker"] == ticker and dia["forecasts"]
    assert vista.resumen_markdown(dia) and vista.tabla_detalle(dia)
    assert fuente_real.activo_dia(ticker, "1999-01-01") is None
    assert fuente_real.activo_dia(ticker, "no-es-fecha") is None
