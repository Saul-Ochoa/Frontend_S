"""App del analista: resumen de un activo-día sobre el grafo de Frontend_S (solo lectura).

Correr desde la raíz del repo:

    streamlit run app/analista.py
    streamlit run app/analista.py -- --env-file .env.neo4j     # otro archivo de credenciales
    streamlit run app/analista.py -- --demo                    # sin Neo4j, con data/demo/analista_demo.json

La lógica está en ``src/analista_vista.py`` (texto, semáforos, alertas, tabla), ``src/analista_graficos.py``
(Plotly) y ``src/analista_datos.py`` (consultas Cypher de solo lectura). Este archivo solo arma la pantalla.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import analista_graficos as graf  # noqa: E402
from src import analista_vista as vista  # noqa: E402
from src.analista_datos import (DEMO_FILE_DEFAULT, ConfigError, FuenteDemo, FuenteNeo4j,  # noqa: E402
                                neo4j_settings)

st.set_page_config(page_title="Frontend_S · Activo-día", page_icon=":material/hub:", layout="wide")

FUENTE_NEO4J, FUENTE_DEMO = "Neo4j", "Demo sin conexión"
COLOR = {vista.OK: "green", vista.ATENCION: "orange", vista.PROBLEMA: "red", vista.SIN_DATO: "gray",
         vista.PENDIENTE: "blue"}
ICONO = {vista.OK: ":material/check_circle:", vista.ATENCION: ":material/warning:",
         vista.PROBLEMA: ":material/error:", vista.SIN_DATO: ":material/remove_circle:",
         vista.PENDIENTE: ":material/schedule:"}
ICONO_RAMA = {"ml": ":material/smart_toy:", "markov_vol": ":material/ssid_chart:",
              "markov_regime": ":material/swap_vert:", "volatility": ":material/show_chart:"}


def _args() -> argparse.Namespace:
    """Argumentos después de ``--`` en ``streamlit run``. Los desconocidos (p. ej. de pytest) se ignoran."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--demo", action="store_true")
    return p.parse_known_args(sys.argv[1:])[0]


ARGS = _args()


# ═════════════════════════════════════════════════════════════════════════════
# Datos (cacheados: el driver una vez por proceso; las consultas 10 minutos)
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Conectando a Neo4j…")
def fuente_neo4j(env_file: str | None) -> FuenteNeo4j:
    return FuenteNeo4j(neo4j_settings(Path(env_file) if env_file else None))


@st.cache_resource(show_spinner=False)
def fuente_demo() -> FuenteDemo:
    return FuenteDemo(DEMO_FILE_DEFAULT)


@st.cache_data(ttl="10m", show_spinner=False)
def cargar_run(_fuente, clave: str) -> dict | None:
    return _fuente.ultimo_run()


@st.cache_data(ttl="10m", show_spinner=False)
def cargar_activos(_fuente, clave: str) -> list[dict]:
    return _fuente.activos()


@st.cache_data(ttl="10m", show_spinner=False)
def cargar_fechas(_fuente, clave: str, ticker: str) -> list[dict]:
    return _fuente.fechas(ticker)


@st.cache_data(ttl="10m", show_spinner="Consultando el grafo…")
def cargar_dia(_fuente, clave: str, ticker: str, fecha: str) -> dict | None:
    return _fuente.activo_dia(ticker, fecha)


def recargar() -> None:
    """Después de un ``build_graph.py`` nuevo: vacía los cachés y reconecta."""
    st.cache_data.clear()
    st.cache_resource.clear()


def al_cambiar_activo() -> None:
    # la fecha elegida puede no existir para el activo nuevo: que se elija la de por defecto
    st.session_state.pop("fecha", None)


# ═════════════════════════════════════════════════════════════════════════════
# Barra lateral: fuente, selección y contexto de la corrida
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Activo-día", anchor=False)
    modo = st.segmented_control("Fuente de datos", [FUENTE_NEO4J, FUENTE_DEMO], key="fuente", required=True,
                                default=FUENTE_DEMO if ARGS.demo else FUENTE_NEO4J,
                                help="Demo: unos pocos activos-día exportados del grafo, para mirar la app sin Neo4j.")

if modo == FUENTE_DEMO:
    fuente, clave = fuente_demo(), "demo"
else:
    env_file = str(ARGS.env_file) if ARGS.env_file else None
    try:
        fuente = fuente_neo4j(env_file)
    except ConfigError as exc:
        st.error(f"{exc}", title="Falta configurar Neo4j", icon=":material/settings:")
        st.info("Mientras tanto podés elegir **Demo sin conexión** en la barra lateral.")
        st.stop()
    except Exception as exc:  # noqa: BLE001 - se muestra un mensaje, nunca la traza ni credenciales
        st.error(f"No se pudo conectar ({type(exc).__name__}). Revisá que Neo4j esté levantado "
                 "(`docker start neo4j-grafo`) y que `.env.neo4j` tenga la URI y la contraseña correctas.",
                 title="Neo4j no responde", icon=":material/cloud_off:")
        st.button("Reintentar", icon=":material/refresh:", on_click=recargar)
        st.info("Mientras tanto podés elegir **Demo sin conexión** en la barra lateral.")
        st.stop()
    clave = fuente.descripcion

try:
    activos = cargar_activos(fuente, clave)
    run = cargar_run(fuente, clave)
except Exception as exc:  # noqa: BLE001
    st.error(f"Falló la consulta al grafo ({type(exc).__name__}).", title="Error de lectura",
             icon=":material/error:")
    st.button("Reintentar", icon=":material/refresh:", on_click=recargar)
    st.stop()

if not activos:
    st.warning("El grafo no tiene activos: corré `python scripts/build_graph.py --env-file .env.neo4j` "
               "(ver docs/README_grafo.md).", title="Grafo vacío", icon=":material/inbox:")
    st.stop()

tickers = [a["ticker"] for a in activos]
with st.sidebar:
    ticker = st.selectbox("Activo", tickers, key="activo", bind="query-params", on_change=al_cambiar_activo)
    fechas = cargar_fechas(fuente, clave, ticker)
    opciones = [f["date"] for f in fechas]
    info_fecha = {f["date"]: f for f in fechas}
    defecto = vista.fecha_por_defecto(fechas)
    # Fecha pedida por URL (?fecha=...): si no existe para este activo, Streamlit la descarta en silencio,
    # así que se lee antes de crear el widget para poder avisarlo.
    pedida = st.query_params.get("fecha")
    # Sin format_func a propósito: con bind, la URL guarda la etiqueta visible; así queda ?fecha=YYYY-MM-DD,
    # un link estable aunque cambie cuántos campeones están evaluados.
    fecha = st.selectbox("Fecha destino", opciones, index=opciones.index(defecto) if defecto in opciones else None,
                         key="fecha", bind="query-params", placeholder="Sin fechas para este activo",
                         help="Solo aparecen sesiones hábiles con algún pronóstico. Por defecto, la más reciente "
                              "con algo evaluado.")
    if fecha in info_fecha:
        st.caption(vista.etiqueta_fecha(info_fecha[fecha]))
    st.button("Recargar datos", icon=":material/refresh:", on_click=recargar, width="stretch",
              help="Usalo después de correr build_graph.py.")

    st.divider()
    st.subheader("Corrida del grafo", anchor=False)
    if run:
        estado = run.get("status") or "—"
        st.badge(estado, color="green" if estado == "PUBLISHED" else "red",
                 icon=":material/verified:" if estado == "PUBLISHED" else ":material/error:")
        st.caption(f"`{run.get('run_id', '—')}` · terminó {str(run.get('finished_at') or '—')[:16].replace('T', ' ')} UTC")
        st.table(pd.DataFrame({"Rama": [vista.NOMBRE_CORTO[r] for r in vista.RAMAS],
                               "Datos hasta": [run.get(f"data_as_of_{r}") or "—" for r in vista.RAMAS]}),
                 hide_index=True, alt="Fecha del último dato de cada rama en la corrida")
    else:
        st.caption("No hay nodo :Run en el grafo.")
    st.caption(fuente.descripcion)

if run and run.get("status") != "PUBLISHED":
    st.warning(f"La última corrida del grafo terminó **{run.get('status')}**: los datos pueden estar incompletos. "
               "Revisá su validation.json antes de sacar conclusiones.", title="Corrida no publicada",
               icon=":material/report:")

if fecha is None:
    st.info(f"{ticker} no tiene fechas destino en el grafo.", icon=":material/event_busy:")
    st.stop()

if pedida and pedida not in info_fecha:
    cerca = ", ".join(vista.fechas_cercanas(fechas, pedida)) or "—"
    st.info(f"{ticker} no tiene datos para {pedida} (feriado, fin de semana o fuera de rango): se muestra {fecha}. "
            f"Fechas disponibles cercanas: {cerca}.", title="Fecha no disponible", icon=":material/event_busy:")

dia = cargar_dia(fuente, clave, ticker, fecha)
if dia is None:
    cerca = ", ".join(vista.fechas_cercanas(fechas, fecha)) or "—"
    st.warning(f"No hay datos de {ticker} para {fecha} (feriado, fin de semana o fuera de rango). "
               f"Fechas disponibles cercanas: {cerca}.", title="Activo-día sin datos", icon=":material/event_busy:")
    st.stop()

# ═════════════════════════════════════════════════════════════════════════════
# Encabezado: KPIs y semáforo por rama
# ═════════════════════════════════════════════════════════════════════════════
d = dia["day"]
r_pct = vista.retorno_ref_pct(dia)
tipo = vista.jornada(r_pct)
st.title(f"{ticker} · {fecha}", anchor=False)
st.caption("Destino canónico (sesión hábil NYSE). " + (f"Jornada **{tipo}**." if tipo else "Sin retorno realizado todavía."))

n_camp = len(vista.pronosticos(dia, rol="champion"))
n_eval = sum(1 for r in vista.pronosticos(dia, rol="champion") if r["f"].get("is_evaluated"))
with st.container(horizontal=True):
    st.metric("Cierre real", vista.usd(d.get("close")), border=True,
              help="Cierre de la rama ML. 'reconstruido' = sin evaluación oficial (cierre que usó el pronóstico "
                   f"siguiente). Fuente: {d.get('close_source') or '—'}.")
    st.metric("Log-retorno (Markov)", vista.pct(d.get("return_log_pct"), signo=True), border=True,
              help="return_log_pct: log-retorno en % (fuente Markov).")
    st.metric("Log-retorno (Volatilidad)", vista.num(d.get("return_log_vol"), 5), border=True,
              help="return_log_vol: log-retorno en decimal (fuente Volatilidad).")
    st.metric("Campeones evaluados", f"{n_eval} de {n_camp}", border=True,
              help="Campeones con destino este día: ML, Markov vol., régimen y Volatilidad h=1/5/10/20.")

cols = st.columns(len(vista.RAMAS))
for col, ver in zip(cols, vista.veredictos(dia)):
    with col.card(vista.NOMBRE_CORTO[ver.rama], icon=ICONO_RAMA[ver.rama]):
        st.badge(ver.etiqueta, color=COLOR[ver.estado], icon=ICONO[ver.estado])
        st.markdown("  \n".join(ver.lineas))

# ═════════════════════════════════════════════════════════════════════════════
# Resumen en texto + alertas
# ═════════════════════════════════════════════════════════════════════════════
izq, der = st.columns([3, 2], gap="medium")
with izq.card("Resumen", icon=":material/description:", caption="Generado del grafo, sin edición manual"):
    st.markdown(vista.resumen_markdown(dia))

with der.card("Alertas", icon=":material/notifications:", caption="Errores primero, después avisos e info"):
    lista = vista.alertas(dia)
    if not lista:
        st.success("Sin alertas para este activo-día.", icon=":material/check_circle:")
    for a in lista:
        if a.severidad == "error":
            st.error(a.detalle, title=a.titulo, icon=":material/error:")
        elif a.severidad == "warning":
            st.warning(a.detalle, title=a.titulo, icon=":material/warning:")
        else:
            st.info(a.detalle, title=a.titulo, icon=":material/info:")

# ═════════════════════════════════════════════════════════════════════════════
# Gráficos (si una rama no tiene datos, se dice en vez de dibujar)
# ═════════════════════════════════════════════════════════════════════════════
st.subheader("Gráficos", anchor=False)


def _grafico(fig, alt: str, sin_datos: str) -> None:
    if fig is None:
        st.caption(f"Sin cobertura: {sin_datos}")
    else:
        st.plotly_chart(fig, config={"displayModeBar": False}, alt=alt)


g1, g2 = st.columns(2, gap="medium")
with g1.card("Retorno vs bandas", icon=":material/compare_arrows:",
             caption="Bandas pasadas a % de retorno solo para comparar"):
    _grafico(graf.fig_retorno_vs_bandas(dia), graf.descripcion_retorno(dia), "ninguna rama tiene banda este día.")
with g2.card("ML: banda q05–q95", icon=ICONO_RAMA["ml"], caption="Precios en USD"):
    _grafico(graf.fig_ml(dia), graf.descripcion_ml(dia),
             vista.motivo_sin_cobertura(dia, "ml") or "el campeón no tiene banda.")
g3, g4 = st.columns(2, gap="medium")
with g3.card("Volatilidad por horizonte", icon=ICONO_RAMA["volatility"], caption="σ anualizada del campeón"):
    _grafico(graf.fig_volatilidad(dia), "σ anualizada del campeón por horizonte frente a EWMA y al realizado",
             vista.motivo_sin_cobertura(dia, "volatility") or "sin datos.")
with g4.card("Régimen", icon=ICONO_RAMA["markov_regime"], caption="Probabilidad pronosticada por clase"):
    _grafico(graf.fig_regimen(dia), "Probabilidad de cada régimen; la clase realizada está marcada",
             "no hay pronóstico de régimen de precio ni de volatilidad.")

# ═════════════════════════════════════════════════════════════════════════════
# Tabla detallada
# ═════════════════════════════════════════════════════════════════════════════
with st.expander("Tabla detallada de pronósticos", icon=":material/table:"):
    retadores = st.toggle("Incluir retadores", value=False, key="retadores")
    filas = vista.tabla_detalle(dia, incluir_retadores=retadores)
    st.dataframe(pd.DataFrame(filas, columns=vista.COLUMNAS_TABLA), hide_index=True,
                 alt=f"Pronósticos de {ticker} con destino {fecha}, por rama, horizonte y rol")
