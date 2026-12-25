# App del analista: activo-día en una pantalla

## 1. Qué es

Una app local (Streamlit) para mirar **un activo en una fecha destino** sin escribir Cypher ni abrir Neo4j Browser:

1. Elegís el **activo** y la **fecha destino** en la barra lateral.
2. La app muestra:
   - un **resumen en texto** por rama;
   - un **semáforo** por rama;
   - las **alertas** priorizadas;
   - cuatro **gráficos**;
   - una **tabla** con todos los pronósticos de ese día.

Lee el grafo de Neo4j (ver [README_grafo.md](README_grafo.md)) en **modo solo lectura**: no modifica el grafo ni PostgreSQL.

---

## 2. Requisitos

- El entorno de Python del proyecto con `requirements.txt` instalado (incluye `streamlit`).
- Un Neo4j con el grafo cargado (`build_graph.py` en estado `PUBLISHED`) y su `.env.neo4j` en la raíz. Ver las secciones 3.3 a 3.6 de [README_grafo.md](README_grafo.md).
- Sin Neo4j, la app funciona igual en **modo demo**, con 9 activos-día de ejemplo.

---

## 3. Cómo levantarla (PowerShell, desde la raíz del repo)

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # solo la primera vez (agrega streamlit)
docker start neo4j-grafo                 # si Neo4j no está corriendo
streamlit run app/analista.py
```

Se abre <http://localhost:8501>. La primera carga tarda unos 15 segundos (importa las librerías y conecta). Después, cada cambio de activo o fecha tarda menos de 1 segundo.

Variantes:

```powershell
streamlit run app/analista.py -- --demo                      # arranca en modo demo, sin Neo4j
streamlit run app/analista.py -- --env-file C:\ruta\otro.env  # credenciales de otro archivo
```

**De dónde salen las credenciales**, en este orden:

1. `--env-file`;
2. las variables `NEO4J_*` de la sesión, si `NEO4J_URI` está definida;
3. `.env.neo4j`.

La contraseña nunca se muestra ni se guarda.

**Link para compartir:** la URL lleva la selección, por ejemplo `http://localhost:8501/?activo=AAPL&fecha=2026-12-10`.

---

## 4. Qué muestra

| Bloque | Contenido |
| --- | --- |
| Barra lateral | Fuente (Neo4j o demo), activo, fecha destino (solo sesiones con algún pronóstico; por defecto la más reciente con algo evaluado), botón **Recargar datos** y la **última corrida del grafo**: `run_id`, estado y "datos hasta" de cada rama |
| KPIs | Cierre real (y si es reconstruido), log-retorno de Markov (%), log-retorno de Volatilidad (decimal) y campeones evaluados |
| Semáforo por rama | **ML**: dentro o fuera de banda, APE y resultado contra random walk. **Markov vol.**: banda, QLIKE, régimen predicho → filtrado y resultado contra vol. histórica 20d. **Régimen**: clase y probabilidad, acierto y resultado contra persistencia. **Volatilidad h=1**: banda, error en pp (sub/sobreestima), QLIKE y resultado contra EWMA |
| Resumen | Texto por rama, generado del grafo. Si una rama no tiene datos, dice por qué: fuera de alcance, antes del inicio, después del último dato o hueco. También incluye la consistencia de retornos (V7) y los avisos de fecha |
| Alertas | **Error**: excedencias a h=1. **Aviso**: régimen errado, LOSS contra el benchmark, `REPORTED_MISMATCH`/`REPORTED_END_MISMATCH`, V7 > 5 pb y excedencias a h=5/10/20. **Info**: pendientes, NOT_COMPARABLE, campeón baseline y `REPORTED_MISSING` |
| Gráficos | Retorno del día contra la banda de cada rama (todo en %, solo para comparar). Banda q05–q95 de ML. σ anualizada de Volatilidad por horizonte, con EWMA y el realizado. Probabilidades de régimen (BEAR/NORMAL/BULL, o LOW_VOL/HIGH_VOL si el activo no tiene régimen de precio) |
| Tabla detallada | Rama, h, rol, modelo, pronóstico, banda, evaluado, métrica, pérdida, excedencia, resultado contra el benchmark, motivo y avisos. Los retadores son opcionales |

**Colores del semáforo.** Siempre van con texto e ícono, no solo con color.

| Color | Significa |
| --- | --- |
| Verde | Todo bien |
| Naranja | Atención: perdió contra el benchmark o erró el régimen de volatilidad |
| Rojo | Problema: excedió la banda o no acertó el régimen de precio |
| Azul | Pendiente |
| Gris | Sin cobertura |

---

## 5. Prueba rápida (valores con los datos al 2026-12-24)

| Activo-día | Qué tiene que verse |
| --- | --- |
| `?activo=AAPL&fecha=2026-12-10` | Jornada **fuerte**, retorno **−3.13 %**, campeones evaluados **6 de 7** (h=20 pendiente). ML **fuera de banda**, APE **3.35 %**, **LOSS** contra random walk (APE 3.17 %). Markov vol. **fuera de banda** (σ 1.43 %, banda ±2.80 %), régimen LOW_VOL → HIGH_VOL, **WIN**. Régimen NORMAL 93.7 %, acierto, **TIE** contra persistencia. Volatilidad h=1 **excedió** (σ 23.46 % contra realizado 62.36 %, −38.9 pp), **WIN** contra EWMA. Tres alertas rojas |
| `?activo=GOOGL&fecha=2026-12-23` | Jornada **calma** (−0.17 %). ML dentro de banda pero **LOSS** contra random walk (APE 0.26 % contra 0.17 %), chip naranja. Markov vol. dentro de banda y **WIN**. Régimen BEAR 96.5 %, acierto, **TIE**. Volatilidad h=1 dentro de banda (sobreestima +35.7 pp) y **WIN**. h=5/10/20 **pendientes** (vencen 2026-12-30, 2027-01-07 y 2027-01-22). Sin alertas rojas |

Para ver casos borde en modo demo:

| Activo-día | Caso |
| --- | --- |
| AMZN 2026-12-23 | Sin ML ni régimen: fuera de alcance |
| AVGO 2026-12-23 | Solo Volatilidad |
| BAP 2026-12-23 | Campeón baseline: TIE por `BASELINE_MODEL` |
| GOOGL 2026-10-14 | `REPORTED_MISMATCH` |
| GOOGL 2026-11-03 | V7 de 58.9 pb |
| AAPL 2026-09-21 | NOT_COMPARABLE en Markov vol. |
| AAPL 2026-12-28 | Todo pendiente |

---

## 6. Tests

```powershell
python -m pytest tests/test_app_smoke.py -q -rs
```

- **Sin Neo4j:** 17 passed y 1 skipped, en unos 25 s. Usan los datos de demo y `AppTest` de Streamlit, sin navegador.
- **Con Neo4j:** si definís `TEST_NEO4J_URI`, `TEST_NEO4J_USER` y `TEST_NEO4J_PASSWORD`, también corre la lectura real. Este archivo **solo lee**. Los otros tests de carga sí borran la base (ver [README_grafo.md](README_grafo.md), sección 6).

**Regenerar los datos de demo** después de un `build_graph.py` nuevo. Solo lee el grafo y deja fuera la ruta local del reporte:

```powershell
python -m src.analista_datos --exportar-demo data/demo/analista_demo.json --env-file .env.neo4j
```

Si regenerás el JSON, los valores esperados de `tests/test_app_smoke.py` pueden cambiar.

---

## 7. Archivos

| Archivo | Qué hace |
| --- | --- |
| [`app/analista.py`](../app/analista.py) | La pantalla de Streamlit (solo arma la vista) |
| [`src/analista_datos.py`](../src/analista_datos.py) | Las consultas Cypher, todas de solo lectura y en modo READ; la fuente demo; el export |
| [`src/analista_vista.py`](../src/analista_vista.py) | Semáforos, alertas, resumen en texto y tabla (funciones puras) |
| [`src/analista_graficos.py`](../src/analista_graficos.py) | Los cuatro gráficos Plotly |
| [`data/demo/analista_demo.json`](../data/demo/analista_demo.json) | Los 9 activos-día de ejemplo, exportados del grafo |
| [`.streamlit/config.toml`](../.streamlit/config.toml) | Desactiva el envío de estadísticas de uso de Streamlit |

---

## 8. Problemas comunes

| Mensaje | Qué hacer |
| --- | --- |
| "Neo4j no responde" | `docker start neo4j-grafo`, esperar a `Started.` en `docker logs neo4j-grafo` y tocar **Reintentar** |
| "Falta configurar Neo4j" | Crear `.env.neo4j` (README_grafo §3.3) |
| "Grafo vacío" | `python scripts/build_graph.py --env-file .env.neo4j` |
| "Corrida no publicada" | La última corrida terminó `FAILED`: revisar su `validation.json` antes de usar los números |
| Números viejos después de un `build_graph.py` | Tocar **Recargar datos**. Las consultas se guardan en caché 10 minutos |
| "Fecha no disponible" | Feriado, fin de semana o fecha sin pronósticos para ese activo: la app sugiere fechas cercanas |
