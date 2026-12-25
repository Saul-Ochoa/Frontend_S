# Grafo de ontología de Frontend_S (Neo4j)

## 1. Qué es

- El grafo es una **capa de consulta unificada** sobre los pronósticos que audita este proyecto: ML, Markov (volatilidad MSGARCH y régimen de precio) y Volatilidad.
- **No reemplaza a PostgreSQL**, que sigue siendo la fuente de verdad. El grafo se borra y se reconstruye entero en cada corrida.
- La pieza central es un nodo `:AssetDay` por **(ticker, sesión destino)**: ahí cuelgan los pronósticos de las 4 ramas (`ml`, `markov_vol`, `markov_regime`, `volatility`) para ese activo y ese día.
- Cada pronóstico apunta a su modelo, a la sesión en que se hizo y, si existe, al benchmark contra el que se compara.
- Sirve para preguntar "todo sobre AAPL el 2026-12-10" o "¿qué ramas fallaron a la vez?" sin cruzar tres esquemas a mano.

No hay API ni servicio aparte: se consulta con Cypher (Neo4j Browser, `cypher-shell` o el driver de Python).

---

## 2. Prerrequisitos

| Qué | Versión | Para qué |
| --- | --- | --- |
| Python | 3.11 o superior (probado con 3.12 y 3.13) | Todo el código (`tomllib` exige 3.11) |
| Neo4j Community | 5.13 o superior (probado con 5.26) | La base del grafo (usa `COUNT {}` y `EXISTS {}`) |
| PostgreSQL | acceso de **solo lectura** a los esquemas `ml_forecasting`, `markov` y `volatility` | Fuente de los datos |
| Docker | opcional | La forma más simple de levantar Neo4j, también el efímero de los tests |

---

## 3. Setup desde cero

Todos los comandos se corren **desde la raíz del repositorio**.

### 3.1 Entorno de Python

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3.2 Credenciales de PostgreSQL: `.env`

Es el mismo `.env` de siempre (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASS`). Ver [README.md → "2. Credenciales: archivo .env"](../README.md#2-credenciales-archivo-env). El grafo solo **lee** PostgreSQL.

### 3.3 Credenciales de Neo4j: `.env.neo4j` aparte

Recomendación: un archivo **separado** del `.env` de PostgreSQL, en la raíz del repo, que **no se versiona**:

```dotenv
# .env.neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=<password>
NEO4J_DATABASE=neo4j
```

`NEO4J_DATABASE` es opcional (por defecto `neo4j`; Community tiene una sola base). En vez del archivo también se pueden usar variables de entorno de la sesión:

```powershell
# PowerShell
$env:NEO4J_URI = "bolt://localhost:7687"; $env:NEO4J_USER = "neo4j"; $env:NEO4J_PASSWORD = "<password>"
```

```bash
# bash
export NEO4J_URI=bolt://localhost:7687 NEO4J_USER=neo4j NEO4J_PASSWORD='<password>'
```

Si se pasan las dos cosas, gana `--env-file`.

> ⚠️ `.env` y `.env.neo4j` están en `.gitignore`: no los saques de ahí ni los fuerces con `git add -f`. La plantilla con placeholders es [`.env.example`](../.env.example).

### 3.4 Calendario de sesiones (NYSE)

El repo ya trae `data/calendars/XNYS.csv` y `XNYS.meta.json`, que cubren de 2026-01-01 a 2027-12-31. Solo hace falta regenerarlo si `build_graph.py` avisa que el calendario no alcanza (cuando los datos pasen de 2027) o si cambia la versión de `exchange_calendars`:

```bash
python scripts/generate_calendar.py --calendar XNYS --start 2026-01-01 --end 2027-12-31 --out data/calendars/XNYS.csv
```

El ETL **solo lee el CSV**: no hay feriados escritos en el código ni consultas a internet.

### 3.5 Levantar Neo4j

Con Docker, base **persistente** (recomendado para uso continuo; ver la sección 9.1):

```bash
docker run -d --name neo4j-grafo -p 7474:7474 -p 7687:7687 -v neo4j_data:/data -e NEO4J_AUTH=neo4j/<password> --restart unless-stopped neo4j:5-community
```

- `<password>` tiene que tener **al menos 8 caracteres** y ser la misma que pongas en `NEO4J_PASSWORD`.
- Tarda alrededor de un minuto en arrancar: esperá a que `docker logs neo4j-grafo` muestre `Started.`.
- Neo4j Browser queda en <http://localhost:7474>.

Sin Docker sirve cualquier Neo4j 5 Community instalado (Neo4j Desktop o el servicio de Windows/Linux): solo hace falta su URI Bolt.

### 3.6 Construir el grafo

```bash
python scripts/build_graph.py --env-file .env.neo4j
```

| Opción | Efecto |
| --- | --- |
| `--env-file <ruta>` | Lee `NEO4J_*` de ese archivo (si no, del entorno) |
| `--output-dir <carpeta>` | Raíz de los reportes (por defecto `output/graph`) |
| `--run-id <id>` | Id de la corrida (por defecto `graph_YYYYMMDDTHHMMSSZ`, en UTC). Si ya existe, la corrida no arranca |
| `--tickers AAPL,MSFT` | Solo esos activos, **separados por coma** (los demás quedan excluidos) |
| `--database <nombre>` | Base de Neo4j (por defecto `NEO4J_DATABASE` o `neo4j`) |
| `--quiet` | Solo advertencias, errores y la tabla final |

### 3.7 Qué esperar

Con los datos al 2026-12-24:

- **Duración:** entre 2 y 3,5 minutos.
- **Tabla final:** `Corrida graph_… · PUBLISHED · código de salida 0`, con 0 ERROR, unos 58 WARNING y unos 110 INFO.
- **Conteos:** `159 :Session · 16 :Asset · 4 :Branch · 45 IN_SCOPE · 21630 :Forecast · 154 :Model · 1186 :AssetDay · 15413 EVALUATED_AGAINST`.
- **Pronósticos por rama:** ml 703 · markov_vol 1297 · markov_regime 1062 · volatility 18568.
- **Los 58 WARNING son esperados:**
  - los de V7 (diferencias de retorno entre fuentes; 46 al 2026-12-24, el conteo es variable: sección 10);
  - 5 de R9 y 5 `REPORTED_MISMATCH` de la carga (la anomalía del 2026-10-13 en régimen de precio);
  - 2 de R8b (colisión de fecha reportada en MSFT y NVDA).

| Código de salida | Significado | Estado del `:Run` |
| --- | --- | --- |
| `0` | Sin ERROR (puede haber WARNING) | `PUBLISHED` |
| `1` | Error de configuración, conexión, PostgreSQL o calendario **antes de escribir**. El grafo queda intacto | No se crea |
| `2` | Se escribió y alguna validación dio ERROR, o una rama falló (las siguientes no se cargan) | `FAILED` |

---

## 4. Cómo consultar

Las cinco consultas del MVP están en [`queries/`](../queries). Cada archivo empieza con un comentario que dice qué hace y qué parámetros usa.

**Opción A: Neo4j Browser** (<http://localhost:7474>). Definir los parámetros y pegar el contenido del archivo:

```text
:param ticker => 'AAPL'
:param date => '2026-12-10'
```

**Opción B: `cypher-shell`** dentro del contenedor:

```powershell
# PowerShell: la primera línea fuerza UTF-8; sin ella, Windows PowerShell 5.1 deforma acentos y 'Ñ' sin avisar
$OutputEncoding = [Console]::InputEncoding = [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false
Get-Content -Encoding UTF8 queries/q1.cypher | docker exec -i neo4j-grafo cypher-shell -u neo4j -p <password> -P "ticker => 'AAPL'" -P "date => '2026-12-10'"
```

```bash
# bash
docker exec -i neo4j-grafo cypher-shell -u neo4j -p '<password>' -P "ticker => 'AAPL'" -P "date => '2026-12-10'" < queries/q1.cypher
```

| Consulta | Parámetros del ejemplo | Qué devuelve (datos al 2026-12-24) |
| --- | --- | --- |
| [Q1](../queries/q1.cypher): todo sobre un activo-día | `ticker='AAPL'`, `date='2026-12-10'` | Una fila por pronóstico con destino ese día: cierre y retornos reales, rama, horizonte, rol, modelo, valor, banda, pérdida, excedencia y resultado contra el benchmark. Trae **7 campeones**: ml, markov_vol, markov_regime y volatility a h = 1, 5, 10 y 20 |
| [Q2](../queries/q2.cypher): ¿el campeón le gana al benchmark? | `ticker='NVDA'`, `date='2026-12-10'` | 4 filas, una por sub-rama: `markov_regime` TIE · `markov_vol` WIN · `ml` TIE con motivo `BASELINE_MODEL` · `volatility` WIN. Si no hay dato dice `SIN_PRONOSTICO`, `NOT_COMPARABLE` o `FUERA_DE_ALCANCE` |
| [Q3](../queries/q3.cypher): qué falta en una semana y por qué | `lunes='2026-11-23'` | Días no hábiles (2026-11-26 `HOLIDAY (Thanksgiving)`, 11-28 y 11-29 `WEEKEND`). Los pares activo × rama sin pronóstico, con motivo `ANTES_DEL_INICIO_DE_LA_RAMA`, `POSTERIOR_AL_ULTIMO_DATO` o `HUECO_DE_PIPELINE`. Y los pares fuera de alcance por `DISEÑO` |
| [Q4](../queries/q4.cypher): excedencia simultánea entre ramas | `desde='2026-11-20'`, `hasta='2026-11-23'`, `min_ramas=3` | Activos-día donde el real cayó fuera de la banda en ML, Markov y Volatilidad h=1 a la vez. Hoy son 5: META 11-20, NVDA 11-20, BAP 11-23, NVDA 11-23 y ORCL 11-23 |
| [Q5](../queries/q5.cypher): indicadores recalculados | `h=5` | 112 filas `(rama, activo, indicador, valor, n)`: MAPE y skill vs RW (ML), calibración y excedencias (MSGARCH), exactitud (régimen), MAE, sesgo, calibración y excedencias (Volatilidad a h=5). Coinciden con los HTML de cada rama |

`min_ramas` y `h` son números: en Browser se escriben sin comillas (`:param h => 5`).

---

## 5. Dónde quedan los reportes

Cada corrida escribe en `output/graph/runs/<run_id>/` (unos 3 MB; las corridas viejas no se borran solas):

| Archivo | Contenido |
| --- | --- |
| `validation.json` | `run_id`, `status` (`PUBLISHED`/`FAILED`) y `generated_at`. Además, `checks`: una entrada por validación con `id`, `severity`, `passed` (`null` si se omitió), `n_rows`, `sample` (hasta 20 filas) y `detail`. `issues`: **todos** los avisos de la carga, las validaciones y la conciliación, con `severity`, `code`, `branch`, `ticker`, `made_on`, `detail` y `source`. `branches`: resumen de cada rama (filas leídas y excluidas, escritas, aristas, `data_as_of`, duración) |
| `html/ml/`, `html/markov/`, `html/volatility/` | Los mismos HTML que generan los `generate_*_reports.py`, regenerados en esta corrida y solo para los tickers en alcance. Se usan para verificar que el grafo (Q5) da los mismos números que los HTML. No tocan `output/ml`, `output/markov` ni `output/volatility`. Usan plotly.js por CDN (requieren internet para verse) |

**Validaciones** (archivos en [`queries/validations/`](../queries/validations)):

| Check | Qué verifica | Severidad | Valor esperado hoy |
| --- | --- | --- | --- |
| `v1` | Pronósticos por rama, activo y rol = lo que leyó cada módulo. Si falla, se omiten V2–V5 | ERROR | 21630 |
| `v2a` / `v2b` | Matriz de alcance = `config/graph_scope.toml` / ningún pronóstico fuera de alcance | ERROR | 16·4·45 / 0 |
| `s1` | Una `:Session` por día entre el primer `made_on` y el último fin de ventana | ERROR | 159 |
| `v3a`–`v3c` | Estructura: AssetDay, modelo y sesión únicos; destino = siguiente sesión; fin de ventana correcto | ERROR | 0 |
| `v4` | Un solo campeón por (rama, activo, día, horizonte) | ERROR | 0 |
| `v5` | Campeones evaluados sin benchmark. Solo se admite el hueco conocido de `markov_vol` | ERROR | markov_vol 21, resto 0 |
| `v7` | Retorno de Markov vs Volatilidad (diferencia > 5 pb) | WARNING | variable (ver validation.json) |
| `r8a` / `r8b` | Una sola fecha de pronóstico por destino canónico / por destino reportado | ERROR / WARNING | 0 / 2 |
| `r9` | Fecha reportada ≠ destino canónico | WARNING | 5 |
| `r10` | Pronósticos sin fecha reportada | INFO | 82 |
| `q5_dataframe` / `q5_html` | Q5 = DataFrames (tolerancia 1e-9) / Q5 = HTML regenerado (redondeo mostrado) | ERROR | 0 / 0 |

En el grafo, el nodo `:Run` de cada corrida guarda el estado, los conteos y la ruta del reporte. Los `:Run` no se borran al reconstruir.

---

## 6. Tests

```bash
# Sin Neo4j (los tests de PostgreSQL se corren si hay .env; si no, se omiten)
python -m pytest tests -q -rs
```

Resultado esperado: **160 passed, 12 skipped**, en 1,5 a 2 minutos. Los 12 omitidos son los que necesitan Neo4j.

Con un Neo4j de prueba, se definen las variables `TEST_NEO4J_*`, que son **distintas** de las `NEO4J_*` del grafo de trabajo.

> ⚠️ **Los tests de carga real BORRAN LA BASE ENTERA** a la que apunta `TEST_NEO4J_URI`, incluidos los `:Run`. Usá siempre un Neo4j descartable, nunca el del grafo de trabajo. Los tests se niegan a correr si `TEST_NEO4J_URI` es igual a `NEO4J_URI`, pero solo comparan el texto de la URI.

Un Neo4j efímero en otros puertos, para no chocar con el persistente:

```bash
docker run -d --name neo4j-test -p 7475:7474 -p 7688:7687 -e NEO4J_AUTH=neo4j/<password_test> neo4j:5-community
```

```powershell
# PowerShell
$env:TEST_NEO4J_URI = "bolt://localhost:7688"; $env:TEST_NEO4J_USER = "neo4j"; $env:TEST_NEO4J_PASSWORD = "<password_test>"; $env:TEST_NEO4J_DATABASE = "neo4j"
python -m pytest tests -q -rs
```

```bash
# bash
TEST_NEO4J_URI=bolt://localhost:7688 TEST_NEO4J_USER=neo4j TEST_NEO4J_PASSWORD='<password_test>' TEST_NEO4J_DATABASE=neo4j python -m pytest tests -q -rs
```

- **Resultado esperado:** 172 passed. Tarda entre 15 y 20 minutos: las 3 cargas reales llevan unos 5 minutos y `test_graph_validation.py`, que corre `build_graph` dos veces y concilia, entre 6 y 10.
- **Al terminar**, borrar el contenedor **con sus volúmenes**. Sin `-v`, Docker deja volúmenes anónimos con la base adentro:

```bash
docker rm -f -v neo4j-test
```

---

## 7. Estructura del grafo

| Nodo | Clave | Cuántos hoy | Qué es |
| --- | --- | ---: | --- |
| `:Asset` | `ticker` | 16 | Activo en alcance (BTC-USD está excluido en `config/graph_scope.toml`) |
| `:Session` | `date` | 159 | Día de calendario NYSE, hábil o no (`is_trading_day`, `session_index`, `non_trading_reason`) |
| `:AssetDay` | `key = 'TICKER\|YYYY-MM-DD'` | 1186 | Activo × sesión destino; guarda el cierre real (ML) y los retornos (`return_log_pct` de Markov, `return_log_vol` de Volatilidad) |
| `:Branch` | `id` | 4 | `ml`, `markov_vol`, `markov_regime`, `volatility`, con su esquema y benchmark |
| `:Model` | `model_id` | 154 | Modelo por activo, incluidos los benchmarks derivados (random walk, vol. histórica, persistencia) |
| `:Forecast` | `id` | 21630 | Un pronóstico. Etiqueta de rama: `:MLForecast`, `:MarkovVolForecast`, `:MarkovRegimeForecast`, `:VolatilityForecast`. Rol: `champion`, `challenger` o `benchmark` |
| `:Run` | `run_id` | 1 por corrida | Estado (`LOADING` → `VALIDATING` → `PUBLISHED`/`FAILED`), fechas de corte por rama, conteos y ruta del reporte |

| Relación | Qué une |
| --- | --- |
| `(:Asset)-[:HAS_DAY]->(:AssetDay)` | El activo con cada uno de sus días destino |
| `(:AssetDay)-[:TARGETS_SESSION]->(:Session)` | El día destino con su sesión de calendario |
| `(:AssetDay)-[:HAS_FORECAST]->(:Forecast)` | El día destino con cada pronóstico que apunta a él (de las 4 ramas) |
| `(:Forecast)-[:MADE_ON]->(:Session)` | El pronóstico con la sesión en que se hizo |
| `(:Forecast)-[:PRODUCED_BY]->(:Model)` | El pronóstico con su modelo |
| `(:Model)-[:FOR_ASSET]->(:Asset)` | El modelo con su activo |
| `(:Forecast)-[:EVALUATED_AGAINST]->(:Forecast)` | Campeón o retador → benchmark de la misma rama, día y horizonte, con `outcome` (`WIN`/`TIE`/`LOSS`/`PENDING`), las pérdidas y su diferencia |
| `(:Asset)-[:IN_SCOPE]->(:Branch)` | Qué activo está en qué rama, con primera y última fecha y cantidad de pronósticos (45 aristas) |

Reglas que conviene saber al consultar:

- **El destino es canónico:** la primera sesión hábil después de `made_on`, según el calendario. La fecha que trae la tabla de origen queda en `target_reported`, y si no coincide, `date_flags` lo marca.
- **En Volatilidad**, los cuatro horizontes de un mismo día cuelgan del mismo `:AssetDay`. Se distinguen con `horizon_sessions`.

---

## 8. Cómo se puebla

| Archivo | Qué hace |
| --- | --- |
| [`scripts/build_graph.py`](../scripts/build_graph.py) | Orquestador. Lee PostgreSQL con los `run_analysis()` de cada rama (si falla, sale con 1 sin tocar el grafo). Después crea el `:Run`, borra todo salvo los `:Run` y escribe `:Session`, `:Asset` y `:Branch`. Carga ML → Markov → Volatilidad, crea `IN_SCOPE`, valida, regenera los HTML, concilia Q5 y escribe `validation.json` |
| [`src/graph_ml.py`](../src/graph_ml.py) | Rama ML (`ml_reporting.run_analysis()`): modelos, pronósticos, random walk derivado y aristas |
| [`src/graph_markov.py`](../src/graph_markov.py) | Sub-ramas `markov_vol` (MSGARCH + vol. histórica 20d) y `markov_regime` (régimen de precio + persistencia) |
| [`src/graph_volatility.py`](../src/graph_volatility.py) | Rama Volatilidad: campeón, retadores 3a/5a y EWMA(0.94) de la corrida campeona, en 4 horizontes |
| [`src/graph_common.py`](../src/graph_common.py) | Lo compartido: alcance, calendario, destino canónico, contratos de propiedades, esquema (7 restricciones + 5 índices) y escritura por lotes |
| [`src/graph_validation.py`](../src/graph_validation.py) | Validaciones, conciliación Q5 y `validation.json` |
| [`config/graph_scope.toml`](../config/graph_scope.toml) | Qué tickers van en cada rama y cuáles se excluyen. Un ticker nuevo en los datos hace fallar la corrida (`UNKNOWN_TICKER`) hasta que se lo agregue acá: es a propósito |
| [`scripts/generate_calendar.py`](../scripts/generate_calendar.py) | Genera el calendario NYSE |

Ningún módulo modifica los `*_reporting.py` ni sus salidas: el grafo los reutiliza tal cual.

---

## 9. Decisiones pendientes

### 9.1 Persistencia de Neo4j

- **Estado:** hasta ahora solo se usó Neo4j efímero (`docker run` sin volumen), para validar.
- **Recomendación:**
  - **Uso continuo:** persistente, con un volumen nombrado (el comando de la sección 3.5). Así el historial de `:Run` sobrevive a reinicios.
  - **Validación puntual y tests:** efímero, borrándolo con `docker rm -f -v`.
- **Cómo migrar:** el grafo se reconstruye entero desde PostgreSQL, así que no hay datos que mover. Basta con levantar el contenedor con `-v neo4j_data:/data` (sección 3.5) y correr `build_graph.py`. Solo se pierde el historial de `:Run` del efímero.

### 9.2 Frecuencia de `build_graph.py`

- **Estado:** se corre a mano; no está programado.
- **Recomendación:** correrlo **justo después de los tres `generate_*_reports.py`, en la misma ventana programada**. Si se corre en otro momento, el grafo y los HTML oficiales pueden mostrar números distintos, porque cada uno recalcula `run_analysis()` con los datos de ese momento.
- **Programarlo:**

```powershell
# Windows, Programador de tareas (rutas absolutas; ajustar la hora a la de los reportes)
schtasks /Create /TN "Frontend_S grafo" /SC DAILY /ST 07:30 /TR "C:\ruta\Frontend_S\.venv\Scripts\python.exe C:\ruta\Frontend_S\scripts\build_graph.py --quiet --env-file C:\ruta\Frontend_S\.env.neo4j"
```

```bash
# Linux / macOS, cron (días hábiles a las 07:30)
30 7 * * 1-5 cd /ruta/Frontend_S && mkdir -p output/graph && .venv/bin/python scripts/build_graph.py --quiet --env-file .env.neo4j >> output/graph/cron.log 2>&1
```

- **Si PostgreSQL o Neo4j fallan al inicio:** sale con código 1 antes de escribir y el grafo anterior queda intacto.
- **Si falla a mitad de la carga:** sale con código 2 y el `:Run` queda `FAILED`. El grafo queda a medias: se corrige y se vuelve a correr.
- **Cómo saber si la última corrida falló:** mirar el código de salida de la tarea, o consultar el último `:Run` y abrir su `report_path`. Quien consuma el grafo debería usarlo solo si el último `:Run` está `PUBLISHED`.

```cypher
MATCH (r:Run) RETURN r.run_id, r.status, r.n_errors, r.n_warnings, r.report_path ORDER BY r.started_at DESC LIMIT 1;
```

### 9.3 Dependencias y reproducibilidad

- **Estado:** resuelto.
  - `requirements.txt` incluye `neo4j`, `exchange_calendars`, `pytest` y `psycopg[binary]` (el driver que usa `src/common.py`, que antes faltaba).
  - Se probó con un entorno nuevo de Python 3.12.
- **Secretos:** `.env` y `.env.neo4j` **no se versionan**: están en `.gitignore`, y `.env.example` trae las variables con placeholders.

### 9.4 Issues de datos conocidos (no bloquean)

Están descritos en la sección 10. Recomendaciones:

- **V7:** abrir un ticket al equipo de datos con la lista de tickers y fechas. Están en `validation.json` → `issues` con `code = "V7"`, y en la tabla de [docs/auditoria_volatilidad.md](auditoria_volatilidad.md#22-reconstrucción-de-la-volatilidad-realizada).
- **`load_returns()`:** normalizar todo a log-retorno en un PR futuro. No es urgente.

---

## 10. Issues conocidos

| Issue | Severidad | Detalle |
| --- | --- | --- |
| **V7 = variable; al 2026-12-25 son 52 filas** | WARNING | Ver `validation.json` de la última corrida para el conteo actualizado y la lista de tickers/fechas (`issues` con `code = "V7"`). Son activos-día donde el retorno de Markov (`return_log_pct`/100) y el de Volatilidad (`return_log_vol`) difieren en más de 5 pb: 7 tickers (AAPL, AMZN, GOOGL, META, MSFT, ORCL y PLTR) desde 2026-11-03. Las fechas se repiten en casi todos (11-03, 11-27, 12-08), lo que apunta a días puntuales del pipeline de Volatilidad. Son **diferencias reales entre las fuentes**, no errores del grafo. Detalle en [docs/auditoria_volatilidad.md](auditoria_volatilidad.md) |
| **`load_returns()` mezcla log y simple** | Conocido | `volatility_reporting.load_returns()` documenta `ret` como retorno simple, pero `daily_return` es un log-retorno en decimal. Además convierte el respaldo de Markov a simple con `expm1`. Resultado: la serie de RV mezcla log (fuente propia) con simple (respaldo en BAP, EPU, NVDA, QQQ y SPY). El efecto es de orden r²/2 |
| **`msgarch_shadow_t1` fuera del grafo** | A propósito | Es una vista y no se lee. Tampoco se usa `msgarch_shadow_evaluations.evaluation_date`, que es fecha de procesamiento, no de destino |
| Anomalía del 2026-10-13 (régimen de precio) | WARNING | 5 pronósticos (GOOGL, MSFT, NVDA, QQQ, SPY) reportan destino 2026-10-15; el canónico es 10-14. Quedan en el AssetDay canónico con `REPORTED_MISMATCH` (R9 = 5, R8b = 2) |
| 82 pronósticos de régimen sin fecha reportada | INFO | 75 `BACKFILL` que nunca se evalúan y 7 `LIVE` pendientes. Se cargan con `REPORTED_MISSING` (R10) |
| Hueco de benchmark en `markov_vol` | INFO | 21 campeones evaluados sin vol. histórica comparable: Q2 da `NOT_COMPARABLE` (V5) |
| El campeón de ML puede cambiar entre corridas | Diseño | Se elige por menor MAPE de toda la ventana, así que Q2 para una fecha pasada puede cambiar de una corrida a otra |
| Corrección del plan original | — | El plan esperaba Q4 = solo ORCL y V7 = 0. Lo correcto es Q4 = 5 filas (verificado contra los DataFrames de origen) y V7 > 0 (variable, ver la fila de V7 más arriba) |

---

## 11. Más documentación

- [README.md](../README.md): el proyecto, los reportes HTML de cada rama y cómo generarlos.
- [docs/auditoria_modelos_shadow.md](auditoria_modelos_shadow.md): auditoría de la rama ML.
- [docs/auditoria_markov.md](auditoria_markov.md): auditoría de Markov (MSGARCH y régimen de precio).
- [docs/auditoria_volatilidad.md](auditoria_volatilidad.md): auditoría de Volatilidad, con la nota sobre los retornos y V7.
