# Frontend_S — Auditoría de modelos de forecasting en shadow

Proyecto de análisis de los modelos que pronostican, para la sesión siguiente (t+1), el comportamiento de un conjunto de acciones y ETFs (AAPL, AMZN, AVGO, BAP, EPU, GOOGL, MELI, META, MSFT, NVDA, ORCL, PLTR, QQQ, SMH, SPY). Los modelos corren en un **entorno shadow**: generan pronósticos en paralelo a producción sin afectarla. Sus pronósticos y evaluaciones se guardan en PostgreSQL.

**Regla común a todo el proyecto:** cada activo tiene su propio modelo, así que todos los análisis se hacen **por activo**, nunca de forma global.

## Tres ramas de análisis

El proyecto audita tres familias de modelos. Cada una tiene su propio esquema, notebook, módulo, script y carpeta de reportes, para que nunca se mezclen:

| | **Machine Learning** | **Markov** | **Volatilidad** |
| --- | --- | --- | --- |
| Esquema PostgreSQL | `ml_forecasting` | `markov` | `volatility` (tabla `forecast_history`) |
| Qué pronostica | Precio de cierre t+1 con intervalo q05–q95 | Volatilidad diaria t+1 y régimen de volatilidad (MSGARCH); régimen de precio BEAR/NORMAL/BULL | Volatilidad de las próximas 1, 5, 10 y 20 sesiones (familia GARCH + EWMA, 3 ventanas de estimación) |
| Activos | AAPL, BAP, GOOGL, META, MSFT, NVDA, ORCL | Volatilidad: 12 activos; régimen de precio: 10 (sin AMZN ni PLTR) | 15 activos (los 12 de Markov más AVGO, MELI y SMH) |
| Benchmark | *Random walk* (mañana cierra igual que hoy) | Vol. histórica de 20 sesiones; persistencia del régimen (mañana sigue el de hoy) | EWMA(0.94) |
| Notebook | [notebooks/EDA_ml_forecasting.ipynb](notebooks/EDA_ml_forecasting.ipynb) | [notebooks/EDA_msgarch.ipynb](notebooks/EDA_msgarch.ipynb) | [notebooks/EDA_volatility.ipynb](notebooks/EDA_volatility.ipynb) |
| Lógica | [src/ml_reporting.py](src/ml_reporting.py) | [src/markov_reporting.py](src/markov_reporting.py) | [src/volatility_reporting.py](src/volatility_reporting.py) |
| Script | [scripts/generate_ml_reports.py](scripts/generate_ml_reports.py) | [scripts/generate_markov_reports.py](scripts/generate_markov_reports.py) | [scripts/generate_volatility_reports.py](scripts/generate_volatility_reports.py) |
| Reportes | [output/ml/](output/ml/) | [output/markov/](output/markov/index.html) | [output/volatility/](output/volatility/index.html) |
| Informe de auditoría | [docs/auditoria_modelos_shadow.md](docs/auditoria_modelos_shadow.md) | [docs/auditoria_markov.md](docs/auditoria_markov.md) | [docs/auditoria_volatilidad.md](docs/auditoria_volatilidad.md) |

Las tres ramas comparten la conexión a la base de datos, `query_db` y el estilo de los gráficos, que viven en [src/common.py](src/common.py).

## Análisis de Modelos (ML Shadow)

El análisis de Machine Learning responde cuatro preguntas para cada activo:

1. **Rendimiento:** ¿el modelo le gana a un *random walk*?
2. **Drift:** ¿su error crece con el tiempo? ¿Es deterioro del modelo o un cambio de volatilidad del mercado?
3. **Sesgo:** ¿sobreestima o subestima sistemáticamente? ¿Están bien calibrados sus intervalos q05–q95?
4. **Variables:** ¿qué variables mueven sus predicciones? ¿Hay señal que no está capturando?

También audita la salud del pipeline: forecasts evaluados, pendientes o perdidos, y días sin datos.

📄 **Informe completo de hallazgos y limitaciones:** [docs/auditoria_modelos_shadow.md](docs/auditoria_modelos_shadow.md)

> **Lectura obligatoria antes de usar las cifras:** el informe documenta tres limitaciones de los datos. La tabla de estados solo tiene registros `PENDING`, hay un solo modelo por activo y la relevancia de variables es una correlación, no una importancia real. Ver la [sección 4 del informe](docs/auditoria_modelos_shadow.md#4-limitaciones-de-los-datos).

### Reportes de ML (`output/ml/`)

| Reporte | Contenido |
| --- | --- |
| [heatmap_mape_activo_modelo.html](output/ml/heatmap_mape_activo_modelo.html) | MAPE por activo × modelo, con el benchmark *random walk* |
| [drift_error_por_activo.html](output/ml/drift_error_por_activo.html) | Evolución del error en el tiempo, con selector de activo |
| [reportes_por_activo/index.html](output/ml/reportes_por_activo/index.html) | Índice de los dashboards por activo, con modelo campeón, MAPE, skill y veredicto de drift |
| `reportes_por_activo/<TICKER>.html` | Dashboard **"Análisis de Modelos Machine Learning - Activo: `<TICKER>`"** |

Cada dashboard por activo reúne:

- indicadores clave y veredictos de rendimiento, drift, sesgo y señal no capturada;
- una figura combinada (`make_subplots`) con tres paneles: **predicción vs realidad** con su sesgo, **evolución del error (drift)** frente al *random walk* y **top 10 variables correlacionadas** (aproximación a la importancia).

La [guía de uso de los reportes](docs/auditoria_modelos_shadow.md#5-guía-de-uso-de-los-reportes) explica cómo leer cada uno.

## Análisis de Modelos (Markov)

El análisis de Markov audita dos modelos por activo:

1. **Volatilidad (MSGARCH):** ¿la σ pronosticada se parece a la realizada? ¿Está calibrada, con media de r²/σ² ≈ 1 y ~5 % de días fuera de ±1.96σ? ¿Mejora a la volatilidad histórica de 20 sesiones según la pérdida QLIKE? ¿Anticipa los cambios entre LOW_VOL y HIGH_VOL?
2. **Régimen de precios:** ¿qué tan bien predice BEAR/NORMAL/BULL? ¿Aporta algo sobre repetir el régimen de hoy?

📄 **Informe completo de hallazgos y limitaciones:** [docs/auditoria_markov.md](docs/auditoria_markov.md)

**Hallazgos principales** (ejecución del 2026-12-10):

- El modelo de régimen de precio **nunca pronostica un cambio de régimen**: su exactitud (94.7 %) es idéntica a la persistencia y anticipó 0 de 18 cambios reales.
- MSGARCH **subestima la volatilidad** en ORCL, QQQ y SPY (16.7 %, 12.5 % y 8.3 % de días fuera de ±1.96σ frente al 5 % esperado) y no mejora de forma significativa a la volatilidad histórica en ningún activo. En META es significativamente peor (p = 0.03).

> **Limitación importante:** el régimen "realizado" con el que se evalúan ambos modelos es el posterior filtrado **del propio modelo** en la sesión siguiente, no una etiqueta externa de mercado. Una exactitud alta mide consistencia del modelo consigo mismo, no capacidad de anticipar el mercado. Por eso el análisis compara siempre contra la persistencia. Ver la [sección 4 del informe](docs/auditoria_markov.md#4-limitaciones).

### Reportes de Markov (`output/markov/`)

| Reporte | Contenido |
| --- | --- |
| [index.html](output/markov/index.html) | Tablas resumen por activo: calibración, comparación con la vol. histórica, exactitud vs persistencia |
| [vol_pronosticada_vs_realizada.html](output/markov/vol_pronosticada_vs_realizada.html) | σ pronosticada vs volatilidad realizada y benchmark, con selector de activo |
| [vol_calibracion_por_activo.html](output/markov/vol_calibracion_por_activo.html) | Media r²/σ² y % de días fuera de ±1.96σ por activo |
| [vol_probabilidad_regimen.html](output/markov/vol_probabilidad_regimen.html) | P(LOW_VOL)/P(HIGH_VOL) pronosticadas en el tiempo, régimen realizado y fallos |
| [regimen_precio_matriz_confusion.html](output/markov/regimen_precio_matriz_confusion.html) | Matriz pronosticado × realizado (todos o por activo) |
| [regimen_precio_vs_persistencia.html](output/markov/regimen_precio_vs_persistencia.html) | Exactitud del modelo vs persistencia, clase mayoritaria y exactitud balanceada |
| [regimen_precio_timeline.html](output/markov/regimen_precio_timeline.html) | Régimen vigente, pronosticado y realizado por sesión, más las probabilidades, con selector de activo |
| [reportes_por_activo/index.html](output/markov/reportes_por_activo/index.html) | Índice de los dashboards por activo, con calibración, veredicto frente a la vol. histórica y exactitud de régimen |
| `reportes_por_activo/<TICKER>.html` | Dashboard **"Análisis de Modelos Markov - Activo: `<TICKER>`"** |

Cada dashboard por activo reúne:

- indicadores clave y veredictos de calibración, comparación con la volatilidad histórica, régimen de volatilidad y régimen de precio;
- una figura combinada (`make_subplots`) cuyos paneles comparten el eje de fechas: **volatilidad pronosticada vs realizada**, **probabilidad de régimen de volatilidad**, **timeline de régimen de precio** y **probabilidades BEAR/NORMAL/BULL**. AMZN y PLTR, sin modelo de régimen de precio, muestran solo los paneles de volatilidad.

La [guía de uso de los reportes](docs/auditoria_markov.md#5-guía-de-uso-de-los-reportes) explica cómo leer cada uno.

La tabla `markov.msgarch_shadow_t1` existe en el esquema pero quedó fuera del análisis porque no estaba en el alcance inicial.

## Análisis de Modelos (Volatilidad)

El análisis de Volatilidad audita, por activo, el **modelo campeón**: el seleccionado en la corrida de referencia de 10 años, entre 8 modelos GARCH/EGARCH/GJR-GARCH/EWMA. Lo compara con los retadores de 3 y 5 años y con el benchmark EWMA(0.94):

1. **Serie temporal:** ¿la volatilidad pronosticada se parece a la realizada?
2. **Error:** ¿cómo se distribuye? ¿Crece con el tiempo (drift)? ¿Es deterioro del modelo o un cambio de régimen?
3. **Sesgo y bandas:** ¿sobreestima o subestima? ¿El retorno del horizonte cae dentro de la banda ±1.96σ?
4. **Modelos:** ¿algún modelo le gana al EWMA en la pérdida QLIKE?

📄 **Informe completo de hallazgos y limitaciones:** [docs/auditoria_volatilidad.md](docs/auditoria_volatilidad.md)

**Hallazgos principales** (ejecución del 2026-12-10, horizonte de 5 sesiones):

- El campeón mejora al EWMA en 14 de 15 activos, pero solo de forma significativa en QQQ (p = 0.02).
- **Subestima la volatilidad en 7 de 15 activos** (AVGO, GOOGL, META, NVDA, QQQ, SMH, SPY), y la subestimación crece con el horizonte (RV/σ² global de 1.11 a 1 sesión y de 1.58 a 20). AAPL es el único que sobreestima claramente.
- El mayor error lo tiene NVDA (33 pp anualizados), explicado casi por completo por el episodio del 20–23 de noviembre.

> **Limitación importante:** `volatility.forecast_history` guarda solo pronósticos. La **volatilidad realizada se reconstruye** con los retornos diarios: `extra_metrics.daily_return` y, para BAP, EPU, NVDA, QQQ y SPY, los retornos del esquema `markov`. Las **bandas ±1.96σ son implícitas**, derivadas de `forecast_variance`. Ver la [sección 4 del informe](docs/auditoria_volatilidad.md#4-limitaciones).

### Reportes de Volatilidad (`output/volatility/`)

| Reporte | Contenido |
| --- | --- |
| [index.html](output/volatility/index.html) | Tabla resumen por activo: modelo campeón, MAE, sesgo, calibración, excedencias, comparación con el EWMA y drift |
| [vol_pronosticada_vs_realizada.html](output/volatility/vol_pronosticada_vs_realizada.html) | Volatilidad anualizada del campeón, EWMA y retadores vs la realizada, con selector de activo |
| [error_distribucion_por_activo.html](output/volatility/error_distribucion_por_activo.html) | Distribución (cajas) del error de cada activo |
| [error_drift_por_activo.html](output/volatility/error_drift_por_activo.html) | Evolución del error en el tiempo frente al EWMA, con selector de activo |
| [calibracion_excedencias_por_horizonte.html](output/volatility/calibracion_excedencias_por_horizonte.html) | Mapas activo × horizonte de calibración RV/σ² y de excedencias ±1.96σ (*hit rate*) |
| [comparacion_modelos_qlike.html](output/volatility/comparacion_modelos_qlike.html) | ΔQLIKE de cada modelo frente al EWMA, por activo |
| [reportes_por_activo/index.html](output/volatility/reportes_por_activo/index.html) | Índice de los dashboards por activo |
| `reportes_por_activo/<TICKER>.html` | Dashboard **"Análisis de Volatilidad - Activo: `<TICKER>`"** |

Cada dashboard por activo reúne:

- indicadores clave y veredictos de sesgo, calibración, comparación con el EWMA y drift;
- una figura combinada (`make_subplots`) con tres paneles: **volatilidad pronosticada vs realizada**, **error en el tiempo** y **distribución del error por horizonte**.

La [guía de uso de los reportes](docs/auditoria_volatilidad.md#5-guía-de-uso-de-los-reportes) explica cómo leer cada uno.

## Estructura del proyecto

```text
Frontend_S/
├── notebooks/
│   ├── EDA_ml_forecasting.ipynb   # Exploración de la auditoría ML (usa src/ml_reporting.py)
│   ├── EDA_msgarch.ipynb          # Exploración de la auditoría Markov (usa src/markov_reporting.py)
│   └── EDA_volatility.ipynb       # Exploración de la auditoría de Volatilidad (usa src/volatility_reporting.py)
├── src/
│   ├── __init__.py
│   ├── common.py                  # Compartido: conexión (.env), query_db, tipos y estilo de gráficos
│   ├── ml_reporting.py            # Rama ML: carga, métricas, figuras Plotly y exportación
│   ├── markov_reporting.py        # Rama Markov: carga, métricas, figuras Plotly y exportación
│   └── volatility_reporting.py    # Rama Volatilidad: carga, vol. realizada, métricas, figuras y exportación
├── scripts/
│   ├── generate_ml_reports.py     # Genera output/ml/ desde la terminal
│   ├── generate_markov_reports.py # Genera output/markov/ desde la terminal
│   └── generate_volatility_reports.py # Genera output/volatility/ desde la terminal
├── docs/
│   ├── auditoria_modelos_shadow.md  # Informe técnico de la auditoría ML
│   ├── auditoria_markov.md          # Informe técnico de la auditoría Markov
│   └── auditoria_volatilidad.md     # Informe técnico de la auditoría de Volatilidad
├── output/
│   ├── ml/                        # Reportes de los modelos de Machine Learning
│   │   ├── heatmap_mape_activo_modelo.html
│   │   ├── drift_error_por_activo.html
│   │   └── reportes_por_activo/   # Un dashboard por activo + index.html
│   ├── markov/                    # Reportes de los modelos de Markov (MSGARCH y régimen de precio)
│   │   ├── index.html
│   │   ├── vol_*.html, regimen_precio_*.html
│   │   └── reportes_por_activo/   # Un dashboard por activo + index.html
│   └── volatility/                # Reportes de los modelos de Volatilidad (volatility.forecast_history)
│       ├── index.html
│       ├── vol_*.html, error_*.html, calibracion_*.html, comparacion_*.html
│       └── reportes_por_activo/   # Un dashboard por activo + index.html
├── .env                           # Credenciales de la base de datos (no versionar)
└── requirements.txt               # Dependencias de Python
```

Los notebooks y los scripts **no duplican código**: cada par importa su módulo de `src/`, así que producen exactamente los mismos resultados. Si cambias una métrica o un gráfico, cámbialo en el módulo.

## Cómo ejecutar el análisis

### 1. Requisitos

- Python 3.11 o superior (el proyecto usa 3.13)
- Acceso de lectura a la base de datos PostgreSQL con los esquemas `ml_forecasting`, `markov` y `volatility`

### 2. Credenciales: archivo `.env`

Crea un archivo `.env` en la raíz del proyecto con estas variables:

```dotenv
DB_HOST=<host>
DB_PORT=5432
DB_NAME=<nombre_base_de_datos>
DB_USER=<usuario>
DB_PASS=<contraseña>
```

Los scripts y los notebooks se detienen con un mensaje claro si falta alguna variable. **No subas el `.env` a ningún repositorio.**

### 3. Dependencias

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Opción A — Generar los reportes desde la terminal (recomendado)

Desde la raíz del proyecto, con el entorno `.venv` activado:

```bash
python scripts/generate_ml_reports.py       # → output/ml/
python scripts/generate_markov_reports.py   # → output/markov/
python scripts/generate_volatility_reports.py  # → output/volatility/
```

Cada script consulta PostgreSQL, recalcula todo el análisis por activo, muestra un resumen de diagnóstico y sobrescribe los HTML de su carpeta.

| Opción | ML | Markov | Volatilidad | Efecto |
| --- | :---: | :---: | :---: | --- |
| `--offline` | ✓ | ✓ | ✓ | Incrusta plotly.js en cada HTML para verlos sin internet (unos 4.5 MB por archivo) |
| `--output-dir <carpeta>` | ✓ | ✓ | ✓ | Escribe en otra carpeta |
| `--env-file <ruta>` | ✓ | ✓ | ✓ | Usa otro archivo de credenciales (por defecto el `.env` de la raíz) |
| `--quiet` | ✓ | ✓ | ✓ | Muestra solo advertencias y errores |
| `--tickers NVDA ORCL` | ✓ | ✓ | ✓ | Genera solo los dashboards de esos activos |
| `--horizon {1,5,10,20}` | — | — | ✓ | Horizonte en sesiones de los gráficos y dashboards (por defecto 5) |

Códigos de salida: `0` = todo bien; `1` = error de configuración o de datos (por ejemplo, falta el `.env` o no hay conexión); `2` = algún reporte falló y los demás se generaron. Esto permite programarlos, por ejemplo con el Programador de tareas de Windows o con cron.

### 5. Opción B — Explorar en los notebooks

Abre el notebook de la rama que quieras, selecciona el kernel del entorno `.venv` y ejecuta todas las celdas (*Run All*):

- **[EDA_ml_forecasting.ipynb](notebooks/EDA_ml_forecasting.ipynb):** perfil del esquema `ml_forecasting`, salud del pipeline, campeón por activo, drift, sesgo, variables, vista previa del dashboard y exportación a `output/ml/`.
- **[EDA_msgarch.ipynb](notebooks/EDA_msgarch.ipynb):** Fase 1 de *data profiling* del esquema `markov` (columnas, muestras, categorías y verificación de unidades), volatilidad pronosticada vs realizada, probabilidad de régimen, matriz de confusión, timeline de regímenes, vista previa del dashboard por activo y exportación a `output/markov/`.
- **[EDA_volatility.ipynb](notebooks/EDA_volatility.ipynb):** Fase 1 de *data profiling* de `volatility.forecast_history` (columnas, muestra, estructura de corridas, modelos y horizontes, unidades y claves del `jsonb`), serie pronosticada vs realizada, distribución y drift del error, calibración y excedencias por horizonte, comparación de modelos, vista previa del dashboard y exportación a `output/volatility/`.

**Notas:**

- Si un esquema cambia, ajusta los nombres de columna en las constantes `COL_*` del módulo correspondiente: [src/ml_reporting.py](src/ml_reporting.py), [src/markov_reporting.py](src/markov_reporting.py) o [src/volatility_reporting.py](src/volatility_reporting.py). La Fase 1 de cada notebook muestra los nombres reales.
- Los hallazgos de los informes ([ML](docs/auditoria_modelos_shadow.md), [Markov](docs/auditoria_markov.md) y [Volatilidad](docs/auditoria_volatilidad.md)) corresponden a la ejecución del 2026-12-10. Si vuelves a generar los reportes con datos nuevos, actualiza también el informe de esa rama.
