# Auditoría de modelos de forecasting en entorno shadow

| | |
|---|---|
| **Fecha del informe** | 2026-12-10 |
| **Datos auditados** | Esquema `ml_forecasting` (PostgreSQL), forecasts con fecha objetivo entre 2026-10-07 y 2026-12-09 |
| **Activos** | AAPL, BAP, GOOGL, META, MSFT, NVDA, ORCL |
| **Fuente reproducible** | [`src/ml_reporting.py`](../src/ml_reporting.py), ejecutable con [`scripts/generate_ml_reports.py`](../scripts/generate_ml_reports.py) o explorable en [`notebooks/EDA_ml_forecasting.ipynb`](../notebooks/EDA_ml_forecasting.ipynb) |
| **Reportes** | [`output/ml/`](../output/ml/) y [`output/ml/reportes_por_activo/`](../output/ml/reportes_por_activo/index.html) |

> Todas las cifras de este documento salen de la ejecución del notebook del 2026-12-10. Si se vuelve a ejecutar con datos nuevos, las cifras cambiarán y este documento deberá actualizarse.

---

## 1. Resumen ejecutivo

**Alcance.** Se auditaron los 7 modelos que hoy predicen en *shadow* el precio de cierre del día siguiente (t+1) de 7 acciones, uno por activo. Para cada activo se midieron cuatro cosas: si el modelo le gana a un benchmark trivial, si su error crece con el tiempo (drift), si sobreestima o subestima de forma sistemática (sesgo) y qué variables mueven sus predicciones. También se revisó la salud del pipeline que registra y evalúa los forecasts.

**Conclusión general.** **En este periodo, ningún modelo aporta una mejora demostrable sobre un *random walk*** (suponer que mañana el precio cierra igual que hoy).

- **Rendimiento:** 6 de 7 activos tienen un error igual o peor que el benchmark. El único que lo supera, ORCL, lo hace por un margen pequeño (+1.6 %) que no es estadísticamente significativo.
- **Drift:** no hay evidencia de deterioro propio de ningún modelo. Donde el error crece (NVDA, MSFT), crece igual que el del benchmark, lo que apunta a un mercado más volátil y no a un modelo degradado.
- **Sesgo:** ningún modelo tiene sesgo estadísticamente significativo. Sí hay un patrón consistente: los intervalos de predicción fallan más por la cola baja. En ORCL y NVDA el precio real cayó por debajo del límite inferior (q05) en el 19 % y el 16 % de los días, frente al 5 % esperado. Los modelos subestiman el riesgo de caída.
- **Pipeline:** solo el **38 %** de los forecasts está formalmente evaluado y el **15 %** no tiene rastro de evaluación ni de estado pendiente. No hubo caídas masivas del sistema.

**Recomendaciones principales**

1. No promover ningún modelo a producción con base en este periodo. Antes hay que acumular más historia (sobre todo ORCL, con 26 observaciones) y repetir la comparación contra el *random walk*.
2. Recalibrar los intervalos de predicción, especialmente la cola baja de ORCL y NVDA.
3. Revisar el pipeline de evaluación: estados `PENDING` desactualizados, forecasts sin rastro, y verificación de eventos corporativos pendiente. La caída y recuperación de precio del 2026-11-20 en NVDA y ORCL ya se verificó como un evento real de mercado (sección 4.4): no requiere corrección de datos, pero sí tenerla presente al leer el drift y las rupturas de esos dos activos.
4. Para ORCL, evaluar si incorporar momentum de 10 y 20 días: es la única señal detectada que el modelo no está capturando.

---

## 2. Metodología

### 2.1 Datos y construcción del valor real

Se usaron las 4 tablas del esquema `ml_forecasting`:

| Tabla | Uso en la auditoría |
|---|---|
| `ml_shadow_forecasts` | Predicción puntual (`predicted_price`, q50), intervalo q05–q95, modelo y versión |
| `ml_shadow_evaluations` | Valor real oficial (`actual_close_t1`) y error registrado |
| `ml_shadow_evaluation_status` | Estado y motivo de los forecasts no evaluados |
| `ml_shadow_features` | Valores de las variables de entrada (`feature_values`, jsonb) |

El valor real de cada forecast se toma de `ml_shadow_evaluations` cuando existe (107 forecasts). Cuando no existe, **se reconstruye** con el `close_t` que el mismo activo registró en su fecha objetivo (168 forecasts). En los 107 casos donde coexisten ambas fuentes, la diferencia es exactamente 0, lo que valida la reconstrucción. El error recalculado también coincide exactamente con el `forecast_error` de la base de datos. En total se auditaron **275 forecasts con valor real**: 212 originales y 63 backfills retrospectivos.

### 2.2 Rendimiento: comparación contra un *random walk*

Cada activo tiene un solo modelo, así que el rendimiento no se compara entre modelos sino contra un **benchmark *random walk***, que predice para mañana el cierre de hoy (`close_t`). Es el estándar mínimo en forecasting de precios: un modelo que no le gana no aporta valor predictivo.

| Métrica | Definición | Lectura |
|---|---|---|
| **MAPE** | Media de \|real − predicción\| / real × 100 | Error porcentual medio; menor es mejor |
| **Skill vs RW** | 1 − MAE<sub>modelo</sub> / MAE<sub>random walk</sub> | > 0: el modelo supera al benchmark |
| **Test de Wilcoxon pareado** | Compara día a día \|error\| del modelo vs del benchmark | p < 0.05: la diferencia no es ruido |
| **Cobertura q05–q95** | % de días en que el real cae dentro del intervalo | El objetivo es 90 % |
| **Acierto direccional** | % de días en que el modelo acierta si el precio sube o baja | 50 % equivale a lanzar una moneda |

Las versiones de modelo con menos de 10 forecasts realizados se excluyen del cálculo del campeón porque su MAPE es inestable. Son GOOGL `lightgbm v1.2 · 1d2af571` (n = 2) y NVDA `naive v1` (n = 1).

### 2.3 Drift: evolución del error en el tiempo

Para cada activo se evaluó si el error porcentual crece con el tiempo:

- **Tendencia:** correlación de Spearman entre el error y la fecha, más una pendiente de Theil-Sen (robusta a valores extremos), expresada en puntos porcentuales cada 30 días.
- **Comparación por mitades:** MAPE de la primera mitad del periodo frente a la segunda (test de Mann-Whitney).
- **Separación régimen vs modelo:** se repite el test sobre el *exceso* de error del modelo respecto al benchmark (APE<sub>modelo</sub> − APE<sub>RW</sub>).
  - Si el error crece pero el exceso no, el mercado se volvió más difícil para todos: es un **cambio de régimen**.
  - Solo cuando crece el exceso se trata de **deterioro propio del modelo**.

### 2.4 Sesgo

- **Error medio (ME)** = promedio de (real − predicción). Si ME > 0 el modelo **subestima**; si ME < 0, **sobreestima**.
- **Significancia:** t-test de una muestra sobre el error porcentual (H₀: ME = 0).
- **Asimetría del intervalo:** % de días con el real por debajo de q05 frente a por encima de q95. El objetivo es 5 % en cada cola.

### 2.5 Relevancia de variables (aproximación por correlación)

La tabla de features guarda **valores**, no importancias, así que la relevancia se aproximó sin acceder al modelo, con dos medidas por activo:

1. **Sensibilidad de la predicción:** \|ρ de Spearman\| entre cada variable y el retorno predicho (`predicted_return_q50`). Indica a qué variables reacciona la salida del modelo.
2. **Señal no capturada:** \|ρ\| entre cada variable y el error (real − predicción). Una variable correlacionada con el error contiene información que el modelo no usa.

Como se prueban ~50 variables por activo, los p-valores se corrigieron por comparaciones múltiples (Benjamini-Hochberg). Una variable se considera relevante solo si q < 0.10.

### 2.6 Salud del pipeline

Para cada forecast se reconstruyó su ciclo de vida cruzando las tres tablas:

- **Evaluada:** tiene fila en `ml_shadow_evaluations`.
- **Pendiente (con motivo):** solo tiene fila en `ml_shadow_evaluation_status`.
- **Sin rastro:** no está en ninguna de las dos.

Además se construyó un calendario de días hábiles por activo para detectar días sin forecast. Un día en que falta el forecast de ≥ 50 % de los activos se trata como caída masiva, salvo que falten todos, que indica feriado de mercado.

---

## 3. Hallazgos clave por activo

### 3.1 Tabla resumen

| Activo | Modelo (versión campeona) | n | MAPE modelo | MAPE RW | Skill vs RW | ¿Supera al RW? | Cobertura q05–q95 | Acierto direccional |
|---|---|---:|---:|---:|---:|:---:|---:|---:|
| AAPL | gradient_boosting v1.3 | 42 | 1.05 % | 1.04 % | −0.4 % | ❌ | 95.2 % | 47.6 % |
| BAP | historical_mean v1.0 *(benchmark)* | 30 | 1.71 % | 1.69 % | −1.1 % | ❌ | 86.7 % | 46.7 % |
| GOOGL | lightgbm v1.2 · cd28037e | 43 | 2.03 % | 2.00 % | −1.6 % | ❌ | 86.0 % | 51.2 % |
| META | gradient_boosting v1.2 | 44 | 2.22 % | 2.15 % | −3.6 % | ❌ (p = 0.053) | 81.8 % | 36.4 % |
| MSFT | ewma_baseline v1.0 *(benchmark)* | 42 | 1.69 % | 1.69 % | −0.2 % | ❌ | 85.7 % | 45.2 % |
| NVDA | naive v1.1 *(es el propio RW)* | 45 | 3.54 % | 3.54 % | 0.0 % | — | 82.2 % | n/a |
| ORCL | lightgbm_regularized v1.0 | 26 | 3.81 % | 3.87 % | **+1.6 %** | ✅ (no significativo, p = 0.105) | **73.1 %** | **69.2 %** |

| Activo | Drift (pendiente del error) | Veredicto de drift | Sesgo (ME %) | p sesgo | Rupturas bajo q05 / sobre q95 |
|---|---:|---|---:|---:|---|
| AAPL | +0.09 pp/30d | 🟡 Al alza, no significativa | −0.01 % | 0.97 | 0 % / 5 % |
| BAP | +0.31 pp/30d | 🟡 Al alza, no significativa | −0.16 % | 0.69 | 10 % / 3 % |
| GOOGL | +0.38 pp/30d | 🟡 Al alza, no significativa | −0.77 % | 0.11 | 9 % / 5 % |
| META | +0.24 pp/30d | 🟡 Al alza, no significativa | −0.50 % | 0.24 | 11 % / 7 % |
| MSFT | +0.58 pp/30d | 🟠 Crece igual que el RW (régimen) | −0.40 % | 0.23 | 7 % / 7 % |
| NVDA | +1.31 pp/30d | 🟠 Crece igual que el RW (régimen) | −1.47 % | 0.07 | **16 % / 2 %** |
| ORCL | −0.37 pp/30d | 🟢 Estable | −0.73 % | 0.45 | **19 % / 8 %** |

### 3.2 ¿El *random walk* les está ganando?

**Sí, en la mayoría de los activos.** El benchmark iguala o supera al modelo en 6 de 7 activos, y en ninguno la diferencia es estadísticamente significativa en ninguna dirección. Conviene separar dos grupos:

- **Modelos de machine learning (AAPL, GOOGL, META, ORCL).** Solo ORCL supera al benchmark (+1.6 %). META queda al borde de ser significativamente **peor** que el *random walk* (−3.6 %, p = 0.053) y además acierta la dirección del movimiento solo el 36 % de los días, peor que el azar. Es el caso más preocupante.
- **Modelos benchmark (BAP `historical_mean`, MSFT `ewma_baseline`, NVDA `naive`).** Son modelos de referencia, no de machine learning, y su resultado ≈ *random walk* es el esperado. En NVDA, `naive` **es** el *random walk*, así que su skill es 0 por construcción y su predicción de retorno es constante.

No existe un "campeón universal". Cada activo tiene su propio modelo entrenado, y aunque AAPL y META comparten algoritmo (`gradient_boosting`), son versiones y entrenamientos distintos.

### 3.3 ¿Hay drift?

**No hay drift atribuible a los modelos.**

- **NVDA:** el MAPE pasó de 2.17 % a 4.80 % entre la primera y la segunda mitad del periodo (p = 0.013). El error del *random walk* creció exactamente igual, así que es un **aumento de volatilidad de NVDA** (el precio cayó un 44 % en el periodo), no un deterioro del modelo. Parte de este aumento se debe al evento de mercado del 2026-11-20 descrito en la sección 4.4.
- **MSFT:** tendencia significativa (p = 0.036), con la misma explicación de régimen.
- **AAPL, BAP, GOOGL, META:** pendientes ligeramente positivas pero no significativas. Hay que vigilarlas cuando exista más historia.
- **ORCL:** estable. Su error es el más alto en niveles (3.8 %), pero no empeora.

### 3.4 ¿Hay sesgo?

**No hay sesgo estadísticamente significativo en ningún activo.** El error medio es negativo en los 7 (tienden a sobreestimar levemente). Esto es coherente con el periodo: entre el primer y el último cierre, NVDA cayó un 44 %, GOOGL un 19 %, ORCL un 17 %, MSFT un 14 % y META un 10 %; BAP quedó plana y AAPL subió un 5 %. En ningún caso el sesgo supera el umbral de significancia. NVDA es el más cercano (−1.47 %, p = 0.07). En AAPL el error medio es prácticamente cero (−0.01 %).

El hallazgo relevante está en los intervalos, no en el punto central: **los intervalos q05–q95 subestiman el riesgo de caída.** Las rupturas por la cola baja superan el 5 % esperado en 5 de 7 activos. Los casos más claros son:

- **ORCL:** cobertura del 73 % frente al 90 % objetivo; el 19 % de los días el precio cayó por debajo de q05.
- **NVDA:** 16 % de rupturas bajo q05.
- **META:** 11 % de rupturas bajo q05.

Solo AAPL está bien calibrado (95 % de cobertura).

### 3.5 Variables dominantes por activo

Las 53 variables disponibles son **técnicas**, derivadas de precio y volumen: retornos, volatilidad, medias móviles, MACD, volumen y osciladores. **No hay variables fundamentales.**

| Activo | Variables que más mueven la predicción | Interpretación |
|---|---|---|
| AAPL | `volatility_252d` (ρ = +0.46) | Solo 1 de las 10 primeras es significativa: la predicción de AAPL apenas reacciona a las variables, consistente con su skill ≈ 0. |
| BAP | `ema_ratio_200`, `sma_ratio_200` (ρ ≈ +0.72) | ⚠️ **Espurias por construcción.** `historical_mean` no consume variables; la correlación solo refleja que el benchmark sigue la tendencia del precio. |
| GOOGL | `macd_hist_pct` (−0.61), `parkinson_20d` (−0.53), volatilidades | Mezcla de tendencia y volatilidad: el modelo reduce su retorno esperado cuando sube la volatilidad. |
| META | `volume_sma_60` (+0.50), `macd_signal_pct` (−0.49), `momentum_20d` (−0.48) | Señal de reversión a la media (momentum negativo). Ver advertencia sobre su acierto direccional. |
| MSFT | `rolling_min_distance_20` (+0.72), medias móviles | ⚠️ **Espurias por construcción.** `ewma_baseline` no consume variables. |
| NVDA | — | Predicción constante: no reacciona a ninguna variable. |
| ORCL | `volume_change_1d` (+0.63), `volume_zscore_20` (+0.59), `volume_ratio_20` (+0.56) | El único modelo dominado por **volumen**. |

**Señal no capturada:** solo en **ORCL** hay variables que explican significativamente el error: `return_10d` y `return_20d` (ρ ≈ −0.64, q = 0.011). Su error se vuelve sistemáticamente negativo cuando hubo subidas recientes, es decir, sobreestima después de rachas alcistas. Es el candidato más claro para mejorar el modelo.

**Redundancia:** en varios activos las variables más relevantes son variantes casi idénticas de la misma idea (`sma_ratio_*` y `ema_ratio_*` en BAP y MSFT; `volatility_*` en AAPL). Cuentan como **una** señal, no como varias.

### 3.6 Salud del pipeline

| Estado del forecast | Forecasts | % |
|---|---:|---:|
| Evaluada | 107 | 38 % |
| Pendiente · `CORPORATE_ACTIONS_UNVERIFIED` | 114 | 40 % |
| Pendiente · `TARGET_NOT_AVAILABLE` (la fecha objetivo aún no llega; espera normal) | 19 | 7 % |
| **Sin rastro** (ni evaluada ni pendiente) | 42 | 15 % |
| **Total** | **282** | |

- **ORCL** está evaluado casi por completo (96 %). El resto de activos está entre el 33 % y el 38 %, salvo **BAP (6.5 %)**.
- Los 42 forecasts **sin rastro** se reparten de forma uniforme, 7 por activo en todos salvo ORCL, lo que sugiere una ventana del pipeline que no registró estados.
- **48 registros** siguen marcados `PENDING` en la tabla de estado aunque ya tienen evaluación. La tabla de estado no se actualiza al evaluar.
- **No hubo caídas masivas.** El único día hábil sin forecasts de ningún activo fue el 2026-11-26 (Thanksgiving, mercado de EE. UU. cerrado).

---

## 4. Limitaciones de los datos

Estas limitaciones condicionan cómo deben leerse los resultados. **Deben comunicarse junto con cualquier cifra de este informe.**

### 4.1 La tabla de estados solo contiene registros `PENDING`

`ml_shadow_evaluation_status` tiene 181 filas y todas son `PENDING`. No registra éxitos ni fallos explícitos, así que una vista de "éxitos vs fallos" construida solo con esa tabla mostraría un 100 % pendiente, lo cual es engañoso.

**Cómo se resolvió:** el "éxito" se infirió de la presencia del forecast en `ml_shadow_evaluations`, y los forecasts ausentes de ambas tablas se clasificaron como "sin rastro".

**Implicaciones:**
- No es posible distinguir un fallo real del pipeline de un retraso. Lo que aquí se llama "sin rastro" es una inferencia, no un estado registrado.
- Los estados `PENDING` no se actualizan al completarse la evaluación (48 casos), así que la tabla no es fiable como fuente única de la salud del sistema.

### 4.2 Un solo modelo por activo

Cada activo tiene un único modelo entrenado, con versiones menores en GOOGL y NVDA que no se solapan en el tiempo. **No hubo una competencia entre modelos sobre el mismo activo y el mismo periodo**, así que este informe no puede afirmar qué algoritmo es mejor para cada activo.

**Cómo se resolvió:** el rendimiento se midió contra un *random walk*. Esto responde si el modelo aporta valor, pero no si otro algoritmo lo haría mejor.

**Implicaciones:**
- Las comparaciones **entre activos** (por ejemplo, "ORCL tiene más error que AAPL") reflejan sobre todo la volatilidad de cada acción, no la calidad relativa de sus modelos.
- Tres de los siete "modelos" (`naive`, `historical_mean`, `ewma_baseline`) son benchmarks, no modelos de machine learning. En esos activos aún no se ha evaluado ningún modelo predictivo propiamente dicho.

### 4.3 La relevancia de variables es una correlación, no una importancia real

`ml_shadow_features` guarda **los valores** de las variables usadas en cada predicción, no la importancia que el modelo les asigna. No se tuvo acceso a los artefactos de los modelos (`feature_importances_`, valores SHAP).

**Cómo se resolvió:** la relevancia se aproximó con correlaciones de Spearman entre cada variable y la predicción.

**Implicaciones:**
- Una correlación alta **no prueba** que el modelo use esa variable. Puede ser un efecto indirecto a través de otra variable correlacionada, como ocurre con las medias móviles colineales. En los modelos benchmark, que no usan variables, todas las correlaciones son espurias por construcción.
- Un modelo puede depender de una variable de forma no monótona o en interacción con otras sin que aparezca en esta medida.
- Con 26 a 45 observaciones por activo, correlaciones por debajo de \|ρ\| ≈ 0.3 son indistinguibles del ruido.
- Para una importancia real se recomienda calcular SHAP sobre los artefactos de los modelos.

### 4.4 Otras limitaciones

- **Muestras pequeñas:** entre 26 (ORCL) y 45 forecasts realizados por activo, en unas 9 semanas. Varias conclusiones "no significativas" pueden deberse a falta de potencia estadística más que a ausencia de efecto.
- **Eventos corporativos sin verificar:** el 40 % de los forecasts está pendiente por `CORPORATE_ACTIONS_UNVERIFIED`. Para ellos el valor real se reconstruyó con `close_t` sin ajustar. Un split o dividendo no ajustado aparecería como un salto de precio que no se revierte. No se observó ese patrón, pero no se puede descartar por completo.
- **Backfills retrospectivos:** 63 de los 275 forecasts (23 %) son reconstrucciones retrospectivas (`RETROSPECTIVE_BACKFILL`), no predicciones registradas en tiempo real. Su comparabilidad con los originales no está verificada (`DESCRIPTIVE_UNVERIFIED_COMPARABILITY`). En el gráfico de drift se distinguen con marcador hueco.
- **Evento de mercado del 2026-11-20 (verificado):** NVDA cae un 14 % ese día y sube un 31.5 % el siguiente hábil (2026-11-23); ORCL hace lo mismo en las mismas fechas (−8.5 % y +12.3 %). Este movimiento quedó **verificado como real, y no como un cierre mal registrado**, al cruzar los datos con la rama de Volatilidad ([auditoria_volatilidad.md](auditoria_volatilidad.md), sección 3.3):
  - aparece en **dos fuentes distintas** de la base de datos: los retornos diarios de `volatility.forecast_history` (para ORCL, AVGO y SMH) y los del esquema `markov` (para NVDA);
  - afecta a la vez a **varios activos relacionados** con la misma forma de caída y rebote: AVGO (−13.0 % / +3.0 %), el ETF de semiconductores SMH (−11.2 % / +14.0 %) y, con menor intensidad, QQQ, SPY y GOOGL.

  Un error de cierre afectaría a un activo y a una fuente, no a un sector entero en dos fuentes. Se trata de un **evento de alta volatilidad en semiconductores y tecnología**. Por eso las métricas de NVDA y ORCL no se corrigieron: su aumento de MAPE, el drift de NVDA y las rupturas bajo q05 de ambos reflejan un riesgo real que los modelos no anticiparon. El contraste se hizo con fuentes internas; si se quiere una confirmación adicional, puede hacerse con un proveedor de precios externo.
- **Calendario de mercado:** la detección de días sin forecast usa días hábiles de lunes a viernes sin calendario de feriados. Los feriados aparecen como "faltan todos los activos" y se identifican como tales, pero no se excluyen automáticamente.

---

## 5. Guía de uso de los reportes

Los reportes de los modelos de Machine Learning se guardan en `output/ml/`. Los de los modelos de Markov van en la carpeta hermana `output/markov/` (ver [auditoria_markov.md](auditoria_markov.md)), de modo que los dos nunca se mezclen. Todos los títulos dicen explícitamente "Modelos Machine Learning".

Son archivos HTML interactivos (Plotly) que se abren con cualquier navegador. Por defecto cargan la librería gráfica desde internet; para verlos sin conexión, genéralos con `python scripts/generate_ml_reports.py --offline`.

### 5.1 `output/ml/` — vistas globales

| Archivo | Qué muestra | Cómo leerlo |
|---|---|---|
| [`heatmap_mape_activo_modelo.html`](../output/ml/heatmap_mape_activo_modelo.html) | MAPE por activo (filas) y modelo (columnas), más una columna con el benchmark *random walk* | Más claro = menos error. Compara cada celda con la columna del *random walk* de su fila: si el benchmark es más claro, el modelo no aporta valor. La forma casi diagonal confirma que cada activo tiene su propio modelo. |
| [`drift_error_por_activo.html`](../output/ml/drift_error_por_activo.html) | Evolución diaria del error porcentual de cada activo | Elige el activo en el menú desplegable (arriba a la derecha). Los puntos son el error diario (hueco = backfill). La línea de color es el error móvil del modelo, la gris discontinua la del *random walk* y la punteada la tendencia. El título muestra el veredicto. La opción "Todos" superpone los errores móviles de todos los activos. |

### 5.2 `output/ml/reportes_por_activo/` — un dashboard por activo

Empieza por [`index.html`](../output/ml/reportes_por_activo/index.html). Es una tabla con los 7 activos, su modelo campeón, MAPE, skill frente al *random walk* y veredicto de drift, con enlace a cada dashboard.

Cada dashboard (`AAPL.html`, `BAP.html`, `GOOGL.html`, `META.html`, `MSFT.html`, `NVDA.html`, `ORCL.html`) lleva el título **"Análisis de Modelos Machine Learning - Activo: `<TICKER>`"** y contiene, de arriba abajo:

1. **Avisos**, cuando aplican: si el modelo es un benchmark que no consume variables (BAP, MSFT, NVDA) o si hubo otras versiones del modelo con muestra demasiado pequeña para mostrarse.
2. **Indicadores clave:** MAPE del modelo y del *random walk*, skill, cobertura del intervalo q05–q95, acierto direccional y pendiente del error.
3. **Veredictos:** rendimiento frente al benchmark, drift, sesgo ("tiende a sobreestimar/subestimar…" con su significancia) y señal no capturada.
4. **Figura combinada de tres paneles:**
   - **Predicción vs realidad** (arriba, ancho completo) del modelo campeón: precio real (negro), predicción (línea discontinua), intervalo q05–q95 (zona sombreada) y días fuera del intervalo (✕ rojas). El título del panel resume el sesgo.
   - **Evolución del error (drift)** (abajo a la izquierda): error diario, error móvil del modelo frente al del *random walk* y tendencia.
   - **Top 10 variables correlacionadas** (abajo a la derecha): barras coloreadas por familia de variable. Las opacas son significativas y las tenues posibles espurias. Recuerda la limitación 4.3: es correlación, no importancia. Si la predicción es constante (NVDA), el panel lo indica en lugar de mostrar barras.

   Cada panel tiene su propia leyenda; al pasar el cursor se ven los valores de cada día.

### 5.3 Regenerar los reportes

Desde la raíz del proyecto, con el entorno `.venv` activado:

```bash
python scripts/generate_ml_reports.py
```

El script sobrescribe `output/ml/` con los datos vigentes en la base de datos sin necesidad de abrir Jupyter. Las opciones (`--offline`, `--tickers`, `--output-dir`…) están descritas en el [README](../README.md#4-opción-a--generar-los-reportes-desde-la-terminal-recomendado).

El notebook [`notebooks/EDA_ml_forecasting.ipynb`](../notebooks/EDA_ml_forecasting.ipynb) produce los mismos archivos en su sección 10, porque usa el mismo módulo. Además muestra vistas que no se exportan: la dona de salud del pipeline, el mapa de cobertura diaria, las cajas de error por activo y los paneles de variables con selector.
