# Auditoría de modelos de Volatilidad

| | |
|---|---|
| **Fecha del informe** | 2026-12-10 |
| **Datos auditados** | Tabla `volatility.forecast_history` (PostgreSQL): 87,188 pronósticos con fecha de origen entre 2026-08-20 y 2026-12-09 |
| **Activos** | AAPL, AMZN, AVGO, BAP, EPU, GOOGL, MELI, META, MSFT, NVDA, ORCL, PLTR, QQQ, SMH, SPY |
| **Fuente reproducible** | [`src/volatility_reporting.py`](../src/volatility_reporting.py), ejecutable con [`scripts/generate_volatility_reports.py`](../scripts/generate_volatility_reports.py) o explorable en [`notebooks/EDA_volatility.ipynb`](../notebooks/EDA_volatility.ipynb) |
| **Reportes** | [`output/volatility/`](../output/volatility/index.html) y [`output/volatility/reportes_por_activo/`](../output/volatility/reportes_por_activo/index.html) |
| **Informes hermanos** | [Machine Learning](auditoria_modelos_shadow.md) · [Markov](auditoria_markov.md) |

> Todas las cifras de este documento salen de la ejecución del 2026-12-10, con el **horizonte principal de 5 sesiones** salvo que se indique otro. Si se vuelve a ejecutar con datos nuevos o con otro `--horizon`, las cifras cambiarán y este documento deberá actualizarse.

---

## 1. Resumen ejecutivo

**Alcance.** Se auditaron los pronósticos de volatilidad de 15 activos: 12 acciones y 3 ETF (QQQ, SMH, SPY). Cada día y para cada activo se estiman tres corridas, cada una con 8 modelos de la familia GARCH y un EWMA, y se pronostica la volatilidad de las siguientes 1, 5, 10 y 20 sesiones. Se evaluó el **modelo campeón**, el seleccionado en la corrida de referencia de 10 años, contra la volatilidad realizada y contra el benchmark **EWMA(0.94)**.

**Conclusión general.** **El campeón le gana al EWMA en casi todos los activos, pero subestima la volatilidad en la mitad de ellos, y esa subestimación empeora cuanto más largo es el horizonte.**

- **Rendimiento:** el campeón mejora la pérdida QLIKE del EWMA en **14 de 15 activos**. La mejora solo es estadísticamente significativa en **QQQ** (p = 0.02). META es el único activo donde no mejora.
- **Sesgo:** **7 de 15 activos subestiman la volatilidad**: AVGO, GOOGL, META, NVDA, QQQ, SMH y SPY. Solo **AAPL la sobreestima** de forma clara, con un pronóstico medio del 25.6 % anual frente a un 19.8 % realizado. Ningún sesgo medio es significativo con la muestra disponible.
- **El horizonte importa:** la calibración global RV/σ² pasa de **1.11 a 1 sesión a 1.58 a 20 sesiones**. En 20 sesiones, QQQ, SMH, SPY y NVDA tienen una varianza realizada de más del doble de la pronosticada.
- **Bandas implícitas (±1.96σ):** las excedencias globales están cerca del 5 % esperado a 1, 5 y 10 sesiones (5.9 %, 4.8 % y 5.0 %), pero suben al **8.3 % a 20 sesiones**. Por activo, GOOGL (10.9 %), META (11.8 %) y SMH (9.5 %) superan el umbral del 8 % ya a 5 sesiones.
- **Mayor error absoluto:** NVDA (33.3 pp anualizados), ORCL (22.1 pp) y MELI (21.1 pp). **El error de NVDA se explica casi por completo por el episodio del 20–23 de noviembre** (ver 3.3). Sin esas dos sesiones, NVDA pasa de subestimar (RV/σ² = 1.98) a sobreestimar levemente (0.82).
- **Drift:** no hay deterioro propio de ningún modelo. En QQQ el error crece de forma significativa, pero igual que el del EWMA: es un cambio de régimen de mercado.

**Recomendaciones principales**

1. **Revisar la reversión a la media de los pronósticos multi-horizonte.** La subestimación crece con el horizonte en casi todos los activos. Es coherente con modelos estimados sobre 10 años que revierten demasiado rápido a una volatilidad de largo plazo inferior a la del periodo actual. Conviene comparar con la corrida de 3 o 5 años, que en 5 activos ya obtiene mejor QLIKE (3.5).
2. **Recalibrar SMH, QQQ, SPY y AVGO**, los cuatro con subestimación persistente en todos los horizontes y que no depende solo del 20-nov.
3. **Tratar el episodio del 20–23 de noviembre como el principal evento de riesgo del periodo** (caídas del 9 % al 14 % y rebotes del 12 % al 31 % en semiconductores y tecnología). Quedó verificado como un movimiento real al cruzar dos fuentes y varios activos (3.3). Ningún modelo lo anticipó, y es el caso de prueba natural para la recalibración.
4. **Registrar la volatilidad realizada y los retornos de todos los activos en la propia tabla.** Hoy se reconstruyen, y 5 activos dependen de otro esquema (4.1).

---

## 2. Metodología

### 2.1 Datos y estructura de la tabla

La Fase 1 del notebook descubrió esta estructura en `volatility.forecast_history`:

| Dimensión | Valores |
|---|---|
| **Corridas por activo y día** | 3 ventanas de estimación: 10 años (`CHAMPION_REFERENCE`; en PLTR, por historia corta, 5 años), 5 y 3 años (`CHALLENGER`) |
| **Modelos por corrida** | GARCH(1,1) Normal / Student-t / Skew-t, EGARCH(1,1) Student-t / Skew-t, GJR-GARCH(1,1) Student-t / Skew-t y EWMA(0.94); ARCH(5) solo en PLTR |
| **Horizontes** | 1, 5, 10 y 20 sesiones (calendario bursátil: los feriados se saltan) |
| **Modelo elegido** | `is_selected_model` marca uno por corrida y horizonte |
| **Unidades** | Decimal. `forecast_variance` es la varianza **acumulada** del horizonte (= h·σ²<sub>diaria</sub>); `forecast_annualized_volatility` = σ<sub>diaria</sub>·√252 |

**Series comparadas en la auditoría**

| Serie | Definición |
|---|---|
| **Campeón** | Modelo seleccionado de la corrida `CHAMPION_REFERENCE`. En todo el periodo fue EGARCH(1,1) Skew-t (647 de 1,013 días-activo) o EGARCH(1,1) Student-t (366); el EWMA nunca fue elegido |
| **Retador 3a / 5a** | Modelo seleccionado de las corridas `CHALLENGER` de 3 y 5 años |
| **Benchmark** | EWMA(0.94) de la corrida campeona, el equivalente al *random walk* del análisis de ML |

### 2.2 Reconstrucción de la volatilidad realizada

**La tabla no guarda la volatilidad realizada.** Se reconstruye para cada pronóstico con los retornos diarios de las sesiones de su horizonte:

1. **Retornos.** La fuente principal es `extra_metrics.daily_return`, el retorno del día de origen. Se validó contra el `close_t` del esquema ML, con una diferencia mediana de 0.00013. **Es un log-retorno en decimal, no un retorno simple** (ver la nota de abajo). En **BAP, EPU, NVDA, QQQ y SPY**, que no tienen `daily_return`, y en 9 días sueltos de otros activos, se usó `markov.msgarch_shadow_evaluations.realized_return`, convertido de log-% a retorno simple. En las 314 fechas donde coinciden ambas fuentes, la diferencia mediana es de 0.01 pp.
   > **Nota (2026-12-24, grafo de ontología).**
   > - **`ret` es log-retorno escalado.** El `ret` que guarda la fuente Volatilidad (`daily_return` de `forecast_history`) es un log-retorno en decimal. Coincide con ln(cierre/cierre previo) de los precios de ML, por ejemplo GOOGL 2026-10-29: −0.13515 frente a un retorno simple de −0.12641. También coincide con `realized_return/100` de Markov en 314 fechas.
   > - **En el grafo** se expone como `return_log_vol` en `:AssetDay` (antes se llamaba `return_simple`; se renombró porque el valor nunca fue un retorno simple), junto a `return_log_pct` (Markov, en %). La validación V7 los compara directamente: \|return_log_pct/100 − return_log_vol\| > 5 pb.
   > - **Las 46 filas de V7 son diferencias reales de fuente**, no errores del grafo: 7 tickers desde 2026-11-03. Las mismas fechas se repiten en casi todos los tickers (11-03, 11-27 y 12-08), lo que apunta a días puntuales del pipeline de Volatilidad. Quedan pendientes de investigar por el equipo de datos. El detalle de cada fila (los dos retornos y la diferencia) está en `validation.json` → `issues` con `code = "V7"`. Lista al 2026-12-24:
   >
   > La tabla de abajo corresponde al corte del 2026-12-24 (46 filas). El conteo actualizado está en `validation.json` de la última corrida.
   >
   > | Ticker | Filas | Fechas (2026) |
   > | --- | ---: | --- |
   > | AAPL | 7 | 11-03, 11-05, 11-10, 11-27, 12-01, 12-07, 12-22 |
   > | AMZN | 6 | 11-03, 11-05, 11-27, 12-07, 12-08, 12-10 |
   > | GOOGL | 5 | 11-03, 11-12, 11-27, 12-01, 12-08 |
   > | META | 10 | 11-03, 11-05, 11-10, 11-13, 11-27, 12-01, 12-08, 12-14, 12-22, 12-23 |
   > | MSFT | 8 | 11-03, 11-05, 11-10, 11-12, 11-27, 12-01, 12-08, 12-22 |
   > | ORCL | 5 | 11-03, 11-05, 11-27, 12-08, 12-22 |
   > | PLTR | 5 | 11-13, 11-27, 12-08, 12-22, 12-23 |
   >
   > - **Efecto en el respaldo de Markov.** Como `load_returns()` convierte el respaldo de Markov a retorno simple con `expm1`, en BAP, EPU, NVDA, QQQ y SPY la serie usada para la RV es simple, mientras que en el resto es log. La diferencia es de orden r²/2: no cambia los resultados de este informe, pero se documenta.
2. **Varianza realizada:** RV = Σ r² de las sesiones del horizonte. Si falta alguna sesión, se escala a h sesiones. El pronóstico se evalúa solo si el horizonte ya terminó y hay retorno en al menos el 80 % de sus sesiones. Así quedan 2,881 de 4,052 pronósticos del campeón: 820, 777, 706 y 578 por horizonte.
3. **Volatilidad realizada anualizada:** √(RV/h·252) / c(n). El factor c(n) = √(2/n)·Γ((n+1)/2)/Γ(n/2) **corrige el sesgo de Jensen**: la raíz de una suma de pocos r² subestima σ, aproximadamente un 20 % con 1 sesión y un 5 % con 5. Sin la corrección, todos los activos parecerían "sobreestimar" a horizontes cortos.

### 2.3 Métricas

| Métrica | Definición | Lectura |
|---|---|---|
| **Error** | Vol. pronosticada − vol. realizada, en pp anualizados | **> 0 sobreestima**, < 0 subestima |
| **MAE** | Media del \|error\| | Magnitud típica del error |
| **Calibración RV/σ²** | Media de la varianza realizada / pronosticada | Ideal 1. **> 1 subestima**. Rango aceptado 0.80–1.25 (mismo criterio que Markov) |
| **Excedencias** | % de horizontes con \|retorno acumulado\| > 1.96·σ<sub>h</sub> | Ideal ≈ 5 %. Problema si > 8 %. *Hit rate* = 100 % − excedencias |
| **QLIKE** | ln σ² + RV/σ² | Pérdida estándar para volatilidad; menor es mejor |
| **ΔQLIKE** | QLIKE<sub>campeón</sub> − QLIKE<sub>EWMA</sub> | < 0: el campeón es mejor |

**Bandas.** La tabla **no trae intervalos de confianza**. La banda ±1.96σ es **implícita**, derivada de `forecast_variance`, y supone normalidad del retorno acumulado.

**Tests sobre orígenes no solapados.** Dos pronósticos de 5 sesiones hechos en días consecutivos comparten 4 sesiones, así que sus errores no son independientes. Por eso los p-valores se calculan sobre una submuestra con un origen cada h sesiones:

- **Sesgo:** t-test del error.
- **Calibración:** t-test de RV/σ² = 1.
- **ΔQLIKE:** Wilcoxon pareado.
- **Drift:** Spearman.

Las medias descriptivas usan todos los orígenes.

### 2.4 Drift

Se mide como en el análisis de ML:

- **Tendencia del |error|:** pendiente de Theil-Sen, en pp cada 30 días.
- **Tendencia del exceso de error frente al EWMA:** la misma pendiente sobre (|error| del campeón − |error| del EWMA). Si crece el |error| pero no el exceso, es un **cambio de régimen**; si crece el exceso, es **deterioro propio** del modelo.

---

## 3. Hallazgos por activo

### 3.1 Tabla resumen (horizonte de 5 sesiones)

| Activo | n eval. | Vol. pronost. | Vol. realizada | Error medio | MAE campeón / EWMA | RV/σ² | Excedencias | Calibración | ΔQLIKE vs EWMA | p | Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| AAPL | 63 | 25.6 % | 19.8 % | **+5.8 pp** | 9.8 / 8.7 | **0.71** | 0.0 % | 🔵 Sobreestima | −0.089 | 0.22 | 🟡 Al alza, no signif. |
| AMZN | 63 | 34.7 % | 34.2 % | +0.5 pp | 11.5 / 12.3 | 1.04 | 0.0 % | 🟢 Calibrado | −0.035 | 0.50 | 🟡 Al alza, no signif. |
| AVGO | 63 | 49.1 % | 55.9 % | −6.9 pp | 15.0 / 16.2 | **1.26** | 3.2 % | 🟠 Subestima | −0.083 | 0.38 | 🟡 Al alza, no signif. |
| BAP | 28 | 32.5 % | 33.5 % | −1.0 pp | 8.9 / 10.1 | 1.09 | 3.6 % | 🟢 Calibrado | −0.073 | 0.84 | 🟡 Al alza, no signif. |
| EPU | 36 | 29.6 % | 30.7 % | −1.1 pp | 12.5 / 12.8 | 1.19 | 5.6 % | 🟢 Calibrado | −0.030 | 0.38 | 🟡 Al alza, no signif. |
| GOOGL | 64 | 37.1 % | 36.7 % | +0.5 pp | 15.5 / 16.3 | **1.31** | **10.9 %** | 🔴 Subestima (colas) | −0.484 | 0.84 | 🟡 Al alza, no signif. |
| MELI | 63 | 46.6 % | 42.2 % | +4.4 pp | 21.1 / 20.5 | 1.04 | 4.8 % | 🟢 Calibrado | −0.135 | 0.50 | 🟡 Al alza, no signif. |
| META | 68 | 43.5 % | 45.1 % | −1.6 pp | 17.1 / 17.2 | **1.28** | **11.8 %** | 🔴 Subestima (colas) | **+0.026** | 1.00 | 🟢 Estable |
| MSFT | 63 | 28.6 % | 27.1 % | +1.5 pp | 8.4 / 9.6 | 1.02 | 0.0 % | 🟢 Calibrado | −0.118 | 0.22 | 🟡 Al alza, no signif. |
| NVDA | 47 | 55.4 % | 69.5 % | **−14.1 pp** | **33.3** / 39.6 | **1.98** | 4.3 % | 🟠 Subestima (20-nov) | −0.989 | 0.28 | 🟡 Al alza, no signif. |
| ORCL | 64 | 69.1 % | 67.4 % | +1.8 pp | 22.1 / 20.1 | 1.05 | 3.1 % | 🟢 Calibrado | −0.023 | 0.84 | 🟡 Al alza, no signif. |
| PLTR | 17 | 70.4 % | 65.3 % | +5.1 pp | 21.0 / 20.6 | 0.89 | 0.0 % | 🟢 Calibrado | −0.072 | n/d | 🟡 Al alza, no signif. |
| QQQ | 44 | 29.2 % | 32.9 % | −3.7 pp | 11.8 / 14.1 | **1.38** | 6.8 % | 🟠 Subestima | −0.356 | **0.02** | 🟠 Crece igual que el EWMA (régimen) |
| SMH | 63 | 46.2 % | 54.6 % | −8.3 pp | 19.6 / 21.7 | **1.45** | **9.5 %** | 🔴 Subestima | −0.136 | 0.31 | 🟡 Al alza, no signif. |
| SPY | 31 | 22.2 % | 23.8 % | −1.5 pp | 10.3 / 11.8 | **1.43** | 3.2 % | 🟠 Subestima | −0.743 | 0.22 | 🟡 Al alza, no signif. |

🔴 = RV/σ² > 1.25 **y** excedencias > 8 % · 🟠 = solo RV/σ² fuera de rango · 🔵 = sobreestima. Las volatilidades son anualizadas.

### 3.2 ¿Qué activos tienen mayor error?

El error absoluto refleja sobre todo **lo volátil que es cada activo**: un activo con 70 % de volatilidad anual tiene errores en pp mayores que uno con 20 %, aunque el modelo sea igual de bueno.

- **NVDA (33.3 pp)** es el peor por amplio margen, y su error se concentra en el episodio del 20-nov (3.3).
- **ORCL (22.1 pp), PLTR (21.0 pp) y MELI (21.1 pp)** son los activos más volátiles del universo (65–70 % anual en ORCL y PLTR). En términos relativos están bien calibrados (RV/σ² entre 0.89 y 1.05).
- **Los menores errores** están en MSFT (8.4 pp), BAP (8.9 pp) y AAPL (9.8 pp).

Para comparar la calidad entre activos hay que usar la calibración RV/σ² y el ΔQLIKE, que son relativos al nivel de volatilidad, no el MAE.

### 3.3 ¿Sobreestima o subestima?

**Predomina la subestimación**: la volatilidad realizada fue mayor que la pronosticada.

| Patrón | Activos | Lectura |
|---|---|---|
| **Subestima de forma generalizada** | SMH, AVGO, QQQ, SPY | RV/σ² > 1.25 y error medio negativo. En SMH y AVGO se mantiene al quitar el 20-nov (1.15 y 1.16) |
| **Subestima las colas, acierta la semana típica** | GOOGL, META | Error medio ≈ 0 y mediana de RV/σ² < 1 (0.74 y 0.80), pero media de RV/σ² de 1.31 y 1.28 y **excedencias del 11–12 %**: los episodios extremos superan lo pronosticado |
| **Subestimación por un único episodio** | NVDA | RV/σ² = 1.98 con el 20–23 de noviembre y **0.82 sin él** |
| **Sobreestima** | AAPL | Pronóstico ≈ 6 pp por encima de lo realizado en todos los horizontes, sin excedencias: bandas demasiado anchas |
| **Bien calibrado** | AMZN, BAP, EPU, MELI, MSFT, ORCL, PLTR | RV/σ² entre 0.89 y 1.19 a 5 sesiones |

**El horizonte agrava la subestimación.** La calibración global sube con el horizonte, y las excedencias también, aunque solo a 20 sesiones:

| Horizonte | 1 sesión | 5 sesiones | 10 sesiones | 20 sesiones |
|---|---:|---:|---:|---:|
| RV/σ² global | 1.11 | 1.20 | 1.36 | 1.58 |
| Excedencias globales | 5.9 % | 4.8 % | 5.0 % | 8.3 % |

A 20 sesiones, NVDA (2.91), SPY (2.77), QQQ (2.26) y SMH (2.04) tienen una varianza realizada de más del doble de la pronosticada, y GOOGL llega al 24 % de excedencias. La explicación más probable es que los modelos, estimados sobre 10 años, **revierten demasiado rápido hacia una volatilidad de largo plazo menor que la del periodo actual**. Es una hipótesis: no se tuvo acceso a los parámetros de largo plazo de cada modelo.

**El episodio del 20–23 de noviembre.** El 20-nov caen NVDA (−14.0 %), AVGO (−13.0 %), SMH (−11.2 %) y ORCL (−8.9 %), y el 23-nov rebotan (+31.5 %, +3.0 %, +14.0 % y +11.6 %). Lo registran **dos fuentes distintas**: la tabla de volatilidad para AVGO, SMH y ORCL, y el esquema markov para NVDA. También aparece, con menor intensidad, en QQQ, SPY y GOOGL. Un error de cierre afectaría a un activo y a una fuente; aquí el mismo patrón aparece en un sector entero y en dos fuentes. Por eso se considera **verificado como un evento real de alta volatilidad** en semiconductores y tecnología, y las métricas no se corrigieron. Su efecto es grande:

| Activo | RV/σ² con el episodio | RV/σ² sin él | Error medio con / sin |
|---|---:|---:|---:|
| NVDA | 1.98 | 0.82 | −14.1 / +7.1 pp |
| SMH | 1.45 | 1.15 | −8.3 / −1.7 pp |
| QQQ | 1.38 | 1.18 | −3.7 / −0.1 pp |
| SPY | 1.43 | 1.20 | −1.5 / +1.8 pp |
| AVGO | 1.26 | 1.16 | −6.9 / −4.1 pp |

**Por régimen.** El campeón está mejor calibrado cuando el régimen vigente es LOW, HIGH o EXTREME (RV/σ² entre 1.07 y 1.12) que en NORMAL (1.30). Las subidas de volatilidad desde un régimen "normal" son las que más lo sorprenden.

### 3.4 ¿Hay drift?

**No hay deterioro propio de ningún modelo.**

- En 13 de 15 activos la tendencia del |error| es al alza pero **no significativa**. Esto es coherente con un mercado que se volvió más volátil hacia noviembre.
- **QQQ** es el único con tendencia significativa, y su error crece igual que el del EWMA: es un **cambio de régimen**, no un deterioro del modelo.
- **META** se mantiene estable.

### 3.5 ¿Algún modelo le gana al EWMA(0.94)?

- **El campeón supera al EWMA en 14 de 15 activos**, pero solo en QQQ la diferencia es significativa (p = 0.02). Las mayores mejoras medias, en NVDA (−0.99), SPY (−0.74), GOOGL (−0.48) y QQQ (−0.36), coinciden con los activos y periodos de saltos de volatilidad, donde el EWMA reacciona más lento.
- **META** es la excepción: ningún modelo de la familia EGARCH mejora al EWMA. En el heatmap de modelos solo las variantes GARCH(1,1) Student-t y Skew-t lo superan levemente (−0.03).
- **ORCL:** el EGARCH Student-t y el GARCH Normal son peores que el EWMA (+0.15 y +0.09). El campeón, EGARCH Skew-t, queda prácticamente empatado (−0.02).
- **Retadores:** la mejor serie en QLIKE es el campeón en 10 activos, el **retador de 5 años en 4** (AAPL, BAP, MELI y META) y el de 3 años en 1 (EPU). Las ventanas más cortas son competitivas, lo que es coherente con la hipótesis de reversión a la media de 3.3.
- **Estabilidad del campeón:** el modelo campeón casi nunca cambia. Solo AMZN alternó 6 veces entre EGARCH Skew-t y Student-t, y AVGO una vez.

---

## 4. Limitaciones

Estas limitaciones condicionan cómo deben leerse los resultados. **Deben comunicarse junto con cualquier cifra de este informe.**

### 4.1 La volatilidad realizada se reconstruye, no está en la tabla

`volatility.forecast_history` guarda solo pronósticos. La "realidad" se reconstruyó con retornos diarios:

- **10 activos** usan el `daily_return` de la propia tabla, validado contra precios del esquema ML.
- **5 activos (BAP, EPU, NVDA, QQQ, SPY)** dependen de `markov.msgarch_shadow_evaluations`, que empieza más tarde (entre el 28-sep y el 26-oct según el activo). Tienen menos pronósticos evaluables: 28 en BAP y 31 en SPY a 5 sesiones, frente a 63 o 64 en la mayoría.
- La auditoría de Volatilidad **depende del esquema markov**. Si ese esquema cambia o deja de estar disponible, esos 5 activos quedan sin evaluar; el módulo sigue funcionando con los otros 10.
- **Días sin retorno** (el 10-sep, el 24-nov y el 29-oct según el activo) se tratan escalando la varianza de las sesiones presentes. Un horizonte con menos del 80 % de sus sesiones no se evalúa.

### 4.2 No hay bandas de confianza en la tabla

Las excedencias usan una banda **implícita** ±1.96σ, derivada de `forecast_variance` y basada en normalidad. Los modelos con distribución Student-t o Skew-t implican colas más pesadas: su banda real al 95 % sería algo más ancha, y las excedencias medidas aquí son, si acaso, ligeramente pesimistas.

### 4.3 Horizontes solapados y muestras pequeñas

- Los pronósticos de días consecutivos comparten sesiones. Por eso los tests usan una submuestra no solapada, lo que **reduce mucho la potencia**: a 5 sesiones quedan 4–14 observaciones independientes por activo, y a 20 sesiones solo 1–3, así que no se calculan p-valores.
- Los resultados a 10 y 20 sesiones resumen **pocos episodios de mercado independientes**. El 20-nov, por ejemplo, entra en ~20 pronósticos de 20 sesiones de cada activo.
- Ningún sesgo ni diferencia frente al EWMA, salvo QQQ, es significativo. "No significativo" significa aquí sobre todo "poca evidencia", no "sin efecto".

### 4.4 Corrección de Jensen y supuesto de normalidad

La corrección c(n) de la volatilidad realizada supone retornos normales. Con colas pesadas, la corrección es aproximada y puede quedar un sesgo residual pequeño a 1 sesión. La calibración RV/σ², que trabaja en varianza, **no necesita esta corrección** y es la medida principal de sesgo del informe.

### 4.5 Otras limitaciones

- **Solo se audita el campeón en profundidad.** Los retadores y los 8 modelos de la corrida campeona se comparan solo por QLIKE (3.5).
- **La corrida `LONG_HISTORY_REFERENCE_IF_AVAILABLE`** (792 filas, solo PLTR, ventana de 10 años con historia parcial) no se incluyó en las series comparadas.
- **Episodio del 20–23 de noviembre:** verificado como evento real con fuentes internas (3.3). Con muestras tan cortas, un solo episodio domina las métricas de NVDA, SMH y AVGO; las tablas de 3.3 muestran las cifras con y sin él.

---

## 5. Guía de uso de los reportes

Los reportes de Volatilidad se guardan en `output/volatility/`, separados de los de ML (`output/ml/`) y Markov (`output/markov/`). Todos los títulos dicen explícitamente "Volatilidad".

Son archivos HTML interactivos (Plotly) que se abren con cualquier navegador. Por defecto cargan la librería gráfica desde internet; para verlos sin conexión, genéralos con `--offline`.

### 5.1 `output/volatility/`: vistas globales

Empieza por [`index.html`](../output/volatility/index.html), que contiene la tabla resumen por activo y los enlaces a todo lo demás.

| Archivo | Qué muestra | Cómo leerlo |
|---|---|---|
| [`vol_pronosticada_vs_realizada.html`](../output/volatility/vol_pronosticada_vs_realizada.html) | Vol. anualizada pronosticada vs realizada, con menú por activo | Negra = realizada; azul = campeón; gris discontinua = EWMA; retadores ocultos (actívalos en la leyenda); ✕ roja = excedencia. Cada punto está en su fecha de origen y compara con las sesiones siguientes. |
| [`error_distribucion_por_activo.html`](../output/volatility/error_distribucion_por_activo.html) | Cajas del error de cada activo, ordenadas por mediana | Sobre 0 = sobreestima, bajo 0 = subestima. Cajas largas = error inestable. |
| [`error_drift_por_activo.html`](../output/volatility/error_drift_por_activo.html) | Error diario, medias móviles del campeón y del EWMA y tendencia | El título muestra el veredicto de drift. Si las dos medias móviles se mueven juntas, el cambio es del mercado. |
| [`calibracion_excedencias_por_horizonte.html`](../output/volatility/calibracion_excedencias_por_horizonte.html) | Dos mapas activo × horizonte: RV/σ² y excedencias | Rojo = subestima o más excedencias de lo esperado; azul = sobreestima o menos; gris = calibrado. Es la vista más directa de "¿sobreestima o subestima?". |
| [`comparacion_modelos_qlike.html`](../output/volatility/comparacion_modelos_qlike.html) | ΔQLIKE de cada modelo frente al EWMA, por activo | Azul = mejor que el EWMA. ★ = modelo campeón más frecuente del activo. |

### 5.2 `output/volatility/reportes_por_activo/`: un dashboard por activo

Empieza por [`index.html`](../output/volatility/reportes_por_activo/index.html). Es una tabla con los 15 activos, su MAE, calibración y veredicto frente al EWMA, con enlace a cada dashboard.

Cada dashboard (`AAPL.html` … `SPY.html`) lleva el título **"Análisis de Volatilidad - Activo: `<TICKER>`"** y contiene, de arriba abajo:

1. **Avisos:** la volatilidad realizada y la banda son reconstruidas (4.1 y 4.2) y, en BAP, EPU, NVDA, QQQ y SPY, que los retornos vienen del esquema markov.
2. **Indicadores clave:** vol. pronosticada y realizada media, error medio (sesgo), MAE del campeón frente al EWMA, calibración RV/σ² y excedencias.
3. **Veredictos:** sesgo con su significancia, calibración, comparación con el EWMA, drift y mejor serie en QLIKE.
4. **Figura combinada** (`make_subplots`) de tres paneles:
   - **Volatilidad pronosticada vs realizada** (arriba, ancho completo).
   - **Error en el tiempo** (abajo a la izquierda): error diario, medias móviles del campeón y del EWMA, y tendencia.
   - **Distribución del error por horizonte** (abajo a la derecha): una caja por horizonte, de 1 a 20 sesiones, con el horizonte principal resaltado. Muestra si el sesgo se agrava al alargar el horizonte.

### 5.3 Regenerar los reportes

Desde la raíz del proyecto, con el entorno `.venv` activado:

```bash
python scripts/generate_volatility_reports.py                          # horizonte 5, todos los activos
python scripts/generate_volatility_reports.py --horizon 20             # otro horizonte para gráficos y dashboards
python scripts/generate_volatility_reports.py --tickers NVDA SMH --offline
```

El script sobrescribe `output/volatility/` con los datos vigentes. Las demás opciones (`--output-dir`, `--env-file`, `--quiet`) están descritas en el [README](../README.md).

El notebook [`notebooks/EDA_volatility.ipynb`](../notebooks/EDA_volatility.ipynb) produce los mismos archivos en su sección 9, porque usa el mismo módulo. Además muestra la Fase 1 de profiling (estructura de corridas, unidades y contenido del `jsonb`) y las tablas completas de métricas por activo y horizonte.
