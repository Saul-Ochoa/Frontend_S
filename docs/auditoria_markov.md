# Auditoría de modelos de Markov en entorno shadow

| | |
|---|---|
| **Fecha del informe** | 2026-12-10 |
| **Datos auditados** | Esquema `markov` (PostgreSQL). Volatilidad: sesiones pronosticadas entre 2026-09-21 y 2026-12-10. Régimen de precio: entre 2026-09-29 y 2026-12-10 |
| **Activos** | MSGARCH (volatilidad): AAPL, AMZN, BAP, EPU, GOOGL, META, MSFT, NVDA, ORCL, PLTR, QQQ, SPY. Régimen de precio: los mismos salvo AMZN y PLTR |
| **Fuente reproducible** | [`src/markov_reporting.py`](../src/markov_reporting.py), ejecutable con [`scripts/generate_markov_reports.py`](../scripts/generate_markov_reports.py) o explorable en [`notebooks/EDA_msgarch.ipynb`](../notebooks/EDA_msgarch.ipynb) |
| **Reportes** | [`output/markov/`](../output/markov/index.html) y [`output/markov/reportes_por_activo/`](../output/markov/reportes_por_activo/index.html) |
| **Informe hermano** | [Auditoría de modelos de Machine Learning](auditoria_modelos_shadow.md) |

> Todas las cifras de este documento salen de la ejecución del 2026-12-10. Si se vuelve a ejecutar con datos nuevos, las cifras cambiarán y este documento deberá actualizarse.

---

## 1. Resumen ejecutivo

**Alcance.** Se auditaron dos familias de modelos de Markov que corren en *shadow*, una por activo:

- **MSGARCH (volatilidad), 12 activos.** Pronostica la volatilidad diaria de la sesión siguiente y la probabilidad de estar en régimen de volatilidad baja (`LOW_VOL`) o alta (`HIGH_VOL`).
- **Régimen de precio, 10 activos.** Pronostica si la sesión siguiente estará en régimen `BEAR`, `NORMAL` o `BULL`.

Cada modelo se comparó contra un benchmark trivial:

- para la volatilidad, la volatilidad histórica de las últimas 20 sesiones;
- para los regímenes, la **persistencia**, que supone que mañana sigue el régimen de hoy.

**Conclusión general.** **Ninguno de los dos modelos demuestra en este periodo una mejora sobre su benchmark trivial.**

- **El modelo de régimen de precio nunca pronostica un cambio de régimen.** En el 100 % de los pronósticos repite el régimen vigente. Su exactitud del 94.7 % es *idéntica* a la de la persistencia, y no anticipó **ninguno de los 18 cambios de régimen** reales (0/18). Hoy no aporta información más allá de "mañana será como hoy".
- **El régimen de volatilidad mejora poco a la persistencia.** Acierta en promedio el 89.3 % por activo, frente al 87.3 % de la persistencia, y anticipa 15 de los 70 cambios reales. La mejora se concentra en META (+7.3 pp) y PLTR (+5.3 pp); en 5 de 12 activos es nula.
- **El nivel de volatilidad (MSGARCH) no mejora de forma demostrable a la volatilidad histórica.** Mejora la pérdida QLIKE en 9 de 12 activos, pero en **ninguno** la mejora es estadísticamente significativa. En **META es significativamente peor** (p = 0.03).
- **El modelo de volatilidad subestima el riesgo en 5 de 12 activos.**
  - ORCL, QQQ y SPY tienen más días fuera de la banda ±1.96σ de lo esperado: 16.7 %, 12.5 % y 8.3 %, frente al 5 % esperado.
  - GOOGL y NVDA tienen una calibración r²/σ² claramente por encima de 1 (1.77 y 1.34).
- **Las tasas de acierto de régimen miden coherencia interna, no precisión frente al mercado.** El "régimen realizado" contra el que se evalúa lo calcula el **propio modelo** al día siguiente; no es una etiqueta externa (ver 4.1).

**Recomendaciones principales**

1. **No usar el modelo de régimen de precio como señal de cambio de régimen.** Por cómo está construido, no puede anticipar transiciones (ver 3.4). Hay que revisar la regla que convierte probabilidades en régimen pronosticado: probablemente un `argmax` sobre una matriz de transición muy persistente. Conviene evaluar la probabilidad de cambio (`probability_switch`) como señal propia.
2. **Recalibrar la volatilidad de ORCL, QQQ y SPY**, con un factor de escala o una distribución de colas más pesadas; hoy QQQ y SPY usan distribución Normal. Revisar GOOGL y NVDA.
3. **Revisar META.** Es el único modelo significativamente peor que la volatilidad histórica. Pronostica una volatilidad media del 3.51 % diario frente a un 2.90 % realizado, y usa distribución Normal.
4. **Validar los regímenes contra una referencia externa** (por ejemplo, umbrales de retorno o de volatilidad realizada) antes de reportar tasas de acierto como precisión del modelo.
5. **Acumular más historia antes de decidir.** Con 19 a 57 sesiones evaluadas por activo, la potencia estadística es baja.

---

## 2. Metodología

### 2.1 Datos y uniones

Se usaron las 4 tablas del alcance inicial del esquema `markov`:

| Tabla | Uso en la auditoría |
|---|---|
| `msgarch_shadow_forecasts` | Volatilidad pronosticada (`forecast_vol_daily`, % diario), probabilidades `forecast_prob_low` / `forecast_prob_high`, régimen pronosticado, modelo y distribución |
| `msgarch_shadow_evaluations` | Retorno realizado (`realized_return`, log-retorno en %), volatilidad realizada de 5 y 20 sesiones, régimen realizado (`realized_filtered_regime`) y acierto (`regime_hit`) |
| `price_regime_forecast_history` | Régimen vigente (`current_regime`), probabilidades `BEAR`/`NORMAL`/`BULL` y régimen pronosticado |
| `price_regime_shadow_evaluation` | Régimen realizado (`next_filtered_regime`), acierto (`correct`), `log_loss`, `brier_score` y validez para métricas (`valid_for_metrics`) |

- **MSGARCH:** pronósticos unidos a su evaluación por `(ticker, information_date)`. Son 540 pronósticos y 528 evaluados.
- **Régimen de precio:** historial unido a su evaluación por `(ticker, run_id)`. Son 431 pronósticos, de los que 359 están evaluados y 339 son válidos para métricas.
- **Duplicados:** si hay varias filas para el mismo activo y fecha, se conserva la más reciente.

**Unidades verificadas.** En la Fase 1 del notebook se contrastó `realized_return` con precios independientes. Es un log-retorno en **%**, y las volatilidades son desviaciones estándar diarias en %. Las métricas de la base (`forecast_error = r² − σ²` y `qlike`) están en unidades consistentes.

> **Fuera de alcance:** el esquema contiene una quinta tabla, `markov.msgarch_shadow_t1`, con 540 filas, 12 activos y fechas entre 2026-09-18 y 2026-12-09. **No se incluyó en esta auditoría porque no estaba en el alcance inicial.** Su tamaño coincide con el de `msgarch_shadow_forecasts`, así que conviene revisarla en una siguiente iteración para determinar si es una vista t+1 de la misma información o un insumo distinto.

### 2.2 Volatilidad (MSGARCH): calibración y comparación con el benchmark

| Métrica | Definición | Lectura |
|---|---|---|
| **Calibración r²/σ²** | Media de (retorno realizado)² / (σ pronosticada)² | Ideal = 1. **> 1: subestima** la volatilidad (la realidad se mueve más). **< 1: sobreestima**. Rango aceptado: 0.80–1.25 |
| **Excedencias ±1.96σ** | % de días con \|retorno\| > 1.96 × σ pronosticada | Con una σ bien calibrada se espera ≈ 5 %. Se marca como problema si supera el 8 % |
| **QLIKE** | ln σ² + r²/σ² por día | Pérdida estándar para pronósticos de volatilidad, robusta al ruido de usar r² como proxy. Menor es mejor |
| **ΔQLIKE** | QLIKE<sub>modelo</sub> − QLIKE<sub>vol. histórica 20d</sub> | **< 0: el modelo es mejor** que el benchmark |
| **Wilcoxon pareado** | Test sobre las diferencias diarias de QLIKE | p < 0.05: la diferencia no es ruido |

**Benchmark.** Es la volatilidad realizada de 20 sesiones **conocida al momento de pronosticar**: el `realized_vol_20d` de la fila anterior del mismo activo. Solo se usa si esa fila cerró exactamente en la fecha de información, para no mezclar ventanas cuando hay huecos. Así quedaron 508 días comparables.

**Clasificación.** Un activo se marca como "subestima" si r²/σ² > 1.25 **o** si sus excedencias superan el 8 %, y como "sobreestima" si r²/σ² < 0.80.

### 2.3 Regímenes: comparación con la persistencia

En los dos modelos de régimen, de volatilidad y de precio, la referencia es la **persistencia**: pronosticar para mañana el régimen vigente hoy. Un modelo de régimen solo aporta valor si acierta **más** que la persistencia, lo que exige anticipar al menos algunos cambios de régimen.

| Métrica | Definición |
|---|---|
| **Exactitud** | % de días en que el régimen pronosticado coincide con el realizado |
| **Exactitud de la persistencia** | % de días en que el régimen vigente al pronosticar coincide con el realizado |
| **% de días que pronostica cambio** | % de días en que el régimen pronosticado ≠ régimen vigente |
| **Cambios acertados** | De los días en que el régimen realmente cambió, cuántos anticipó el modelo |
| **Exactitud balanceada** *(precio)* | Media del acierto por clase; corrige el desbalance (BEAR es el 59.6 % de los casos) |
| **Clase mayoritaria** *(precio)* | Exactitud de pronosticar siempre el régimen más frecuente del activo |

**Definición de régimen vigente:**

- **Precio:** es `current_regime`, tomado del historial de pronósticos.
- **Volatilidad:** la tabla no guarda el régimen vigente, así que se derivó de la probabilidad filtrada en t: `HIGH_VOL` si `filtered_prob_high` > 0.5.

---

## 3. Hallazgos por activo

### 3.1 Volatilidad (MSGARCH): tabla resumen

| Activo | Modelo · distribución | n eval. | r²/σ² | Excedencias ±1.96σ | Calibración | ΔQLIKE vs vol. hist. | p Wilcoxon | ¿Mejora vol. hist.? |
|---|---|---:|---:|---:|---|---:|---:|:---:|
| AAPL | eGARCH(1,1) · Student-t | 57 | 0.71 | 3.5 % | 🔵 Sobreestima | −0.265 | 0.76 | ✅ no signif. |
| AMZN | sGARCH(1,1) · Student-t | 56 | 1.12 | 7.1 % | 🟢 Bien calibrado | −0.003 | 0.20 | ✅ no signif. |
| BAP | sGARCH(1,1) · Student-t | 32 | 1.21 | 6.3 % | 🟢 Bien calibrado | −0.029 | 0.26 | ✅ no signif. |
| EPU | sGARCH(1,1) · Student-t | 38 | 1.22 | 5.3 % | 🟢 Bien calibrado | +0.032 | 0.97 | ❌ no signif. |
| GOOGL | gjrGARCH(1,1) · Student-t | 49 | **1.77** | 6.1 % | 🟠 Subestima | −1.012 | 0.78 | ✅ no signif. |
| META | eGARCH(1,1) · Normal | 55 | 0.88 | 5.5 % | 🟢 Bien calibrado | **+0.193** | **0.03** | ❌ **significativamente peor** |
| MSFT | eGARCH(1,1) · Student-t | 51 | 1.11 | 3.9 % | 🟢 Bien calibrado | −0.188 | 0.98 | ✅ no signif. |
| NVDA | eGARCH(1,1) · Student-t | 51 | **1.34** | 5.9 % | 🟠 Subestima | −0.996 | 0.36 | ✅ no signif. |
| ORCL | sGARCH(1,1) · Student-t | 36 | **1.48** | **16.7 %** | 🔴 Subestima | +0.151 | 0.82 | ❌ no signif. |
| PLTR | sGARCH(1,1) · Normal | 19 | 0.91 | 5.3 % | 🟢 Bien calibrado | −0.160 | 0.83 | ✅ no signif. |
| QQQ | eGARCH(1,1) · Normal | 48 | **1.40** | **12.5 %** | 🔴 Subestima | −0.261 | 0.43 | ✅ no signif. |
| SPY | eGARCH(1,1) · Normal | 36 | **1.43** | **8.3 %** | 🔴 Subestima | −0.553 | 0.20 | ✅ no signif. |
| **Global** | | **528** | **1.21** | **7.0 %** | | **−0.274** | **0.94** | ✅ no signif. |

🔴 = falla los dos criterios (r²/σ² > 1.25 **y** excedencias > 8 %) · 🟠 = solo r²/σ² fuera de rango · 🔵 = sobreestima.

### 3.2 Subestimación de la volatilidad

**Cinco de doce activos subestiman su volatilidad.** En ellos, la realidad se mueve más de lo que el modelo pronostica, así que una banda de riesgo construida con su σ es demasiado estrecha.

- **ORCL (el caso más grave).** r²/σ² = 1.48, y el **16.7 %** de los días cayó fuera de ±1.96σ, más del triple del 5 % esperado. Además, ORCL no mejora a la volatilidad histórica (ΔQLIKE +0.151). Parte del problema viene del evento de mercado del 2026-11-20 (−8.5 % y +12.3 % en sesiones consecutivas), verificado como real en la [auditoría de Volatilidad](auditoria_volatilidad.md) (sección 3.3): no es un error de datos, sino riesgo que el modelo no anticipó.
- **QQQ y SPY.** Excedencias del 12.5 % y el 8.3 %, con r²/σ² de 1.40 y 1.43. Los dos usan **eGARCH con distribución Normal**. En dos índices amplios, cuyas colas suelen ser más pesadas que las de una Normal, esto apunta a la elección de distribución como primera causa a revisar.
- **GOOGL y NVDA.** Su r²/σ² es alto (1.77 y 1.34), pero sus excedencias están cerca del 5 %. La mediana de r²/σ² es baja (0.31 en GOOGL y 0.35 en NVDA), así que el exceso viene de **unos pocos días extremos** y no de una subestimación generalizada. Es un riesgo de cola, no de nivel.

**AAPL hace lo contrario: sobreestima** (r²/σ² = 0.71, 3.5 % de excedencias). Sus bandas son más anchas de lo necesario, lo cual es conservador pero ineficiente.

### 3.3 ¿MSGARCH le gana a la volatilidad histórica?

**No de forma demostrable.** Nueve de los doce activos tienen una QLIKE media menor que la del benchmark, pero **ningún p-valor baja de 0.05** a favor del modelo. El agregado (ΔQLIKE = −0.274) tampoco es significativo (p = 0.94).

- **Mejoras grandes en la media pero no significativas.** GOOGL (−1.01) y NVDA (−1.00) mejoran mucho en promedio, pero esa mejora se concentra en unos pocos días en que la volatilidad histórica era baja y llegó un movimiento fuerte. El test pareado, que mira la diferencia típica, no la confirma.
- **META es la única diferencia significativa, y es en contra del modelo** (ΔQLIKE = +0.193, p = 0.03). Pronostica una volatilidad media del 3.51 % diario frente a un 2.90 % realizado en 20 sesiones: **sobreestima el nivel** de forma persistente. Su calibración r²/σ² (0.88) sigue dentro del rango aceptado, pero el nivel excesivo lo penaliza en QLIKE frente a un benchmark más simple.
- **EPU y ORCL** quedan levemente peor que el benchmark, sin significancia.

### 3.4 Régimen de precio: ninguna anticipación de cambios

| Activo | n válidos | Exactitud modelo | Persistencia | Diferencia | Clase mayoritaria | Exactitud balanceada | % días que pronostica cambio | Cambios acertados |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| AAPL | 45 | 91.1 % | 91.1 % | 0.0 pp | NORMAL (62 %) | 91.7 % | 0 % | 0/4 |
| BAP | 26 | 84.6 % | 84.6 % | 0.0 pp | NORMAL (58 %) | 84.2 % | 0 % | 0/4 |
| EPU | 25 | 100.0 % | 100.0 % | 0.0 pp | BEAR (100 %) | 100.0 % | 0 % | 0/0 |
| GOOGL | 39 | 97.4 % | 97.4 % | 0.0 pp | BEAR (77 %) | 98.3 % | 0 % | 0/1 |
| META | 30 | 96.7 % | 96.7 % | 0.0 pp | BEAR (97 %) | 98.3 % | 0 % | 0/1 |
| MSFT | 40 | 85.0 % | 85.0 % | 0.0 pp | NORMAL (40 %) | 85.4 % | 0 % | 0/6 |
| NVDA | 40 | 97.5 % | 97.5 % | 0.0 pp | BEAR (55 %) | 97.7 % | 0 % | 0/1 |
| ORCL | 24 | 100.0 % | 100.0 % | 0.0 pp | BEAR (100 %) | 100.0 % | 0 % | 0/0 |
| QQQ | 35 | 100.0 % | 100.0 % | 0.0 pp | BEAR (86 %) | 100.0 % | 0 % | 0/0 |
| SPY | 35 | 97.1 % | 97.1 % | 0.0 pp | BEAR (54 %) | 97.4 % | 0 % | 0/1 |
| **Global** | **339** | **94.7 %** | **94.7 %** | **0.0 pp** | BEAR (59.6 %) | 93.9 % | **0 %** | **0/18** |

**El hallazgo central es que el modelo nunca pronostica un cambio de régimen.** En los 431 pronósticos, `forecast_regime` es igual a `current_regime`. Las consecuencias son directas:

- Su exactitud es, **por construcción**, la de la persistencia, en todos los activos y hasta el decimal.
- **Los 18 errores del periodo son exactamente los 18 cambios de régimen reales.** La matriz de confusión global lo muestra: 194 BEAR, 100 NORMAL y 27 BULL acertados en la diagonal, y fuera de ella solo las transiciones. El modelo falla el primer día de cada régimen nuevo y "acierta" desde el segundo.
- La alta exactitud (94.7 %) refleja que los regímenes duran muchos días, no que el modelo prediga. En EPU, ORCL y QQQ no hubo ningún cambio en el periodo, y su 100 % no dice nada sobre la capacidad predictiva.
- MSFT, con 6 cambios, y AAPL y BAP, con 4 cada uno, son los activos donde más se nota la ausencia de anticipación.

**Explicación probable.** En un modelo de Markov con una matriz de transición muy persistente (probabilidades de permanecer > 0.5 en la diagonal), el régimen más probable para mañana es casi siempre el de hoy. Si el pronóstico se obtiene como `argmax` de esas probabilidades, nunca cambiará. La probabilidad máxima media de cada pronóstico es del 92.5 %, coherente con esta lectura. Las probabilidades sí se mueven (ver el panel inferior del timeline en los dashboards), así que **la información está en la probabilidad, no en la etiqueta**. Para evaluar la anticipación hay que medir `probability_switch` o las probabilidades de los otros regímenes, no el régimen pronosticado.

**Métricas probabilísticas.** Brier score medio de 0.094 y log-loss de 0.187. Son bajas, pero heredan el mismo problema: premian la confianza en la persistencia.

### 3.5 Régimen de volatilidad: mejora marginal sobre la persistencia

| Activo | Acierto modelo | Persistencia | Diferencia | % días que pronostica cambio | Cambios acertados |
|---|---:|---:|---:|---:|---:|
| AAPL | 96.5 % | 96.5 % | 0.0 pp | 0.0 % | 0/2 |
| AMZN | 87.5 % | 85.7 % | +1.8 pp | 1.8 % | 1/8 |
| BAP | 96.9 % | 96.9 % | 0.0 pp | 0.0 % | 0/1 |
| EPU | 86.8 % | 86.8 % | 0.0 pp | 0.0 % | 0/5 |
| GOOGL | 95.9 % | 93.9 % | +2.0 pp | 2.0 % | 1/3 |
| META | 74.5 % | 67.3 % | **+7.3 pp** | 21.4 % | **8/18** |
| MSFT | 74.5 % | 74.5 % | 0.0 pp | 0.0 % | **0/13** |
| NVDA | 96.1 % | 96.1 % | 0.0 pp | 0.0 % | 0/2 |
| ORCL | 83.3 % | 80.6 % | +2.8 pp | 8.1 % | 2/7 |
| PLTR | 94.7 % | 89.5 % | +5.3 pp | 5.0 % | 1/2 |
| QQQ | 87.5 % | 85.4 % | +2.1 pp | 2.0 % | 1/7 |
| SPY | 97.2 % | 94.4 % | +2.8 pp | 2.7 % | 1/2 |
| **Media por activo** | **89.3 %** | **87.3 %** | **+2.0 pp** | 3.7 % | **15/70** |

A diferencia del modelo de precio, **el régimen de volatilidad sí pronostica cambios**, aunque pocas veces: 20 de 540 pronósticos. Cuando lo hace suele acertar: 15 de esos 20 cambios pronosticados ocurrieron. Pero solo anticipa el **21 %** de los cambios reales (15/70).

- **META es el único activo con anticipación relevante**: 8 de 18 cambios y +7.3 pp sobre la persistencia. Es el mismo activo cuyo nivel de volatilidad es significativamente peor que el benchmark (3.3), así que distingue bien *cuándo* cambia el régimen pero pronostica mal *cuánto* se mueve.
- **MSFT es el caso opuesto**: 13 cambios reales, el mayor número después de META, y ninguno anticipado.
- En 5 de 12 activos (AAPL, BAP, EPU, MSFT, NVDA) el modelo nunca pronosticó un cambio y su acierto es idéntico al de la persistencia.

Las cifras agregadas sobre las 528 sesiones evaluadas son 88.6 % frente a 86.7 %. La tabla usa la media por activo para no sobreponderar los activos con más historia.

---

## 4. Limitaciones

Estas limitaciones condicionan cómo deben leerse los resultados. **Deben comunicarse junto con cualquier cifra de este informe.**

### 4.1 El "régimen realizado" lo calcula el propio modelo

Ninguna de las tablas contiene una etiqueta de régimen **externa** al modelo:

- **Volatilidad:** `realized_filtered_regime` es el régimen que el propio MSGARCH asigna a la sesión t+1 una vez observada, con su probabilidad **filtrada**.
- **Precio:** `next_filtered_regime` es, igualmente, el posterior filtrado del propio modelo de régimen en t+1.

**Implicaciones:**

- **Las tasas de acierto miden coherencia interna:** si el pronóstico de hoy coincide con lo que el mismo modelo concluye mañana, con un dato más. No miden si el modelo identifica correctamente el estado del mercado.
- **Los modelos persistentes salen favorecidos.** Un filtro que cambia de régimen con poca frecuencia produce "realizados" estables, y un pronóstico que repite el régimen vigente acierta casi siempre. Por eso **la única comparación justa es contra la persistencia**, que es la que usa este informe, y no la exactitud absoluta.
- **Si el modelo se reestima**, la etiqueta "realizada" de días pasados podría cambiar. Las evaluaciones no son estrictamente reproducibles con otra versión del modelo.
- **Recomendación:** construir una etiqueta independiente para validar, por ejemplo con umbrales de volatilidad realizada a 20 días o de retorno acumulado, y repetir la comparación.

Esta advertencia también aparece en cada dashboard y en el índice de reportes.

### 4.2 Muestras pequeñas y poca potencia estadística

Hay entre 19 (PLTR) y 57 (AAPL) sesiones evaluadas de volatilidad por activo, y entre 24 y 45 pronósticos de régimen de precio válidos. Con estos tamaños:

- varias conclusiones "no significativas" pueden deberse a falta de potencia, más que a ausencia de efecto;
- la media de r²/σ² es sensible a unos pocos días extremos. Su mediana está entre 0.27 y 0.47 en todos los activos, cerca del 0.45 que se esperaría bajo normalidad, así que los desvíos vienen de las colas;
- en el régimen de precio solo hubo 18 cambios en total, y en tres activos ninguno.

### 4.3 Benchmark de volatilidad

- La volatilidad histórica de 20 sesiones es un benchmark exigente pero simple. No se comparó contra un GARCH(1,1) estándar ni contra un EWMA, que serían los siguientes niveles de referencia.
- Hubo 20 sesiones sin benchmark comparable por huecos en la serie, sobre 528 evaluadas.
- La banda ±1.96σ supone normalidad. En los modelos Student-t, la probabilidad teórica de excedencia es parecida (≈ 5 %) pero no idéntica.

### 4.4 Calidad y trazabilidad de los datos

- **181 de 431** pronósticos de régimen de precio no tienen `forecast_for_date`. Para ellos se usó `evaluation_date` como fecha objetivo.
- **20 pronósticos** de régimen de precio evaluados están marcados `valid_for_metrics = false` y se excluyeron de las métricas.
- **76 de 540** pronósticos MSGARCH no tienen `record_origin` y 7 están marcados `UNKNOWN`. Hay además 17 backfills retrospectivos de volatilidad y 62 de régimen de precio. No se separaron en el análisis.
- **AMZN y PLTR** tienen modelo MSGARCH pero no modelo de régimen de precio.
- **Evento de mercado del 2026-11-20** en ORCL y NVDA, verificado como real al cruzar fuentes (ver el [informe de ML](auditoria_modelos_shadow.md), sección 4.4). Pesa mucho en las excedencias de ORCL y en la calibración de NVDA: con una muestra tan corta, un solo episodio mueve las métricas.

### 4.5 Alcance: tabla `msgarch_shadow_t1` no incluida

La tabla `markov.msgarch_shadow_t1` existe en el esquema pero **no se incluyó porque no estaba en el alcance inicial** de esta auditoría. No se analizó su contenido. Ver la nota de la sección 2.1.

---

## 5. Guía de uso de los reportes

Los reportes de Markov se guardan en `output/markov/`, separados de los de Machine Learning (`output/ml/`). Todos los títulos dicen explícitamente "Modelos Markov".

Son archivos HTML interactivos (Plotly) que se abren con cualquier navegador. Por defecto cargan la librería gráfica desde internet; para verlos sin conexión, genéralos con `python scripts/generate_markov_reports.py --offline`.

### 5.1 `output/markov/`: vistas globales

Empieza por [`index.html`](../output/markov/index.html), que contiene las tablas resumen de volatilidad y de régimen de precio y los enlaces a todo lo demás.

| Archivo | Qué muestra | Cómo leerlo |
|---|---|---|
| [`vol_pronosticada_vs_realizada.html`](../output/markov/vol_pronosticada_vs_realizada.html) | σ pronosticada vs volatilidad realizada, con menú por activo | Línea de color = pronóstico; negra = volatilidad realizada de 5 sesiones; gris discontinua = benchmark de 20 sesiones; puntos = \|retorno\| diario; ✕ roja = día fuera de ±1.96σ. Muchas ✕ = subestima el riesgo. |
| [`vol_probabilidad_regimen.html`](../output/markov/vol_probabilidad_regimen.html) | Áreas apiladas P(LOW_VOL) / P(HIGH_VOL) pronosticadas | La fila "Realizado" marca el régimen que ocurrió y la fila "Fallos" los errores. Si los fallos coinciden con los cambios de color de "Realizado", el modelo solo sigue la persistencia. |
| [`vol_calibracion_por_activo.html`](../output/markov/vol_calibracion_por_activo.html) | r²/σ² y % de excedencias de los 12 activos | Barras naranjas = fuera de rango. A la derecha de la línea discontinua = subestima. |
| [`regimen_precio_matriz_confusion.html`](../output/markov/regimen_precio_matriz_confusion.html) | Pronosticado × realizado (conteos y % por fila), global o por activo | Todo lo que está fuera de la diagonal son cambios de régimen no anticipados. |
| [`regimen_precio_vs_persistencia.html`](../output/markov/regimen_precio_vs_persistencia.html) | Exactitud del modelo vs persistencia, clase mayoritaria y exactitud balanceada | Si la barra azul es igual a la naranja, el modelo solo repite el régimen vigente. Hoy lo son en todos los activos. |
| [`regimen_precio_timeline.html`](../output/markov/regimen_precio_timeline.html) | Pistas de régimen vigente, pronosticado y realizado, más probabilidades apiladas | Si la pista "Pronóstico" es una copia de "Vigente", el modelo es persistencia pura. |

### 5.2 `output/markov/reportes_por_activo/`: un dashboard por activo

Empieza por [`index.html`](../output/markov/reportes_por_activo/index.html). Es una tabla con los 12 activos, su calibración, el veredicto frente a la volatilidad histórica y la exactitud de régimen de precio, con enlace a cada dashboard.

Cada dashboard (`AAPL.html` … `SPY.html`) lleva el título **"Análisis de Modelos Markov - Activo: `<TICKER>`"** y contiene, de arriba abajo:

1. **Avisos:** la advertencia del régimen realizado (4.1) y, en AMZN y PLTR, que no hay modelo de régimen de precio.
2. **Indicadores clave:**
   - calibración r²/σ², excedencias y ΔQLIKE frente a la volatilidad histórica;
   - acierto de régimen de volatilidad frente a la persistencia;
   - exactitud del régimen de precio frente a la persistencia y cambios acertados.
3. **Veredictos:** calibración, comparación con el benchmark con su significancia, régimen de volatilidad y régimen de precio.
4. **Figura combinada** (`make_subplots`) con paneles que **comparten el eje de fechas**: al hacer zoom en uno, todos se sincronizan.
   - **Volatilidad pronosticada vs realizada:** la misma lectura que la vista global.
   - **Probabilidad de régimen de volatilidad:** con régimen realizado y fallos.
   - **Timeline de régimen de precio:** vigente / pronóstico / realizado, con ✕ en los fallos.
   - **Probabilidad pronosticada BEAR / NORMAL / BULL:** aquí se ve si las probabilidades se mueven antes de un cambio aunque la etiqueta no cambie (3.4).

   AMZN y PLTR muestran solo los dos primeros paneles. Cada grupo de paneles tiene su leyenda a la derecha.

### 5.3 Regenerar los reportes

Desde la raíz del proyecto, con el entorno `.venv` activado:

```bash
python scripts/generate_markov_reports.py
```

El script sobrescribe `output/markov/` con los datos vigentes en la base de datos. Las opciones (`--offline`, `--tickers`, `--output-dir`…) están descritas en el [README](../README.md).

El notebook [`notebooks/EDA_msgarch.ipynb`](../notebooks/EDA_msgarch.ipynb) produce los mismos archivos en su sección 9, porque usa el mismo módulo. Además muestra la Fase 1 de profiling y una vista previa del dashboard por activo (sección 8).
