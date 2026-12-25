// Q1 — Todo sobre un activo-día en un solo resultado. Parámetros: $ticker='AAPL', $date='2026-12-10'
MATCH (:Asset {ticker: $ticker})-[:HAS_DAY]->(d:AssetDay {target_date: date($date)})
MATCH (d)-[:HAS_FORECAST]->(f:Forecast)-[:PRODUCED_BY]->(m:Model)
OPTIONAL MATCH (f)-[e:EVALUATED_AGAINST]->(b:Forecast)
RETURN d.key AS activo_dia, d.close AS cierre_real, d.return_log_pct AS retorno_log_pct,
       d.return_log_vol AS retorno_log_vol,  // ajuste: return_simple renombrado (es log-retorno decimal de Volatilidad)
       f.branch AS rama, f.horizon_sessions AS h, f.role AS rol, m.model_id AS modelo, f.made_on AS hecho_el,
       f.value AS valor, f.value_label AS etiqueta, f.unit AS unidad, f.lower AS banda_inf, f.upper AS banda_sup,
       f.is_evaluated AS evaluado, f.loss_metric AS metrica, f.loss AS perdida, f.exceeded AS excedencia,
       b.value AS valor_benchmark, e.outcome AS vs_benchmark, e.outcome_reason AS motivo, f.date_flags AS avisos
ORDER BY rama, h, CASE rol WHEN 'champion' THEN 0 WHEN 'challenger' THEN 1 ELSE 2 END;
