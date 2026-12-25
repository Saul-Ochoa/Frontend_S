// Q5 — Indicadores recalculados desde el grafo. Parámetro: $h (horizonte del index.html de Volatilidad; 5)
CALL {
  MATCH (f:MLForecast {role: 'champion'})-[:EVALUATED_AGAINST]->(rw:MLForecast {role: 'benchmark'})
  WHERE f.is_evaluated
  WITH f.ticker AS activo, avg(f.loss) AS mape, avg(f.abs_error) AS mae, avg(rw.abs_error) AS mae_rw, count(*) AS n
  UNWIND [['MAPE_%', mape], ['skill_vs_RW', 1 - mae / mae_rw]] AS kv
  RETURN 'ml' AS rama, activo, kv[0] AS indicador, kv[1] AS valor, n
  UNION ALL
  MATCH (f:MarkovVolForecast {role: 'champion'}) WHERE f.is_evaluated
  WITH f.ticker AS activo, avg(f.calib_ratio) AS calib,
       100.0 * avg(CASE WHEN f.exceeded THEN 1.0 ELSE 0.0 END) AS exc, count(*) AS n
  UNWIND [['calibración_r2/σ2', calib], ['excedencias_1.96σ_%', exc]] AS kv
  RETURN 'markov_vol' AS rama, activo, kv[0] AS indicador, kv[1] AS valor, n
  UNION ALL
  MATCH (f:MarkovRegimeForecast {role: 'champion'}) WHERE f.is_valid_for_metrics
  RETURN 'markov_regime' AS rama, f.ticker AS activo, 'exactitud_%' AS indicador,
         100.0 * avg(1.0 - f.loss) AS valor, count(*) AS n
  UNION ALL
  MATCH (f:VolatilityForecast {role: 'champion'}) WHERE f.is_evaluated AND f.horizon_sessions = $h
  WITH f.ticker AS activo, avg(f.abs_error_pp) AS mae, avg(f.error_pp) AS me, avg(f.calib_ratio) AS calib,
       100.0 * avg(CASE WHEN f.exceeded THEN 1.0 ELSE 0.0 END) AS exc, count(*) AS n
  UNWIND [['MAE_pp', mae], ['ME_pp', me], ['calibración_RV/σ2', calib], ['excedencias_%', exc]] AS kv
  RETURN 'volatility' AS rama, activo, kv[0] AS indicador, kv[1] AS valor, n
}
RETURN rama, activo, indicador, valor, n
ORDER BY rama, activo, indicador;
