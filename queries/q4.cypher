// Q4 — Excedencia simultánea entre ramas.
// Parámetros: $desde='2026-11-20', $hasta='2026-11-23', $min_ramas=3
MATCH (d:AssetDay)
WHERE d.target_date >= date($desde) AND d.target_date <= date($hasta)
OPTIONAL MATCH (d)-[:HAS_FORECAST]->(ml:MLForecast {role: 'champion'})
OPTIONAL MATCH (d)-[:HAS_FORECAST]->(mk:MarkovVolForecast {role: 'champion'})
OPTIONAL MATCH (d)-[:HAS_FORECAST]->(v:VolatilityForecast {role: 'champion', horizon_sessions: 1})
WITH d, ml, mk, v,
     CASE WHEN ml.exceeded THEN 1 ELSE 0 END +
     CASE WHEN mk.exceeded THEN 1 ELSE 0 END +
     CASE WHEN v.exceeded  THEN 1 ELSE 0 END AS n_ramas
WHERE n_ramas >= $min_ramas
RETURN d.ticker AS activo, d.target_date AS fecha, n_ramas,
       ml.exceeded AS ml_fuera_q05_q95, d.close AS cierre, ml.lower AS q05_precio, ml.upper AS q95_precio,
       mk.exceeded AS markov_fuera_196sigma, d.return_log_pct AS retorno_log_pct, mk.value AS sigma_diaria_pct,
       v.exceeded AS vol_fuera_196sigma, v.value AS vol_anualizada, v.calib_ratio AS rv_sobre_sigma2
ORDER BY fecha, activo;
