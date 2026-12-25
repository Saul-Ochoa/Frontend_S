// R9 — Fecha reportada distinta de la canónica. Parámetros: ninguno. WARNING (hoy 5 filas: markov_regime, 2026-10-13).
// Ajuste: sin benchmarks derivados (heredan las fechas de su fila modelo y duplicaban cada anomalía).
MATCH (f:Forecast)
WHERE f.role <> 'benchmark' AND f.target_reported IS NOT NULL AND f.target_reported <> f.target_date
RETURN f.branch AS rama, f.ticker AS activo, f.made_on AS made_on,
       f.target_reported AS reportada, f.target_date AS canonica
ORDER BY made_on, activo;
