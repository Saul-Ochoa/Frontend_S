// V7 — Retorno realizado: Markov (log-%) frente a Volatilidad (log decimal, fuente propia). Parámetros: ninguno.
// WARNING si |return_log_pct/100 − return_log_vol| supera 5 pb. Ambos son log-retornos: las filas son diferencias
// reales de fuente entre Markov y Volatilidad (al 2026-12-24, 7 tickers desde 2026-11-03), no errores del grafo.
// Sin LIMIT: n_rows del check tiene que ser la cantidad real (con LIMIT 50 quedaba truncado en 50 al 2026-12-24).
MATCH (d:AssetDay)
WHERE d.return_log_pct IS NOT NULL AND d.return_log_vol IS NOT NULL
WITH d, abs(d.return_log_pct / 100.0 - d.return_log_vol) AS diff
WHERE diff > 0.0005
RETURN d.key AS clave, d.return_log_pct AS return_log_pct, d.return_log_vol AS return_log_vol, diff
ORDER BY diff DESC;
