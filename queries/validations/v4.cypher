// V4 — Un solo campeón por (rama, activo, made_on, h). Parámetros: ninguno. ERROR si devuelve filas.
MATCH (f:Forecast {role: 'champion'})
WITH f.branch AS rama, f.ticker AS activo, f.made_on AS made_on, f.horizon_sessions AS h, count(*) AS n
WHERE n > 1
RETURN rama, activo, made_on, h, n;
