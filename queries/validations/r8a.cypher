// R8a — Una sola made_on por (activo, rama, destino canónico, h, modelo). Parámetros: ninguno. ERROR si devuelve filas.
MATCH (f:Forecast) WHERE f.role <> 'benchmark'
WITH f.ticker AS activo, f.branch AS rama, f.target_date AS destino, f.horizon_sessions AS h,
     f.model_id AS modelo, collect(DISTINCT f.made_on) AS made_on
WHERE size(made_on) > 1
RETURN activo, rama, destino, h, modelo, made_on;
