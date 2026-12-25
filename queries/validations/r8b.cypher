// R8b — La misma regla con la fecha REPORTADA. Parámetros: ninguno. WARNING; detecta el 2026-10-13 (hoy 2 filas).
MATCH (f:Forecast) WHERE f.role <> 'benchmark' AND f.target_reported IS NOT NULL
WITH f.ticker AS activo, f.branch AS rama, f.target_reported AS destino_reportado, f.horizon_sessions AS h,
     f.model_id AS modelo, collect(DISTINCT f.made_on) AS made_on
WHERE size(made_on) > 1
RETURN activo, rama, destino_reportado, h, modelo, made_on;
