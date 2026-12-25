// R10 — Sin fecha reportada. Parámetros: ninguno.
// INFO con conteo; la suma debe igualar los Issue REPORTED_MISSING de los reportes de carga (hoy 82 = 75 BACKFILL + 7 LIVE).
// Ajuste: sin benchmarks derivados (heredan date_flags de su fila modelo y duplicaban el conteo).
MATCH (f:Forecast) WHERE f.role <> 'benchmark' AND 'REPORTED_MISSING' IN f.date_flags
RETURN f.branch AS rama, f.ticker AS activo, f.record_origin AS origen, count(*) AS n
ORDER BY rama, activo, origen;
