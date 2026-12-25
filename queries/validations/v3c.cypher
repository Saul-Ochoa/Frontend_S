// V3c — Fin de ventana en Volatilidad = destino + (h−1) sesiones hábiles. Parámetros: ninguno.
// ERROR si devuelve filas. (Ajuste: WITH antes del WHERE; en el plan el WHERE del OPTIONAL MATCH no filtraba filas.)
MATCH (f:VolatilityForecast)<-[:HAS_FORECAST]-(:AssetDay)-[:TARGETS_SESSION]->(t:Session)
OPTIONAL MATCH (e:Session {date: f.target_end_date})
WITH f, t, e
WHERE e IS NULL OR e.session_index IS NULL OR e.session_index <> t.session_index + f.horizon_sessions - 1
RETURN f.id AS id, t.date AS destino, f.target_end_date AS fin, f.horizon_sessions AS h LIMIT 50;
