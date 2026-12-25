// V3a — Integridad estructural: un AssetDay, un Model y un MADE_ON por pronóstico. Parámetros: ninguno.
// ERROR si devuelve filas.
MATCH (f:Forecast)
WITH f, COUNT { (f)<-[:HAS_FORECAST]-(:AssetDay) } AS n_day,
        COUNT { (f)-[:PRODUCED_BY]->(:Model) }     AS n_model,
        COUNT { (f)-[:MADE_ON]->(:Session) }       AS n_made
WHERE n_day <> 1 OR n_model <> 1 OR n_made <> 1
RETURN f.id AS id, n_day, n_model, n_made LIMIT 50;
