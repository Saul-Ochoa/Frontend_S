// V3b — El destino es la sesión hábil siguiente a made_on. Parámetros: ninguno. ERROR si devuelve filas.
MATCH (m:Session)<-[:MADE_ON]-(f:Forecast)<-[:HAS_FORECAST]-(:AssetDay)-[:TARGETS_SESSION]->(t:Session)
WHERE NOT (m.is_trading_day AND t.is_trading_day AND t.session_index = m.session_index + 1)
RETURN f.id AS id, m.date AS made_on, t.date AS destino LIMIT 50;
