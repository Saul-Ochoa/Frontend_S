// V2a — Matriz de alcance. Parámetros: ninguno.
// Python compara con config/graph_scope.toml (hoy 16 Asset · 4 Branch · 45 IN_SCOPE); ERROR si difiere.
MATCH (a:Asset)-[:IN_SCOPE]->(b:Branch)
RETURN a.ticker AS activo, collect(b.id) AS ramas ORDER BY activo;
