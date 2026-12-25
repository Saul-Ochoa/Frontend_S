// V1 — Conteos por rama, activo y rol. Parámetros: ninguno.
// Python compara con la suma de GraphRunReport.expected de las 3 ramas; ERROR si difiere (fail-fast: corta V2–V5).
MATCH (f:Forecast)
RETURN f.branch AS rama, f.ticker AS activo, f.role AS rol, count(*) AS n,
       sum(CASE WHEN f.is_evaluated THEN 1 ELSE 0 END) AS n_evaluados
ORDER BY rama, activo, rol;
