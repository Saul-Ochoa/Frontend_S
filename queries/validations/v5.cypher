// V5 — Campeón evaluado sin EVALUATED_AGAINST. Parámetros: ninguno.
// ERROR si sin_benchmark > 0 fuera de markov_vol. En markov_vol el total es INFO y debe igualar el hueco esperado
// (evaluados con bench_vol nulo); con_benchmark (agregada) debe ser 0: existe el benchmark pero falta la arista.
MATCH (f:Forecast {role: 'champion'})
WHERE f.is_evaluated AND NOT (f)-[:EVALUATED_AGAINST]->()
RETURN f.branch AS rama, f.ticker AS activo, count(*) AS sin_benchmark,
       sum(CASE WHEN EXISTS {
             MATCH (b:Forecast {role: 'benchmark', ticker: f.ticker, made_on: f.made_on})
             WHERE b.branch = f.branch AND b.horizon_sessions = f.horizon_sessions
           } THEN 1 ELSE 0 END) AS con_benchmark
ORDER BY rama, activo;
