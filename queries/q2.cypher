// Q2 — ¿El campeón le gana al benchmark? Una fila por sub-rama; en Volatilidad, h=1
// Parámetros: $ticker, $date ('YYYY-MM-DD')
UNWIND ['ml', 'markov_vol', 'markov_regime', 'volatility'] AS rama
OPTIONAL MATCH (:Asset {ticker: $ticker})-[sc:IN_SCOPE]->(:Branch {id: rama})
OPTIONAL MATCH (:AssetDay {key: $ticker + '|' + $date})-[:HAS_FORECAST]->
               (f:Forecast {branch: rama, role: 'champion', horizon_sessions: 1})
OPTIONAL MATCH (f)-[e:EVALUATED_AGAINST]->(:Forecast)
RETURN rama,
       CASE WHEN sc IS NULL THEN 'FUERA_DE_ALCANCE'
            WHEN f IS NULL  THEN 'SIN_PRONOSTICO'
            WHEN e IS NULL  THEN 'NOT_COMPARABLE'
            ELSE e.outcome END AS resultado,
       e.outcome_reason AS motivo, e.outcome_raw AS resultado_crudo, f.loss_metric AS metrica,
       e.loss_model AS perdida_modelo, e.loss_bench AS perdida_benchmark, e.delta AS delta,
       f.date_flags AS avisos
ORDER BY rama;
