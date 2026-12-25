// Q3 — Ramas esperadas que faltan en una semana, con su motivo. Parámetro: $lunes ('YYYY-MM-DD')
CALL {
  MATCH (s:Session)
  WHERE s.date >= date($lunes) AND s.date < date($lunes) + duration('P7D') AND NOT s.is_trading_day
  RETURN s.date AS fecha, '*' AS activo, '*' AS rama,
         'FERIADO_O_FIN_DE_SEMANA: ' + s.non_trading_reason + coalesce(' (' + s.holiday_name + ')', '') AS motivo
  UNION
  MATCH (s:Session)
  WHERE s.date >= date($lunes) AND s.date < date($lunes) + duration('P7D') AND s.is_trading_day
  MATCH (a:Asset)-[sc:IN_SCOPE]->(b:Branch)
  WHERE NOT EXISTS {
    MATCH (a)-[:HAS_DAY]->(:AssetDay {target_date: s.date})-[:HAS_FORECAST]->(f:Forecast)
    WHERE f.branch = b.id AND f.role <> 'benchmark'
  }
  RETURN s.date AS fecha, a.ticker AS activo, b.id AS rama,
         CASE WHEN s.date < sc.first_target THEN 'ANTES_DEL_INICIO_DE_LA_RAMA'
              WHEN s.date > sc.last_target  THEN 'POSTERIOR_AL_ULTIMO_DATO'
              ELSE 'HUECO_DE_PIPELINE' END AS motivo
  UNION
  MATCH (a:Asset), (b:Branch) WHERE NOT (a)-[:IN_SCOPE]->(b)
  RETURN NULL AS fecha, a.ticker AS activo, b.id AS rama, 'DISEÑO' AS motivo
}
RETURN fecha, activo, rama, motivo
ORDER BY fecha, activo, rama;
