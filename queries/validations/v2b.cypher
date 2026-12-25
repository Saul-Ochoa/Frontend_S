// V2b — Pronósticos fuera de alcance. Parámetros: ninguno. ERROR si devuelve filas.
MATCH (f:Forecast)
WHERE NOT EXISTS { MATCH (:Asset {ticker: f.ticker})-[:IN_SCOPE]->(:Branch {id: f.branch}) }
RETURN f.branch AS rama, f.ticker AS activo, count(*) AS n;
