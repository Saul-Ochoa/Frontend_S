// S1 (agregada) — Rango de :Session. Parámetros: ninguno.
// Python exige: primera = min(made_on), última = max(target_end_date), una sesión por día de calendario
// y el mismo número de días hábiles que el calendario CSV en ese rango. ERROR si no.
MATCH (f:Forecast)
WITH min(f.made_on) AS desde, max(f.target_end_date) AS hasta
OPTIONAL MATCH (s:Session)
RETURN desde, hasta, count(s) AS n_sesiones, min(s.date) AS primera, max(s.date) AS ultima,
       sum(CASE WHEN s.is_trading_day THEN 1 ELSE 0 END) AS n_habiles;
