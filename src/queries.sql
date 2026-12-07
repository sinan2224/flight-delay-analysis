-- Flight Delay Analysis - DuckDB SQL Queries
-- Note: A flight is considered delayed when arrival delay >= 15 minutes (BTS standard).
-- Run from the project root so 'data/processed/flights_clean.parquet' resolves cleanly.

-- [delay_by_airline]
-- 1. Delay rate and average delays by reporting airline
SELECT
    airline,
    COUNT(*) AS total_flights,
    CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
    ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min,
    ROUND(AVG(dep_delay), 2) AS avg_dep_delay_min
FROM read_parquet('data/processed/flights_clean.parquet')
GROUP BY airline
ORDER BY delay_rate_pct DESC;

-- [delay_by_origin_top20]
-- 2. Delay rate for the top 20 busiest origin airports
WITH top20_origins AS (
    SELECT
        origin,
        COUNT(*) AS total_flights,
        CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
        ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
        ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min
    FROM read_parquet('data/processed/flights_clean.parquet')
    GROUP BY origin
    ORDER BY total_flights DESC
    LIMIT 20
)
SELECT *
FROM top20_origins
ORDER BY delay_rate_pct DESC;

-- [delay_by_hour]
-- 3. Delay rate by scheduled departure hour (0 to 23)
SELECT
    sched_dep_hour,
    COUNT(*) AS total_flights,
    CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
    ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min
FROM read_parquet('data/processed/flights_clean.parquet')
GROUP BY sched_dep_hour
ORDER BY sched_dep_hour;

-- [delay_by_weekday]
-- 4. Delay rate by day of week (1 = Mon ... 7 = Sun)
SELECT
    day_of_week,
    ANY_VALUE(STRFTIME(flight_date, '%a')) AS weekday_name,
    COUNT(*) AS total_flights,
    CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
    ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min
FROM read_parquet('data/processed/flights_clean.parquet')
GROUP BY day_of_week
ORDER BY day_of_week;

-- [delay_by_month]
-- 5. Delay rate by year and month
SELECT
    year,
    month,
    STRFTIME(flight_date, '%Y-%m') AS year_month,
    COUNT(*) AS total_flights,
    CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
    ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min
FROM read_parquet('data/processed/flights_clean.parquet')
GROUP BY year, month, year_month
ORDER BY year, month;

-- [delay_causes_share]
-- 6. Share of total delay minutes across the 5 BTS delay causes (delayed flights only)
WITH cause_totals AS (
    SELECT
        SUM(carrier_delay) AS carrier_min,
        SUM(weather_delay) AS weather_min,
        SUM(nas_delay) AS nas_min,
        SUM(security_delay) AS security_min,
        SUM(late_aircraft_delay) AS late_aircraft_min
    FROM read_parquet('data/processed/flights_clean.parquet')
    WHERE arr_delay >= 15
),
unpivoted AS (
    SELECT 'Late Aircraft' AS delay_cause, late_aircraft_min AS total_delay_minutes FROM cause_totals
    UNION ALL
    SELECT 'Carrier' AS delay_cause, carrier_min AS total_delay_minutes FROM cause_totals
    UNION ALL
    SELECT 'NAS (Airspace/Traffic)' AS delay_cause, nas_min AS total_delay_minutes FROM cause_totals
    UNION ALL
    SELECT 'Weather' AS delay_cause, weather_min AS total_delay_minutes FROM cause_totals
    UNION ALL
    SELECT 'Security' AS delay_cause, security_min AS total_delay_minutes FROM cause_totals
)
SELECT
    delay_cause,
    CAST(ROUND(total_delay_minutes, 0) AS BIGINT) AS total_delay_minutes,
    ROUND(100.0 * total_delay_minutes / SUM(total_delay_minutes) OVER (), 2) AS share_pct
FROM unpivoted
ORDER BY share_pct DESC;

-- [worst_routes_500plus]
-- 7. Worst routes by delay rate among routes with at least 500 flights
SELECT
    origin || '-' || destination AS route,
    origin,
    destination,
    COUNT(*) AS total_flights,
    CAST(SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS BIGINT) AS delayed_flights,
    ROUND(100.0 * AVG(CASE WHEN arr_delay >= 15 THEN 1.0 ELSE 0.0 END), 2) AS delay_rate_pct,
    ROUND(AVG(arr_delay), 2) AS avg_arr_delay_min
FROM read_parquet('data/processed/flights_clean.parquet')
GROUP BY origin, destination
HAVING COUNT(*) >= 500
ORDER BY delay_rate_pct DESC, total_flights DESC;
