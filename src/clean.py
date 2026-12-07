"""Clean raw BTS flight CSVs with DuckDB and save Parquet files."""

from pathlib import Path
import duckdb

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GLOB = str(PROJECT_ROOT / "data" / "raw" / "*.csv").replace("\\", "/")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEAN_PARQUET = str(PROCESSED_DIR / "flights_clean.parquet").replace("\\", "/")
DISRUPTED_PARQUET = str(PROCESSED_DIR / "flights_cancelled_diverted.parquet").replace("\\", "/")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    # Read all monthly CSVs into a temporary view with explicit types for key columns
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW raw_flights AS
        SELECT
            TRY_CAST(FlightDate AS DATE) AS flight_date,
            TRY_CAST(Year AS INTEGER) AS year,
            TRY_CAST(Month AS INTEGER) AS month,
            TRY_CAST(DayOfWeek AS INTEGER) AS day_of_week,
            TRIM(Reporting_Airline) AS airline,
            TRIM(Origin) AS origin,
            TRIM(Dest) AS destination,
            TRY_CAST(CRSDepTime AS INTEGER) AS sched_dep_time,
            CAST(FLOOR(TRY_CAST(CRSDepTime AS INTEGER) / 100) AS INTEGER) % 24 AS sched_dep_hour,
            TRY_CAST(Distance AS DOUBLE) AS distance,
            TRY_CAST(DepDelay AS DOUBLE) AS dep_delay,
            TRY_CAST(ArrDelay AS DOUBLE) AS arr_delay,
            CAST(COALESCE(TRY_CAST(Cancelled AS DOUBLE), 0) AS INTEGER) AS cancelled,
            NULLIF(TRIM(CancellationCode), '') AS cancellation_code,
            CAST(COALESCE(TRY_CAST(Diverted AS DOUBLE), 0) AS INTEGER) AS diverted,
            -- BTS leaves delay cause columns blank when arrival delay < 15 minutes
            COALESCE(TRY_CAST(CarrierDelay AS DOUBLE), 0.0) AS carrier_delay,
            COALESCE(TRY_CAST(WeatherDelay AS DOUBLE), 0.0) AS weather_delay,
            COALESCE(TRY_CAST(NASDelay AS DOUBLE), 0.0) AS nas_delay,
            COALESCE(TRY_CAST(SecurityDelay AS DOUBLE), 0.0) AS security_delay,
            COALESCE(TRY_CAST(LateAircraftDelay AS DOUBLE), 0.0) AS late_aircraft_delay
        FROM read_csv_auto('{RAW_GLOB}', union_by_name=true);
        """
    )

    # 1. Print raw row count before cleaning
    raw_count = con.execute("SELECT COUNT(*) FROM raw_flights").fetchone()[0]
    print(f"Row count BEFORE cleaning (all raw rows): {raw_count:,}")

    # 2. Save cancelled and diverted flights separately (they lack normal arrival delays)
    con.execute(
        f"""
        COPY (
            SELECT
                flight_date,
                year,
                month,
                day_of_week,
                airline,
                origin,
                destination,
                sched_dep_time,
                sched_dep_hour,
                distance,
                dep_delay,
                arr_delay,
                cancelled,
                cancellation_code,
                diverted
            FROM raw_flights
            WHERE cancelled = 1 OR diverted = 1
        ) TO '{DISRUPTED_PARQUET}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    cancelled_count, diverted_count = con.execute(
        """
        SELECT
            SUM(CASE WHEN cancelled = 1 THEN 1 ELSE 0 END),
            SUM(CASE WHEN diverted = 1 THEN 1 ELSE 0 END)
        FROM raw_flights
        WHERE cancelled = 1 OR diverted = 1
        """
    ).fetchone()

    # 3. Save completed flights, dropping rows missing required schedule/delay fields
    con.execute(
        f"""
        COPY (
            SELECT
                flight_date,
                year,
                month,
                day_of_week,
                airline,
                origin,
                destination,
                sched_dep_time,
                sched_dep_hour,
                distance,
                dep_delay,
                arr_delay,
                cancelled,
                diverted,
                carrier_delay,
                weather_delay,
                nas_delay,
                security_delay,
                late_aircraft_delay
            FROM raw_flights
            WHERE cancelled = 0
              AND diverted = 0
              AND flight_date IS NOT NULL
              AND airline IS NOT NULL
              AND origin IS NOT NULL
              AND destination IS NOT NULL
              AND sched_dep_time IS NOT NULL
              AND distance IS NOT NULL
              AND dep_delay IS NOT NULL
              AND arr_delay IS NOT NULL
        ) TO '{CLEAN_PARQUET}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    clean_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{CLEAN_PARQUET}')").fetchone()[0]
    dropped_missing = raw_count - cancelled_count - diverted_count - clean_count

    print(f"Cancelled flights saved separately:       {cancelled_count:,}")
    print(f"Diverted flights saved separately:        {diverted_count:,}")
    print(f"Completed rows dropped (missing values):  {dropped_missing:,}")
    print(f"Row count AFTER cleaning (completed):     {clean_count:,}")
    print(f"\nSaved completed flights -> {CLEAN_PARQUET}")
    print(f"Saved cancelled/diverted -> {DISRUPTED_PARQUET}")


if __name__ == "__main__":
    main()
