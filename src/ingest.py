import csv
import logging
from pathlib import Path
from typing import List
import duckdb
import pandas as pd 
import requests 
from pydantic import BaseModel, Field, field_validator 

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# Constraints for Washington, D.C.
DC_LAT = 38.9072
DC_LON = -77.0369
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_GLOB = str(RAW_DATA_DIR / "*-capitalbikeshare-tripdata.csv")
PROCESSED_OUTPUT = PROJECT_ROOT / "data" / "processed" / "bikeshare_hourly.parquet"
TOP_N_STATIONS = 25

# ------------------------------------------------------------
# 1. Pydantic Schema for API Validation
# ------------------------------------------------------------

class HourlyWeatherPayload(BaseModel):
    time: List[str]
    temperature_2m: List[float]
    precipitation: List[float]
    wind_speed_10m: List[float]
    relative_humidity_2m: List[float]

    @field_validator("temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m")
    @classmethod
    def check_lengths_match(cls, v, info):
        if "time" in info.data and len(v) != len(info.data["time"]):
            raise ValueError(f"Length mismatch in weather field {info.field_name}")
        return v

class OpenMeteoResponse(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    hourly: HourlyWeatherPayload

# ------------------------------------------------------------
# 2. Fetch and Validate Weather Data
# ------------------------------------------------------------

def fetch_historical_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetches hourly weather data from Open-Meteo and validates via Pydantic. """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": DC_LAT,
        "longitude": DC_LON,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m",
        "timezone": "America/New_York",
    }

    logger.info(f"Requesting Open-Meteo weather data from {start_date} to {end_date} ...")
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    # Validate API payload structure
    validated = OpenMeteoResponse(**response.json())

    df_weather = pd.DataFrame(
        {
            "timestamp_hour": pd.to_datetime(validated.hourly.time),
            "temp_c": validated.hourly.temperature_2m,
            "precip_mm": validated.hourly.precipitation,
            "wind_kmh": validated.hourly.wind_speed_10m,
            "humidity_pct": validated.hourly.relative_humidity_2m,
        }
    )
    logger.info(f"Validated {len(df_weather)} hourly weather records.")
    return df_weather


# ------------------------------------------------------------
# Agregate Trips & Build Complete Hourly Panel in DuckDB
# ------------------------------------------------------------

def build_processed_dataset() -> None:

    csv_files = list(RAW_DATA_DIR.glob("*-capitalbikeshare-tripdata.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No matching CSV files found in {RAW_DATA_DIR}. "
            f"Found files: {[f.name for f in RAW_DATA_DIR.iterdir()]}"
        )
    
    logger.info(f"Found {len(csv_files)} raw CSV file(s): {[f.name for f in csv_files]}")


    PROCESSED_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")

    logger.info("Scanning raw trip CSVs via DuckDB...")
    
    # Step A: Identify date bounds and top N stations
    bounds_query = f"""
    SELECT
        CAST(DATE_TRUNC('day', MIN(CAST(started_at AS TIMESTAMP))) AS DATE) AS min_date,
        CAST(DATE_TRUNC('day', MAX(CAST(started_at AS TIMESTAMP))) AS DATE) AS max_date
    FROM read_csv_auto('{RAW_DATA_GLOB}')
    WHERE start_station_id IS NOT NULL;
    """
    cur = con.cursor()
    min_date, max_date = cur.execute(bounds_query).fetchall()[0]
    cur.close()

    start_str = str(min_date)
    end_str = str(max_date)
    logger.info(f"Detected Trip date range: {start_str} to {end_str}")

    # Step B: Fetch matching weather data and register as a DuckDB virtual table 
    df_weather = fetch_historical_weather(start_str, end_str)
    # con.register("weather_tbl", df_weather)

    # Step C: Create complete (Station x Hour) grid, fill missing hours with 0, and join weather
    cur = con.cursor()
    cur.register("weather_tbl", df_weather)

    pipeline_query = f"""
    WITH raw_trips AS (
        SELECT
            DATE_TRUNC('hour', CAST(started_at AS TIMESTAMP)) AS timestamp_hour,
            CAST(start_station_id AS VARCHAR) AS station_id,
            ANY_VALUE(start_station_name) AS station_name,
            AVG(start_lat) AS lat,
            AVG(start_lng) AS lng,
            COUNT(*) AS trip_count,
            SUM(CASE WHEN member_casual = 'member' THEN 1 ELSE 0 END) AS member_trips,
            SUM(CASE WHEN rideable_type = 'electric_bike' THEN 1 ELSE 0 END) as ebike_trips
        FROM read_csv_auto('{RAW_DATA_GLOB}')
        WHERE start_station_id IS NOT NULL
        GROUP BY 1, 2
    ),
    top_stations AS (
        SELECT 
            station_id,
            ANY_VALUE(station_name) AS station_name,
            AVG(lat) AS lat,
            AVG(lng) AS lng,
            SUM(trip_count) AS total_trips
        FROM raw_trips
        GROUP BY station_id
        ORDER BY total_trips DESC
        LIMIT {TOP_N_STATIONS}
    ),
    hour_spine AS (
        SELECT UNNEST(generate_series(
            TIMESTAMP '{start_str} 00:00:00',
            TIMESTAMP '{end_str} 23:00:00',
            INTERVAL '1 hour'    
        )) AS timestamp_hour
    ),
    complete_grid AS (
        SELECT 
            h.timestamp_hour,
            s.station_id,
            s.station_name,
            s.lat,
            s.lng
        FROM hour_spine h
        CROSS JOIN top_stations s
    )
    SELECT 
        g.timestamp_hour,
        g.station_id,
        g.station_name,
        g.lat,
        g.lng,
        COALESCE(t.trip_count, 0) AS trip_count,
        COALESCE(t.member_trips, 0) AS member_trips,
        COALESCE(t.ebike_trips, 0) AS ebike_trips,
        w.temp_c,
        w.precip_mm,
        w.wind_kmh,
        w.humidity_pct
    FROM complete_grid g
    LEFT JOIN raw_trips t
        ON g.timestamp_hour = t.timestamp_hour
        AND g.station_id = t.station_id
    INNER JOIN weather_tbl w
        ON g.timestamp_hour = w.timestamp_hour
    ORDER BY g.station_id, g.timestamp_hour
    """

    logger.info("Executing DuckDB panel join and exporting to Parquet...")
    cur.execute(
        f"COPY ({pipeline_query}) to '{PROCESSED_OUTPUT}' (FORMAT PARQUET, COMPRESSION ZSTD);"
    )
    cur.close()

    # Quick sanity check on the output file
    cur = con.cursor()
    row_count = cur.execute(f"SELECT COUNT(*) FROM '{PROCESSED_OUTPUT}'").fetchall()[0][0]
    zero_pct = cur.execute(
        f"SELECT ROUND(100.0 * SUM(CASE WHEN trip_count = 0 THEN 1 ELSE 0 END) / COUNT(*),2) FROM '{PROCESSED_OUTPUT}'"
    ).fetchall()[0][0]
    cur.close()
    con.close()

    logger.info(f"Success! Saved {row_count:,} rows to {PROCESSED_OUTPUT}")
    logger.info(f"Zero-demand hours accounted for: {zero_pct}%")


if __name__ == "__main__":
    build_processed_dataset()