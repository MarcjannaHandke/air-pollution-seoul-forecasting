"""Step 3: replay the test year hour by hour, like a live feed, and save it to SQLite."""

import argparse
import json
import sqlite3
import time
from contextlib import closing

import lightgbm as lgb
import numpy as np
import pandas as pd

from seoulair.data import DATA, load_config, load_run_paths
from seoulair.models import persistence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", help="override the configured test start")
    parser.add_argument("--end", help="override the configured test end")
    parser.add_argument(
        "--speed",
        type=float,
        default=0,
        help="simulated hours per second (0 runs as fast as possible)",
    )
    parser.add_argument("--db", help="override the run-specific SQLite database path")
    args = parser.parse_args()

    config = load_config()
    run_id, model_dir, results_dir = load_run_paths()
    database_path = args.db or str(results_dir / "stream.sqlite")
    horizons = config["horizons"]
    start = pd.Timestamp(args.start or config["split"]["test_start"])
    end = pd.Timestamp(args.end or config["split"]["test_end"])
    if end < start:
        raise ValueError("stream end must be on or after stream start")

    # The models do not change during the replay, so we compute all forecasts up front
    features = pd.read_parquet(DATA / "features.parquet")
    period = features[(features["time"] >= start) & (features["time"] <= end)]
    if period.empty:
        raise ValueError(f"No feature rows found between {start} and {end}")

    readings = pd.read_parquet(DATA / "hourly.parquet", columns=["PM25"]).loc[period.index]
    thresholds = {
        int(horizon): value
        for horizon, value in json.loads(
            (model_dir / "alert_thresholds.json").read_text()
        ).items()
    }

    stream_data = period[["time", "station"]].copy()
    stream_data["pm25"] = readings["PM25"].to_numpy()
    for horizon in horizons:
        forecast_model = lgb.Booster(model_file=str(model_dir / f"lightgbm_h{horizon}.txt"))
        alert_model = lgb.Booster(model_file=str(model_dir / f"alert_h{horizon}.txt"))

        stream_data[f"persistence_h{horizon}"] = np.expm1(persistence(period))
        stream_data[f"lightgbm_h{horizon}"] = np.expm1(
            forecast_model.predict(period[forecast_model.feature_name()])
        )
        stream_data[f"prob_h{horizon}"] = alert_model.predict(
            period[alert_model.feature_name()]
        )

    with closing(sqlite3.connect(database_path)) as connection:
        for table_name in ("readings", "predictions", "alerts", "meta"):
            connection.execute(f"DROP TABLE IF EXISTS {table_name}")

        connection.executescript(
            """
            CREATE TABLE readings (time TEXT, station INT, pm25 REAL);
            CREATE TABLE predictions (
                time TEXT, target_time TEXT, station INT, horizon INT, model TEXT, yhat REAL
            );
            CREATE TABLE alerts (
                time TEXT, target_time TEXT, station INT, horizon INT, prob REAL, alert INT
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )

        # Write the data hour by hour, as if it was arriving live
        print(f"Streaming {stream_data['time'].nunique()} hours...")
        started_at = time.time()
        for index, (timestamp, hour_data) in enumerate(stream_data.groupby("time")):
            tick_started_at = time.time()
            current_time = timestamp.strftime("%Y-%m-%d %H:%M")
            station_ids = hour_data["station"].tolist()
            station_count = len(station_ids)

            connection.executemany(
                "INSERT INTO readings VALUES (?,?,?)",
                zip([current_time] * station_count, station_ids, hour_data["pm25"]),
            )

            for horizon in horizons:
                target_time = (timestamp + pd.Timedelta(hours=horizon)).strftime(
                    "%Y-%m-%d %H:%M"
                )
                for model_name in ("persistence", "lightgbm"):
                    connection.executemany(
                        "INSERT INTO predictions VALUES (?,?,?,?,?,?)",
                        zip(
                            [current_time] * station_count,
                            [target_time] * station_count,
                            station_ids,
                            [horizon] * station_count,
                            [model_name] * station_count,
                            hour_data[f"{model_name}_h{horizon}"],
                        ),
                    )

                probabilities = hour_data[f"prob_h{horizon}"]
                connection.executemany(
                    "INSERT INTO alerts VALUES (?,?,?,?,?,?)",
                    zip(
                        [current_time] * station_count,
                        [target_time] * station_count,
                        station_ids,
                        [horizon] * station_count,
                        probabilities,
                        (probabilities > thresholds[horizon]).astype(int),
                    ),
                )

            connection.execute(
                "INSERT OR REPLACE INTO meta VALUES ('last_time', ?)",
                (current_time,),
            )

            if args.speed or index % 24 == 0:
                connection.commit()
            if index % 720 == 0:
                elapsed = time.time() - started_at
                print(f"  {current_time} ({elapsed:.0f} s)")
            if args.speed:  # slow down to the requested number of hours per second
                elapsed = time.time() - tick_started_at
                time.sleep(max(0, 1 / args.speed - elapsed))

        connection.commit()
        connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_pred ON predictions(station, horizon, target_time)"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS ix_alert ON alerts(time, horizon)")
        connection.commit()

    elapsed = time.time() - started_at
    print(f"Done in {elapsed:.0f} s -> run {run_id}: {database_path}")


if __name__ == "__main__":
    main()
