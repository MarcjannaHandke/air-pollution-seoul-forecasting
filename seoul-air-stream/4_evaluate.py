"""Score the test forecasts and alerts, then write the run summary."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from seoulair.data import DATA, load_config, load_run_paths


def forecast_scores(data):
    return pd.Series(
        {
            "MAE": data["error"].mean(),
            "RMSE": np.sqrt((data["error"] ** 2).mean()),
            "n": len(data),
        }
    )


def alert_scores(predicted_alert, actual_bad):
    true_positives = (predicted_alert & actual_bad).sum()
    return {
        "precision": true_positives / max(predicted_alert.sum(), 1),
        "recall": true_positives / actual_bad.sum(),
        "F1": 2 * true_positives / (predicted_alert.sum() + actual_bad.sum()),
    }


def main():
    config = load_config()
    run_id, _, results_dir = load_run_paths()
    horizons = config["horizons"]
    alert_level = config["alert_level"]
    longest_horizon = max(horizons)
    test_start = pd.Timestamp(config["split"]["test_start"])
    test_end = pd.Timestamp(config["split"]["test_end"])
    test_year = test_start.year
    model_order = ["persistence", "lightgbm"]
    database_path = results_dir / "stream.sqlite"

    station_names = (
        pd.read_parquet(DATA / "stations.parquet")
        .set_index("station")["name"]
    )
    with closing(sqlite3.connect(database_path)) as connection:
        readings = pd.read_sql(
            "SELECT time, station, pm25 FROM readings",
            connection,
            parse_dates=["time"],
        )
        predictions = pd.read_sql(
            "SELECT * FROM predictions",
            connection,
            parse_dates=["time", "target_time"],
        )
        alerts = pd.read_sql(
            "SELECT * FROM alerts",
            connection,
            parse_dates=["time", "target_time"],
        )

    observed = readings.rename(columns={"time": "target_time", "pm25": "y"})

    # Match each forecast to the reading at its target time.
    predictions = predictions.merge(
        observed, on=["target_time", "station"]
    ).dropna(subset=["y", "yhat"])
    predictions["error"] = (predictions["yhat"] - predictions["y"]).abs()
    predictions["model"] = pd.Categorical(
        predictions["model"], model_order, ordered=True
    )

    alerts = alerts.merge(observed, on=["target_time", "station"])
    alerts = alerts.dropna(subset=["y", "prob"])
    alerts["bad"] = alerts["y"] > alert_level

    results = {}

    # Forecast accuracy by model and horizon.
    test_predictions = predictions[
        predictions["target_time"].between(test_start, test_end)
    ]
    forecast_sets = (
        (f"test_{test_year}", test_predictions),
        (f"all_{test_year}", predictions),
    )
    for label, forecast_data in forecast_sets:
        scores = (
            forecast_data.groupby(["horizon", "model"], observed=True)
            .apply(forecast_scores, include_groups=False)
            .reset_index()
        )
        scores["skill_vs_persistence"] = 1 - scores["MAE"] / scores.groupby(
            "horizon"
        )["MAE"].transform("first")
        results[f"forecast_{label}"] = scores

    # Monthly accuracy highlights seasonal differences.
    results["mae_by_month"] = (
        predictions.assign(month=predictions["target_time"].dt.month)
        .pivot_table(
            index=["horizon", "model"],
            columns="month",
            values="error",
            observed=True,
        )
        .round(2)
        .reset_index()
    )

    # Alert performance on the test period.
    test_alerts = alerts[alerts["target_time"].between(test_start, test_end)]
    alert_rows = []
    for horizon in horizons:
        horizon_predictions = test_predictions[
            test_predictions["horizon"] == horizon
        ]
        for model_name, rule in (
            ("persistence", "PM2.5 now > 35"),
            ("lightgbm", "forecast > 35"),
        ):
            model_predictions = horizon_predictions[
                horizon_predictions["model"] == model_name
            ]
            alert_rows.append(
                {
                    "horizon": horizon,
                    "method": rule,
                    **alert_scores(
                        model_predictions["yhat"] > alert_level,
                        model_predictions["y"] > alert_level,
                    ),
                }
            )

        horizon_alerts = test_alerts[test_alerts["horizon"] == horizon]
        alert_rows.append(
            {
                "horizon": horizon,
                "method": "alert model: probability > tuned cut-off",
                **alert_scores(
                    horizon_alerts["alert"] == 1,
                    horizon_alerts["bad"],
                ),
                "PR_AUC": average_precision_score(
                    horizon_alerts["bad"], horizon_alerts["prob"]
                ),
                "ROC_AUC": roc_auc_score(
                    horizon_alerts["bad"], horizon_alerts["prob"]
                ),
            }
        )
    results[f"alerts_test_{test_year}"] = pd.DataFrame(alert_rows)

    # Check whether predicted alert probabilities match observed rates.
    probability_bins = np.linspace(0, 1, 11)
    results["alert_calibration"] = (
        test_alerts.assign(
            bin=pd.cut(test_alerts["prob"], probability_bins, include_lowest=True)
        )
        .groupby(["horizon", "bin"], observed=True)
        .agg(
            mean_probability=("prob", "mean"),
            observed_share_bad=("bad", "mean"),
            n=("bad", "size"),
        )
        .reset_index()
        .assign(bin=lambda data: data["bin"].astype(str))
    )

    # Inspect the ten worst fine-dust days at the longest forecast horizon.
    city_daily_mean = readings.groupby(readings["time"].dt.floor("D"))["pm25"].mean()
    worst_days = city_daily_mean.nlargest(10)
    worst_day_rows = []
    for day, mean_pm25 in worst_days.items():
        day_predictions = predictions[
            (predictions["target_time"].dt.floor("D") == day)
            & (predictions["horizon"] == longest_horizon)
        ]
        day_alerts = alerts[
            (alerts["target_time"].dt.floor("D") == day)
            & (alerts["horizon"] == longest_horizon)
            & alerts["bad"]
        ]
        row = {"day": day.date(), "city_mean_pm25": round(mean_pm25, 1)}
        for model_name in model_order:
            row[f"MAE_{model_name}"] = round(
                day_predictions.loc[
                    day_predictions["model"] == model_name, "error"
                ].mean(),
                1,
            )
        row[f"bad_hours_warned_{longest_horizon}h_ahead"] = (
            round(day_alerts["alert"].mean(), 2) if len(day_alerts) else np.nan
        )
        worst_day_rows.append(row)
    results["worst_days"] = pd.DataFrame(worst_day_rows)

    # Compare pollution levels and long-horizon error across districts.
    district_results = readings.groupby("station").agg(
        mean_pm25=("pm25", "mean"),
        hours_bad=("pm25", lambda values: (values > alert_level).sum()),
    )
    long_horizon_errors = predictions[
        (predictions["model"] == "lightgbm")
        & (predictions["horizon"] == longest_horizon)
    ].groupby("station")["error"].mean()
    district_results[f"MAE_lightgbm_h{longest_horizon}"] = long_horizon_errors
    results["districts"] = (
        district_results.assign(name=station_names)
        .sort_values("hours_bad", ascending=False)
        .reset_index()
    )

    # Save the tables and a Markdown summary in the active run folder.
    summary_lines = ["# Results (generated by 4_evaluate.py)\n"]
    for name, table in results.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
        formatted_table = table.copy()
        for column in formatted_table.select_dtypes("float").columns:
            formatted_table[column] = formatted_table[column].map(
                lambda value: f"{value:.3f}"
            )

        summary_lines.extend(
            [
                f"\n## {name}\n",
                "| " + " | ".join(map(str, formatted_table.columns)) + " |",
                "|---" * len(formatted_table.columns) + "|",
            ]
        )
        summary_lines.extend(
            "| " + " | ".join(map(str, row)) + " |"
            for row in formatted_table.itertuples(index=False)
        )

    summary_path = results_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"Run ID: {run_id}")
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
