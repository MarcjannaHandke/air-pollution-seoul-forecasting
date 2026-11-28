"""Step 2: train the forecast and alert models for every horizon.

Validation data picks the number of trees and the alert cut-off. Then each model is trained
again on train + validation. The test year is never touched here.
"""

import json

import numpy as np
import pandas as pd

from seoulair.data import DATA, create_run, load_config
from seoulair.features import feature_columns, split
from seoulair.models import add_alert_targets, refit_lightgbm, train_lightgbm

def main():
    config = load_config()
    features = add_alert_targets(pd.read_parquet(DATA / "features.parquet"), config)
    training_data, validation_data, _ = split(features, config)

    # Refit data: from train_start to the end of validation, minus the longest horizon
    refit_end = pd.Timestamp(config["split"]["val_end"]) - pd.Timedelta(
        hours=max(config["horizons"])
    )
    refit_start = pd.Timestamp(config["split"]["train_start"])
    refit_data = features[features["time"].between(refit_start, refit_end)]

    run_id, model_dir, results_dir = create_run()
    print(f"Run ID: {run_id}")

    importance = {"forecast": {}, "alert": {}}
    thresholds = {}
    for horizon in config["horizons"]:
        columns = ["station", *feature_columns(features, horizon)]

        # Forecast model: tune on validation, then refit
        tuned_forecast = train_lightgbm(
            training_data, validation_data, columns, f"y_h{horizon}", config
        )
        forecast_model = refit_lightgbm(
            refit_data, columns, f"y_h{horizon}", config, tuned_forecast.best_iteration
        )
        forecast_model.save_model(str(model_dir / f"lightgbm_h{horizon}.txt"))
        importance["forecast"][f"h{horizon}"] = pd.Series(
            forecast_model.feature_importance("gain"), index=columns
        )

        # Alert model: same idea
        tuned_alert = train_lightgbm(
            training_data, validation_data, columns, f"bad_h{horizon}", config,
            objective="binary",
        )
        alert_model = refit_lightgbm(
            refit_data,
            columns,
            f"bad_h{horizon}",
            config,
            tuned_alert.best_iteration,
            objective="binary",
        )
        alert_model.save_model(str(model_dir / f"alert_h{horizon}.txt"))
        importance["alert"][f"h{horizon}"] = pd.Series(
            alert_model.feature_importance("gain"), index=columns
        )

        # Pick the probability cut-off with the best F1 on validation
        validation_rows = validation_data[validation_data[f"bad_h{horizon}"].notna()]
        probabilities = tuned_alert.predict(
            validation_rows[columns], num_iteration=tuned_alert.best_iteration
        )
        actual_bad = validation_rows[f"bad_h{horizon}"].to_numpy() == 1

        f1_by_cutoff = {}
        for cutoff in np.arange(0.05, 0.95, 0.05):
            predicted_bad = probabilities > cutoff
            true_positives = (predicted_bad & actual_bad).sum()
            denominator = predicted_bad.sum() + actual_bad.sum()
            f1_by_cutoff[round(cutoff, 2)] = 2 * true_positives / denominator

        best_cutoff = max(f1_by_cutoff, key=f1_by_cutoff.get)
        thresholds[horizon] = best_cutoff
        print(
            f"h={horizon:>2}: forecast {tuned_forecast.best_iteration} trees, "
            f"alert {tuned_alert.best_iteration} trees, alert if probability > "
            f"{best_cutoff:.2f} (validation F1 {f1_by_cutoff[best_cutoff]:.3f})"
        )

    (model_dir / "alert_thresholds.json").write_text(json.dumps(thresholds))
    importance_files = {
        "forecast": "feature_importance.csv",
        "alert": "alert_feature_importance.csv",
    }
    for model_type, filename in importance_files.items():
        pd.DataFrame(importance[model_type]).sort_values("h1", ascending=False).to_csv(
            results_dir / filename
        )


if __name__ == "__main__":
    main()
