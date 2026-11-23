"""All models. Forecasts are made in log(1 + PM2.5) space; np.expm1 turns them back into µg/m³.

  baselines   persistence (no change) and seasonal naive (same hour yesterday)
  LightGBM    gradient boosting on the feature table, one model per horizon
  GRU         recurrent neural network over the last 48 h of every station
  Online      River adaptive random forest that learns from every new reading (+ ADWIN drift detector)
  IForest     Isolation Forest on the anomaly features (sensor-fault detector)
"""

import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from river import drift, forest
from sklearn.ensemble import IsolationForest
from torch import nn

# ----------------------------------------------------------------------------- baselines
BASELINES = {
    "persistence": lambda feats, h: np.log1p(feats["pm_lag_0"].to_numpy()),
    "seasonal_naive": lambda feats, h: np.log1p(feats[f"pm_lag_{24 - h}"].to_numpy()),
}


# ----------------------------------------------------------------------------- LightGBM
def train_lightgbm(train, val, cols, h, cfg):
    """One booster for horizon h, early-stopped on the validation period."""
    tr, va = train[train[f"y_h{h}"].notna()], val[val[f"y_h{h}"].notna()]
    params = {**cfg["lightgbm"], "objective": "l2", "seed": cfg["seed"]}
    return lgb.train(
        params, lgb.Dataset(tr[cols], tr[f"y_h{h}"], categorical_feature=["station"]),
        num_boost_round=2000, valid_sets=[lgb.Dataset(va[cols], va[f"y_h{h}"])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


# ----------------------------------------------------------------------------- GRU
GRU_INPUTS = ["pm_lag_0", "PM10_now", "nb_pm_mean", "city_pm_mean", "SO2_now", "NO2_now", "O3_now", "CO_now"]


def gru_inputs(feats, n_stations):
    """Feature table -> array (station, time, input) with log-scaled PM values and cyclic time."""
    X = feats[GRU_INPUTS].to_numpy("float32", copy=True)
    X[:, :4] = np.log1p(np.clip(X[:, :4], 0, None))
    hour, month = feats["hour"].to_numpy(), feats["month"].to_numpy()
    cyc = [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
           np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)]
    X = np.column_stack([X, *cyc]).astype("float32")
    return X.reshape(-1, n_stations, X.shape[1]).transpose(1, 0, 2)


class GRUNet(nn.Module):
    """GRU over a 48 h window + station embedding; predicts a correction to the last value."""

    def __init__(self, n_inputs, n_stations, n_out, hidden):
        super().__init__()
        self.emb = nn.Embedding(n_stations, 8)
        self.gru = nn.GRU(n_inputs + 8, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x, station):
        e = self.emb(station)[:, None].expand(-1, x.shape[1], -1)
        out, _ = self.gru(torch.cat([x, e], -1))
        return x[:, -1, :1] * self.std0 + self.mean0 + self.head(out[:, -1])  # last log PM2.5 + correction


class GRUForecaster:
    def __init__(self, cfg, n_stations):
        self.cfg, self.n_stations, self.horizons = cfg["gru"], n_stations, cfg["horizons"]

    def _windows(self, Z, s, t):
        offsets = np.arange(-self.cfg["window"] + 1, 1)
        return torch.from_numpy(Z[s[:, None], t[:, None] + offsets]), torch.from_numpy(s)

    def fit(self, feats, train_end, val_end, seed=42):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        X = gru_inputs(feats, self.n_stations)
        Y = feats[[f"y_h{h}" for h in self.horizons]].to_numpy("float32")
        Y = Y.reshape(-1, self.n_stations, len(self.horizons)).transpose(1, 0, 2)
        times = feats["time"].unique()
        n_train = int((times <= pd.Timestamp(train_end)).sum())
        self.mean, self.std = np.nanmean(X[:, :n_train], (0, 1)), np.nanstd(X[:, :n_train], (0, 1)) + 1e-6
        Z = np.nan_to_num((X - self.mean) / self.std).astype("float32")

        def pairs(t_from, t_to, n):  # random (station, hour) windows with a known target
            s = rng.integers(0, self.n_stations, 3 * n)
            t = rng.integers(max(t_from, self.cfg["window"]), t_to, 3 * n)
            ok = ~np.isnan(Y[s, t]).any(1)
            return s[ok][:n], t[ok][:n]

        gap = max(self.horizons)  # keep training targets out of the validation period
        n_val = int((times <= pd.Timestamp(val_end)).sum())
        train_idx = pairs(0, n_train - gap, self.cfg["max_train_samples"])
        val_idx = pairs(n_train, n_val - gap, 20000)

        self.net = GRUNet(Z.shape[2], self.n_stations, len(self.horizons), self.cfg["hidden"])
        self.net.mean0, self.net.std0 = float(self.mean[0]), float(self.std[0])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"])
        best, best_state = np.inf, None
        for epoch in range(self.cfg["epochs"]):
            self.net.train()
            order = rng.permutation(len(train_idx[0]))
            for i in range(0, len(order), self.cfg["batch_size"]):
                b = order[i:i + self.cfg["batch_size"]]
                s, t = train_idx[0][b], train_idx[1][b]
                loss = nn.functional.mse_loss(self.net(*self._windows(Z, s, t)), torch.from_numpy(Y[s, t]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                s, t = val_idx
                val = nn.functional.mse_loss(self.net(*self._windows(Z, s, t)), torch.from_numpy(Y[s, t])).item()
            print(f"  GRU epoch {epoch + 1}: validation MSE {val:.4f}")
            if val < best:
                best, best_state = val, {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, feats):
        """Forecasts for every row of a full (time x station) feature table; NaN for the first 47 h."""
        self.net.eval()
        Z = np.nan_to_num((gru_inputs(feats, self.n_stations) - self.mean) / self.std).astype("float32")
        n_t = Z.shape[1]
        out = np.full((n_t, self.n_stations, len(self.horizons)), np.nan, dtype="float32")
        for t0 in range(self.cfg["window"] - 1, n_t, 2000):
            t = np.arange(t0, min(t0 + 2000, n_t))
            s, tt = np.repeat(np.arange(self.n_stations), len(t)), np.tile(t, self.n_stations)
            out[tt, s] = self.net(*self._windows(Z, s, tt)).numpy()
        return out.reshape(-1, len(self.horizons))  # rows in (time, station) order, like feats


# ----------------------------------------------------------------------------- online (River)
ONLINE_INPUTS = ["pm_lag_0", "pm_lag_1", "pm_lag_2", "pm_lag_3", "pm_lag_6", "pm_lag_23", "pm_mean_24",
                 "pm_max_24", "pm_diff_3", "PM10_now", "NO2_now", "CO_now", "nb_pm_mean", "nb_pm_diff",
                 "city_pm_mean", "city_pm_change_3", "hour", "month"]


LOG_INPUTS = {"pm_lag_0", "pm_lag_1", "pm_lag_2", "pm_lag_3", "pm_lag_6", "pm_lag_23", "pm_mean_24", "pm_max_24",
              "PM10_now", "nb_pm_mean", "city_pm_mean"}


def online_x(row):
    """River needs plain dicts without NaN; PM values go on a log scale like the target."""
    return {k: -1.0 if math.isnan(v) else math.log1p(max(v, 0)) if k in LOG_INPUTS else float(v)
            for k, v in row.items()}


class OnlineForecaster:
    """Predict first, learn later: the truth for a forecast made at t arrives at t + h."""

    def __init__(self, cfg):
        self.horizons = cfg["horizons"]
        self.models = {h: forest.ARFRegressor(n_models=cfg["online"]["n_models"], seed=cfg["seed"])
                       for h in self.horizons}
        self.adwin = {h: drift.ADWIN() for h in self.horizons}
        self.pending = {}  # forecast time -> (stations, inputs, predictions)
        self.drifts = []   # (time, horizon) whenever ADWIN sees the error level change

    def predict(self, t, rows):
        xs = [online_x(r) for r in rows[ONLINE_INPUTS].to_dict("records")]
        last = np.log1p(rows["pm_lag_0"].fillna(0).to_numpy())
        preds = {}
        for h, m in self.models.items():
            p = np.array([m.predict_one(x) for x in xs])
            preds[h] = np.where(p == 0, last, p)  # an untrained model returns 0 -> use persistence
        self.pending[t] = (rows["station"].to_numpy(), xs, preds)
        return preds

    def learn(self, t, truth):
        """truth: clean PM2.5 at hour t, indexed by station."""
        for h in self.horizons:
            made = t - pd.Timedelta(hours=h)
            if made not in self.pending:
                continue
            stations, xs, preds = self.pending[made]
            for x, y, p in zip(xs, truth.reindex(stations).to_numpy(), preds[h]):
                if not np.isnan(y):
                    self.models[h].learn_one(x, math.log1p(y))
                    self.adwin[h].update(abs(math.expm1(p) - y))
                    if self.adwin[h].drift_detected:
                        self.drifts.append((t, h))
        self.pending.pop(t - pd.Timedelta(hours=max(self.horizons)), None)


# ----------------------------------------------------------------------------- fault detector
def anomaly_inputs(af):
    return [c for c in af.columns if c.endswith(("_level", "_nb_dev", "_jump", "_flat6"))]


def train_iforest(train, val, cfg):
    """Isolation Forest on hours without obvious problems; threshold = top 1 % of validation scores."""
    cols = anomaly_inputs(train)
    ok = train[~train["rule_flag"] & train["PM25_level"].notna()].sample(300000, random_state=cfg["seed"])
    fill = ok[cols].median()
    model = IsolationForest(n_estimators=200, random_state=cfg["seed"], n_jobs=-1).fit(ok[cols].fillna(fill))
    bundle = {"model": model, "cols": cols, "fill": fill}
    bundle["threshold"] = float(np.quantile(iforest_score(bundle, val), 1 - cfg["anomaly"]["contamination"]))
    return bundle


def iforest_score(bundle, af):
    """Higher = more unusual."""
    return -bundle["model"].score_samples(af[bundle["cols"]].fillna(bundle["fill"]))
