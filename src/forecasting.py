"""Replay a 15-minute-ahead forecast from the bundled request trace."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["requests", "input_tokens", "output_tokens"]
OUTPUT = ROOT / "data/processed"


def workload():
    raw = pd.read_csv(ROOT / "data/raw/BurstGPT_1.csv")
    fields = ["Timestamp", "Request tokens", "Response tokens"]
    if raw[fields].isna().any().any() or (raw[fields] < 0).any().any():
        raise ValueError("Expected nonnegative timestamps and token counts")
    bins = raw.groupby(raw.Timestamp // 300).agg(
        requests=("Timestamp", "size"), input_tokens=("Request tokens", "sum"),
        output_tokens=("Response tokens", "sum"))
    # Retain internal empty bins. Drop boundary bins with uncertain exposure.
    return bins.reindex(range(bins.index.min()+1, bins.index.max()), fill_value=0)


def replay():
    demand = workload()
    rows = demand.iloc[290:].copy()
    train_end, val_end = int(len(rows)*0.6), int(len(rows)*0.8)
    benchmarks = []
    for target in TARGETS:
        series = demand[target]
        known = series.shift(3)
        features = pd.DataFrame(dict(latest=known, hour=known.rolling(12).mean(),
                                     day=series.shift(288))).loc[rows.index]
        model = LinearRegression().fit(features.iloc[:train_end-3], rows[target].iloc[:train_end-3])
        forecasts = {"Persistence": features.latest, "Hourly mean": features.hour,
                     "Previous day": features.day, "Linear regression": pd.Series(
                         model.predict(features).clip(0), index=rows.index)}
        scores = {}
        for name, prediction in forecasts.items():
            error = (prediction - rows[target]).abs()
            scores[name] = error.iloc[train_end:val_end-3].mean()
            benchmarks.append(dict(target=target, model=name, validation_mae=scores[name],
                                   test_mae=error.iloc[val_end:].mean()))
        winner = min(scores, key=scores.get)
        rows["forecast_"+target] = forecasts[winner]
        for record in benchmarks:
            if record["target"] == target:
                record["selected"] = record["model"] == winner
    test = rows.iloc[val_end:].copy()
    # Fixed comparator sized from demand known before the test period.
    for target in TARGETS[1:]:
        test["historical_p95_"+target] = rows[target].iloc[:val_end-3].quantile(.95)
    return test, pd.DataFrame(benchmarks)


if __name__ == "__main__":
    test, scores = replay()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    test.to_csv(OUTPUT / "holdout.csv", index_label="interval")
    scores.to_csv(OUTPUT / "benchmarks.csv", index=False)
    print(scores.to_string(index=False))
    print(test.index.min(), test.index.max(), len(test), test.requests.sum())
