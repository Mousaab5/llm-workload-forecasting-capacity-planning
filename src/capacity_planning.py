"""Separate prefill and decode pools, assuming linear token throughput."""
import numpy as np
import pandas as pd


def compare(frame, prefill_rate=2000, decode_rate=200, target_load=0.8):
    rates = np.array([prefill_rate, decode_rate])
    if min(rates) <= 0 or not 0 < target_load <= 1:
        raise ValueError("Rates must be positive and target load in (0, 1]")
    observed = frame[["input_tokens", "output_tokens"]].to_numpy()
    result = {}
    for policy, prefix in [("Forecast", "forecast_"), ("Fixed historical P95", "historical_p95_")]:
        planned = frame[[prefix+"input_tokens", prefix+"output_tokens"]].to_numpy()
        gpus = np.maximum(1, np.ceil(planned / (300 * rates * target_load)))
        result[policy] = pd.DataFrame({
            "prefill_gpus": gpus[:, 0], "decode_gpus": gpus[:, 1],
            "gpu_hours": gpus.sum(axis=1) / 12,
            "over_capacity": (observed > gpus * rates * 300).any(axis=1)
        }, index=frame.index)
    result["Fixed two GPUs"] = pd.DataFrame({
        "prefill_gpus": 1, "decode_gpus": 1, "gpu_hours": 2 / 12,
        "over_capacity": (observed > rates * 300).any(axis=1)
    }, index=frame.index)
    return result
