from pathlib import Path

import pandas as pd
import streamlit as st

from src.capacity_planning import compare

DATA = Path(__file__).resolve().parent / "data/processed"
st.set_page_config(page_title="BurstGPT capacity planning", layout="wide")
st.title("BurstGPT capacity planning")
st.caption("Historical replay · 15-minute forecast horizon · five-minute demand intervals")
data = pd.read_csv(DATA / "holdout.csv", index_col="interval")
scores = pd.read_csv(DATA / "benchmarks.csv")
bounds = st.sidebar.slider("Target interval", int(data.index.min()), int(data.index.max()),
                           (int(data.index.min()), int(data.index.max())))
frame = data.loc[bounds[0]:bounds[1]]
st.sidebar.header("Capacity assumptions")
prefill = st.sidebar.number_input("Prefill tokens / GPU-second", min_value=1, value=2000)
decode = st.sidebar.number_input("Decode tokens / GPU-second", min_value=1, value=200)
load = st.sidebar.slider("Target load (%)", 10, 100, 80)
policies = compare(frame, prefill, decode, load / 100)
overview, forecast, sizing, explorer = st.tabs(
    ["Decision brief", "Forecast performance", "Capacity scenarios", "Workload data"])
with overview:
    st.header("Which GPU policy should the service owner pilot?")
    st.write("Choose how often demand may exceed capacity in this replay. "
             "Compare the GPU-hours each policy needs, then inspect a peak interval "
             "to see where users could experience delays.")
    cols = st.columns(3)
    cols[0].metric("Observed requests", f"{frame.requests.sum():,}")
    cols[1].metric("Five-minute intervals", f"{len(frame):,}")
    cols[2].metric("Replay duration", f"{len(frame)/12:.1f} hours")
    summary = pd.DataFrame([
        {"Policy": name, "Allocated GPU-hours": values.gpu_hours.sum(),
         "Intervals over capacity": values.over_capacity.sum(),
         "Intervals over capacity (%)": 100 * values.over_capacity.mean()}
        for name, values in policies.items()]).set_index("Policy")
    st.dataframe(summary)
    st.subheader("Recommendations")
    budget = st.number_input("Maximum overloaded intervals in the selected period",
                             min_value=0, max_value=len(frame), value=min(5, len(frame)))
    eligible = summary[summary["Intervals over capacity"] <= budget].sort_values(
        ["Allocated GPU-hours", "Intervals over capacity"])
    if eligible.empty:
        minimum = int(summary["Intervals over capacity"].min())
        st.warning(f"No tested policy meets this limit. The lowest observed count was {minimum}. "
                   "Try a lower target load in the sidebar to reserve more capacity.")
    else:
        best = eligible.iloc[0]
        st.success(f"Pilot candidate: {best.name}. It meets your limit with "
                   f"{int(best['Intervals over capacity'])} overloaded intervals and "
                   f"{best['Allocated GPU-hours']:,.2f} modeled GPU-hours, the lowest "
                   "allocation among qualifying policies.")
    st.caption("This is a retrospective comparison for the selected trace. "
               "The overload limit is a planning assumption.")
    with st.expander("How would we test this with a client?", expanded=True):
        st.markdown("**Product and design** — Ask users where delays hurt most: waiting for "
                    "the first word or waiting between words. Agree on a measurable latency "
                    "target for each with the service owner.")
        st.markdown("**Platform engineering** — Replay peak arrivals on the intended GPUs. "
                    "Measure input and output throughput separately. Check whether added "
                    "capacity is ready within the ten-minute lead time.")
        st.markdown("**Finance and the service owner** — Compare billed GPU-hours and peak "
                    "latency against the current policy in a limited pilot. Expand only if "
                    "both meet the agreed targets. Give the on-call team a tested way to "
                    "restore the current configuration.")
with forecast:
    target = st.selectbox("Workload", ["requests", "input_tokens", "output_tokens"])
    st.line_chart(frame[[target, "forecast_"+target]])
    st.subheader("Full validation and test periods")
    st.write("Mean absolute error is measured in requests or tokens per five minutes. The lowest validation error determined the deployed forecast for each target.")
    st.dataframe(scores[scores.target == target].set_index("model"))
with sizing:
    st.write("Each pool has at least one GPU. Fixed capacity covers the pre-test 95th percentile at the chosen target load. Forecast capacity can change every five minutes.")
    policy = st.radio("Inspect allocation policy", list(policies), horizontal=True)
    allocation = policies[policy]
    st.line_chart(allocation[["prefill_gpus", "decode_gpus"]])
    st.subheader("Investigate a five-minute interval")
    only_misses = st.checkbox("Show only overloaded intervals", value=True)
    intervals = allocation.index[allocation.over_capacity] if only_misses else allocation.index
    if intervals.empty:
        st.info("No overloaded intervals for this selection. Clear the filter to inspect any interval.")
    else:
        window = st.selectbox("Interval to inspect", intervals)
        row = frame.loc[window]
        fleet = allocation.loc[window]
        detail = pd.DataFrame({
            "Observed tokens": [row.input_tokens, row.output_tokens],
            "Forecast tokens": [row.forecast_input_tokens, row.forecast_output_tokens],
            "Available token capacity": [300 * prefill * fleet.prefill_gpus,
                                         300 * decode * fleet.decode_gpus]
        }, index=["Prefill", "Decode"])
        detail["Tokens above capacity"] = (detail["Observed tokens"] -
                                          detail["Available token capacity"]).clip(lower=0)
        st.bar_chart(detail[["Observed tokens", "Available token capacity"]], stack=False)
        st.dataframe(detail, column_config={col: st.column_config.NumberColumn(format="%.0f")
                                           for col in detail.columns})
    st.caption("A window counts once if either pool exceeds 100% of its assumed throughput. Shorter bursts can be hidden by aggregation.")
with explorer:
    st.line_chart(frame[["input_tokens", "output_tokens"]])
    st.dataframe(frame)
    st.download_button("Download selected intervals", frame.to_csv(), "workload.csv")
