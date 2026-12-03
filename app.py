
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BurstGPT | Capacity Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. COLOR PALETTE & CUSTOM CSS
# =========================================================

BG = "#0B1120"
SIDEBAR = "#111827"
PANEL = "#172235"
BLUE = "#3B82F6"
PURPLE = "#A78BFA"
TEAL = "#2DD4BF"
ORANGE = "#FBBF24"
RED = "#F87171"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"

st.markdown("""
<style>
.stApp {
    background-color: #0B1120;
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}
[data-testid="stSidebar"] * {
    color: #F8FAFC;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #F8FAFC;
}
div[data-testid="stMetric"] {
    background: #172235;
    border: 1px solid #263449;
    border-radius: 12px;
    padding: 17px;
}
div[data-testid="stMetricLabel"] {
    color: #94A3B8;
}
div[data-testid="stMetricValue"] {
    color: #F8FAFC;
}
div[data-testid="stMetricDelta"] {
    color: #2DD4BF;
}
.stSelectbox, .stSlider {
    color: #F8FAFC;
}
hr {
    border-color: #263449;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. DATA LOADING
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv(
        "data/processed/capacity_planning_results.csv",
        index_col="interval"
    )
    df.index = pd.to_numeric(df.index)
    return df.sort_index()

try:
    df = load_data()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("# BURSTGPT")
    st.caption("LLM CAPACITY INTELLIGENCE")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Overview",
            "Forecast Performance",
            "Workload Analytics",
            "Capacity Planning",
             "Scenario Simulator",
            "Data Explorer"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("### FILTERS")

    min_interval = int(df.index.min())
    max_interval = int(df.index.max())

    selected_range = st.slider(
        "Forecast interval range",
        min_value=min_interval,
        max_value=max_interval,
        value=(min_interval, max_interval)
    )

    filtered = df.loc[
        (df.index >= selected_range[0]) &
        (df.index <= selected_range[1])
    ].copy()

    st.divider()
    st.caption("PROJECT")
    st.caption("15-minute workload forecasting")
    st.caption("5-minute aggregation")

# =========================================================
# 5. GLOBAL HELPERS
# =========================================================

def page_header(title, subtitle):
    st.markdown(f"# {title}")
    st.markdown(
        f"<p style='color:{MUTED}; margin-top:-12px'>{subtitle}</p>",
        unsafe_allow_html=True
    )
    st.divider()


def chart_layout(fig, height=330):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color=WHITE),
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    fig.update_xaxes(gridcolor="#263449")
    fig.update_yaxes(gridcolor="#263449")
    return fig


def metric_card(label, value, color):
    st.markdown(
        f"""
        <div style="
            background:{PANEL};
            border:1px solid #263449;
            border-left:4px solid {color};
            border-radius:12px;
            padding:18px;
            min-height:105px;">
            <div style="color:{MUTED};font-size:13px;">{label}</div>
            <div style="color:{WHITE};font-size:27px;
                        font-weight:700;margin-top:8px;">
                {value}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 6. EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    page_header(
        "Executive Overview",
        "LLM workload intelligence | Forecasting and infrastructure capacity"
    )

    total_requests = filtered["actual_request_count"].sum()
    total_input = filtered["actual_input_tokens"].sum()
    total_output = filtered["actual_output_tokens"].sum()

    avg_prefill = filtered["prefill_utilization"].mean()
    avg_decode = filtered["decode_utilization"].mean()

    peak_prefill = filtered["prefill_utilization"].max()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL REQUESTS", f"{total_requests:,.0f}", BLUE)

    with c2:
        metric_card("INPUT TOKENS", f"{total_input:,.0f}", PURPLE)

    with c3:
        metric_card("OUTPUT TOKENS", f"{total_output:,.0f}", TEAL)

    with c4:
        metric_card("PEAK PREFILL UTILIZATION", f"{peak_prefill:.1f}%", ORANGE)
            # Peak-demand analysis
    peak_threshold = df["actual_request_count"].quantile(0.90)

    peak_intervals = filtered[
        filtered["actual_request_count"] >= peak_threshold
    ]

    peak_share = (
        len(peak_intervals) / len(filtered) * 100
        if len(filtered) > 0 else 0
    )

    p1, p2, p3 = st.columns(3)

    with p1:
        metric_card("90TH PERCENTILE THRESHOLD",
                    f"{peak_threshold:.0f} requests", ORANGE)

    with p2:
        metric_card("PEAK INTERVALS",
                    f"{len(peak_intervals):,}", RED)

    with p3:
        metric_card("PEAK INTERVAL SHARE",
                    f"{peak_share:.1f}%", PURPLE)

    st.markdown("### Workload monitoring")
    left, right = st.columns([1.6, 1])

    with left:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=filtered.index,
            y=filtered["actual_request_count"],
            name="Actual requests",
            line=dict(color=BLUE, width=1.5)
        ))

        fig.add_trace(go.Scatter(
            x=filtered.index,
            y=filtered["predicted_request_count"],
            name="Forecast requests",
            line=dict(color=ORANGE, width=1.5)
        ))

        fig.update_layout(title="Actual vs forecast request volume")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = go.Figure(data=[
            go.Bar(
                x=["Prefill", "Decode"],
                y=[avg_prefill, avg_decode],
                marker_color=[PURPLE, TEAL],
                text=[f"{avg_prefill:.1f}%", f"{avg_decode:.1f}%"],
                textposition="outside"
            )
        ])

        fig.add_hline(
            y=80,
            line_dash="dash",
            line_color=RED,
            annotation_text="80% threshold"
        )

        fig.update_layout(
            title="Average capacity utilization",
            yaxis_title="Utilization (%)"
        )

        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown("### Infrastructure allocation")

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "AVERAGE PREFILL GPUS",
            f"{filtered['recommended_prefill_gpus'].mean():.2f}",
            PURPLE
        )

    with b:
        metric_card(
            "AVERAGE DECODE GPUS",
            f"{filtered['recommended_decode_gpus'].mean():.2f}",
            TEAL
        )

    with c:
        breaches = (
            filtered["prefill_utilization_after_scaling"].gt(80).sum()
            + filtered["decode_utilization_after_scaling"].gt(80).sum()
        )
        metric_card("POST-SCALING THRESHOLD BREACHES", f"{breaches}", RED)

    st.caption(
        "Capacity estimates use illustrative throughput assumptions. "
        "They are not measured production GPU requirements."
    )


# =========================================================
# 7. FORECAST PERFORMANCE
# =========================================================

elif page == "Forecast Performance":

    page_header(
        "Forecast Performance",
        "Evaluate prediction quality across workload dimensions"
    )

    target_options = {
        "Request count": (
            "actual_request_count",
            "predicted_request_count"
        ),
        "Input tokens": (
            "actual_input_tokens",
            "predicted_input_tokens"
        ),
        "Output tokens": (
            "actual_output_tokens",
            "predicted_output_tokens"
        )
    }

    selected_target = st.selectbox(
        "Select forecasting target",
        list(target_options.keys())
    )

    actual_col, predicted_col = target_options[selected_target]

    actual = filtered[actual_col]
    predicted = filtered[predicted_col]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("MAE", f"{mae:,.2f}", BLUE)

    with c2:
        metric_card("RMSE", f"{rmse:,.2f}", ORANGE)

    with c3:
        metric_card("OBSERVATIONS", f"{len(filtered):,}", TEAL)

    left, right = st.columns(2)

    with left:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=filtered.index,
            y=actual,
            name="Actual",
            line=dict(color=BLUE)
        ))

        fig.add_trace(go.Scatter(
            x=filtered.index,
            y=predicted,
            name="Predicted",
            line=dict(color=ORANGE)
        ))

        fig.update_layout(title=f"{selected_target}: actual vs predicted")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = px.scatter(
            x=actual,
            y=predicted,
            labels={"x": "Actual", "y": "Predicted"},
            title="Prediction vs actual"
        )

        min_val = min(actual.min(), predicted.min())
        max_val = max(actual.max(), predicted.max())

        fig.add_shape(
            type="line",
            x0=min_val,
            y0=min_val,
            x1=max_val,
            y1=max_val,
            line=dict(color=RED, dash="dash")
        )

        st.plotly_chart(chart_layout(fig), use_container_width=True)

    residuals = predicted - actual

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            x=residuals,
            nbins=40,
            title="Forecast error distribution",
            labels={"x": "Prediction error"}
        )
        fig.update_traces(marker_color=PURPLE)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = px.scatter(
            x=actual,
            y=residuals,
            labels={"x": "Actual workload", "y": "Prediction error"},
            title="Prediction error vs actual workload"
        )
        fig.add_hline(y=0, line_dash="dash", line_color=RED)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown("### Model benchmark results")

    # Previously measured TEST-set results.
    benchmark = pd.DataFrame({
        "Target": [
            "Request count", "Input tokens", "Output tokens"
        ] * 3,
        "Model": (
            ["Naive"] * 3 +
            ["Linear Regression"] * 3 +
            ["XGBoost"] * 3
        ),
        "MAE": [
            101.83, 27893.92, 1744.88,
            99.50, 30133.40, 2099.25,
            160.97, 76259.27, 6302.67
        ]
    })

    fig = px.bar(
        benchmark,
        x="Target",
        y="MAE",
        color="Model",
        barmode="group",
        title="Test-set MAE comparison",
        color_discrete_map={
            "Naive": TEAL,
            "Linear Regression": BLUE,
            "XGBoost": ORANGE
        }
    )

    st.plotly_chart(chart_layout(fig, 400), use_container_width=True)

    st.caption(
        "Benchmark values are the previously recorded test-set results. "
        "The metrics above the charts are recalculated on the selected "
        "intervals and should not be confused with the full test-set benchmark."
    )


# =========================================================
# 8. WORKLOAD ANALYTICS
# =========================================================

elif page == "Workload Analytics":

    page_header(
        "Workload Analytics",
        "Explore temporal patterns, token demand and workload intensity"
    )

    metric_options = {
        "Request volume": "actual_request_count",
        "Input token demand": "actual_input_tokens",
        "Output token demand": "actual_output_tokens"
    }

    selected_metric = st.selectbox(
        "Workload metric",
        list(metric_options.keys())
    )

    metric_col = metric_options[selected_metric]

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            filtered,
            x=metric_col,
            nbins=40,
            title=f"{selected_metric} distribution"
        )
        fig.update_traces(marker_color=BLUE)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = px.box(
            filtered,
            y=metric_col,
            title=f"{selected_metric} variability"
        )
        fig.update_traces(marker_color=PURPLE)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown("### Workload intensity heatmap")

    heatmap_df = filtered.copy()
    heatmap_df["elapsed_day"] = heatmap_df.index // 288
    heatmap_df["interval_in_day"] = heatmap_df.index % 288

    pivot = heatmap_df.pivot_table(
        index="elapsed_day",
        columns="interval_in_day",
        values=metric_col,
        aggfunc="mean"
    )

    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Turbo",
        labels={
            "x": "5-minute interval within elapsed day",
            "y": "Elapsed day",
            "color": selected_metric
        },
        title=f"{selected_metric} across time"
    )

    st.plotly_chart(chart_layout(fig, 480), use_container_width=True)

    st.markdown("### Input vs output token demand")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=filtered.index,
        y=filtered["actual_input_tokens"],
        name="Input tokens",
        line=dict(color=PURPLE)
    ))

    fig.add_trace(go.Scatter(
        x=filtered.index,
        y=filtered["actual_output_tokens"],
        name="Output tokens",
        line=dict(color=TEAL)
    ))

    fig.update_layout(title="Input and output token demand over time")

    st.plotly_chart(chart_layout(fig), use_container_width=True)
        # Input/output token composition
    st.markdown("### Input vs output token mix")

    total_input = filtered["actual_input_tokens"].sum()
    total_output = filtered["actual_output_tokens"].sum()
    total_tokens = total_input + total_output

    if total_tokens > 0:

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "INPUT TOKEN SHARE",
                f"{total_input / total_tokens * 100:.1f}%",
                PURPLE
            )

        with c2:
            metric_card(
                "OUTPUT TOKEN SHARE",
                f"{total_output / total_tokens * 100:.1f}%",
                TEAL
            )

        with c3:
            ratio = total_input / total_output if total_output > 0 else 0
            metric_card(
                "INPUT / OUTPUT RATIO",
                f"{ratio:.2f}x" if total_output > 0 else "N/A",
                ORANGE
            )

        fig = go.Figure(data=[go.Pie(
            labels=["Input tokens", "Output tokens"],
            values=[total_input, total_output],
            hole=0.60,
            marker=dict(colors=[PURPLE, TEAL]),
            textinfo="label+percent"
        )])

        fig.update_layout(title="Total token composition")

        st.plotly_chart(chart_layout(fig), use_container_width=True)


# =========================================================
# 9. CAPACITY PLANNING
# =========================================================

elif page == "Capacity Planning":

    page_header(
        "Capacity Planning",
        "Translate predicted token demand into estimated GPU allocation"
    )

    left, right = st.columns(2)

    with left:
        metric_card(
            "MAX PREFILL UTILIZATION",
            f"{filtered['prefill_utilization'].max():.2f}%",
            PURPLE
        )

    with right:
        metric_card(
            "MAX DECODE UTILIZATION",
            f"{filtered['decode_utilization'].max():.2f}%",
            TEAL
        )

    st.markdown("### Predicted utilization")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=filtered.index,
        y=filtered["prefill_utilization"],
        name="Prefill",
        line=dict(color=PURPLE)
    ))

    fig.add_trace(go.Scatter(
        x=filtered.index,
        y=filtered["decode_utilization"],
        name="Decode",
        line=dict(color=TEAL)
    ))

    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color=RED,
        annotation_text="80% target utilization"
    )

    fig.update_layout(
        title="Estimated utilization before scaling",
        yaxis_title="Utilization (%)"
    )

    st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown("### Recommended GPU allocation")

    left, right = st.columns(2)

    with left:
        fig = px.line(
            filtered,
            x=filtered.index,
            y="recommended_prefill_gpus",
            title="Recommended prefill GPUs"
        )
        fig.update_traces(line_color=PURPLE)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = px.line(
            filtered,
            x=filtered.index,
            y="recommended_decode_gpus",
            title="Recommended decode GPUs"
        )
        fig.update_traces(line_color=TEAL)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown("### Utilization after scaling")

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            filtered,
            x="prefill_utilization_after_scaling",
            nbins=30,
            title="Prefill utilization after scaling"
        )
        fig.update_traces(marker_color=PURPLE)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        fig = px.histogram(
            filtered,
            x="decode_utilization_after_scaling",
            nbins=30,
            title="Decode utilization after scaling"
        )
        fig.update_traces(marker_color=TEAL)
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.caption(
        "The GPU recommendations assume linear throughput scaling and "
        "separate prefill/decode capacity pools. They are theoretical estimates, "
        "not validated production allocations."
    )


# =========================================================
# 10. DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    page_header(
        "Data Explorer",
        "Inspect actual workload, forecasts and capacity estimates"
    )

    st.markdown("### Dataset summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("ROWS", f"{len(filtered):,}", BLUE)

    with c2:
        metric_card("COLUMNS", f"{len(filtered.columns)}", PURPLE)

    with c3:
        metric_card(
            "MISSING VALUES",
            f"{filtered.isna().sum().sum():,}",
            ORANGE
        )

    st.markdown("### Filtered records")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=450
    )

    csv = filtered.to_csv(index=True).encode("utf-8")

    st.download_button(
        "Download filtered dataset",
        data=csv,
        file_name="burstgpt_capacity_results.csv",
        mime="text/csv"
    )

    st.markdown("### Statistical summary")

    st.dataframe(
        filtered.describe().T,
        use_container_width=True
    )

# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#64748B;font-size:12px;">
        BURSTGPT CAPACITY INTELLIGENCE |
        LLM WORKLOAD FORECASTING & PREDICTIVE CAPACITY PLANNING
    </div>
    """,
    unsafe_allow_html=True
)
