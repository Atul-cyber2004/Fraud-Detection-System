"""Streamlit Operations Dashboard for the Fraud Detection System.

Every section includes plain-English explanations so anyone reviewing
the dashboard — interviewers, teammates, or stakeholders — immediately
understands what they're looking at and why it matters.
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE = os.getenv("API_URL", "http://api:8000")
REFRESH_TTL = 5  # seconds for cache TTL

FEATURE_META_PATH = Path(__file__).resolve().parents[2] / "model_artifacts" / "feature_meta.json"

st.set_page_config(
    page_title="Fraud Detection — Ops Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* ── Metric cards — dark-theme safe ── */
    [data-testid="stMetric"] {
        background: #1e2130;
        border: 1px solid #3a3f55;
        border-radius: 8px;
        padding: 12px 16px;
    }
    [data-testid="stMetric"] label {
        color: #a0a8c0 !important;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e8ecf4 !important;
    }

    /* ── Info boxes — semi-transparent on dark bg ── */
    .explain {
        background: rgba(74, 125, 255, 0.12);
        border-left: 4px solid #4a7dff;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #d0d6e6;
    }
    .explain strong { color: #e8ecf4; }
    .explain code {
        background: rgba(255,255,255,0.1);
        padding: 1px 5px;
        border-radius: 3px;
        color: #90caf9;
    }

    .explain-warn {
        background: rgba(255, 165, 0, 0.12);
        border-left: 4px solid #ffa500;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #d0d6e6;
    }
    .explain-warn strong { color: #ffd580; }

    .explain-danger {
        background: rgba(255, 75, 75, 0.12);
        border-left: 4px solid #ff4b4b;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #d0d6e6;
    }
    .explain-danger strong { color: #ff8a8a; }

    .explain-ok {
        background: rgba(0, 204, 150, 0.12);
        border-left: 4px solid #00cc96;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 14px;
        font-size: 0.92rem;
        line-height: 1.55;
        color: #d0d6e6;
    }
    .explain-ok strong { color: #66e8c4; }

    /* ── Financial metric cards ── */
    .fin-card {
        background: #1e2130;
        border: 1px solid #3a3f55;
        border-radius: 10px;
        padding: 18px 20px;
        text-align: center;
        margin-bottom: 10px;
    }
    .fin-card h3 {
        margin: 0 0 4px 0;
        font-size: 1.6rem;
        color: #e8ecf4;
    }
    .fin-card p {
        margin: 0;
        font-size: 0.88rem;
        color: #a0a8c0;
    }
    .fin-card-block  { border-left: 4px solid #FF4B4B; }
    .fin-card-review { border-left: 4px solid #FFA500; }
    .fin-card-approve { border-left: 4px solid #00CC96; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Decision color map (reused everywhere)
# ---------------------------------------------------------------------------
DECISION_COLORS = {
    "BLOCK": "#FF4B4B",
    "REVIEW": "#FFA500",
    "APPROVE": "#00CC96",
}

# ---------------------------------------------------------------------------
# Helper function for feature categorization
# ---------------------------------------------------------------------------


def _categorize_feature(name: str) -> str:
    """Assign a human-readable category to a feature name."""
    velocity_features = {
        "txn_count_1h", "txn_count_6h", "txn_count_24h",
        "total_spend_1h", "total_spend_6h", "total_spend_24h",
        "time_since_last_txn_seconds",
    }
    temporal_features = {"hour_of_day", "day_of_week", "is_weekend"}
    statistical_features = {
        "avg_spend_24h", "amt_zscore_24h", "amount_to_median_ratio",
    }
    diversity_features = {"unique_merchants_24h", "unique_categories_24h"}
    geographic_features = {"distance_km"}
    merchant_features = {"category_encoded"}

    if name in velocity_features:
        return "⚡ Velocity"
    elif name in temporal_features:
        return "🕐 Temporal"
    elif name in statistical_features:
        return "📐 Statistical"
    elif name in diversity_features:
        return "🎯 Diversity"
    elif name in geographic_features:
        return "🌍 Geographic"
    elif name in merchant_features:
        return "🏪 Merchant"
    elif name == "amount":
        return "💰 Transaction"
    else:
        return "📋 Other"

# ---------------------------------------------------------------------------
# API helpers (cached with short TTL for near-real-time updates)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=REFRESH_TTL)
def fetch_health():
    """Fetch system health check."""
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


@st.cache_data(ttl=REFRESH_TTL)
def fetch_metrics():
    """Fetch aggregate prediction metrics."""
    try:
        r = httpx.get(f"{API_BASE}/api/v1/metrics", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


@st.cache_data(ttl=REFRESH_TTL)
def fetch_predictions(limit: int = 200):
    """Fetch recent predictions."""
    try:
        r = httpx.get(
            f"{API_BASE}/api/v1/predictions/recent",
            params={"limit": limit},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        # Support both old (list) and new (dict with total) API response
        if isinstance(data, dict) and "predictions" in data:
            return data  # {"total": N, "predictions": [...]}
        return {"total": len(data), "predictions": data}
    except Exception:
        return None


@st.cache_data(ttl=REFRESH_TTL)
def fetch_drift():
    """Fetch data drift report."""
    try:
        r = httpx.get(f"{API_BASE}/api/v1/drift", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


@st.cache_data(ttl=60)
def load_feature_meta():
    """Load model feature metadata from local JSON."""
    try:
        if FEATURE_META_PATH.exists():
            with open(FEATURE_META_PATH) as f:
                return json.load(f)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Fetch all data upfront
# ---------------------------------------------------------------------------
health = fetch_health()
metrics = fetch_metrics()
# Fetch ALL predictions (not just 200)
_total_preds = metrics.get("total_predictions", 0) if metrics else 0
_fetch_limit = max(_total_preds, 1000)
predictions_raw = fetch_predictions(_fetch_limit)
drift = fetch_drift()
feature_meta = load_feature_meta()

# Build predictions DataFrame once
df_pred = None
if predictions_raw and (isinstance(predictions_raw, dict) and predictions_raw.get("predictions") or isinstance(predictions_raw, list)):
    _plist = predictions_raw["predictions"] if isinstance(predictions_raw, dict) else predictions_raw
    df_pred = pd.DataFrame(_plist)
    df_pred["timestamp"] = pd.to_datetime(df_pred["timestamp"])
    # Extract amount and distance from nested features dict
    if "features" in df_pred.columns:
        df_pred["amount"] = df_pred["features"].apply(
            lambda f: f.get("amount", 0) if isinstance(f, dict) else 0
        )
        df_pred["distance_km"] = df_pred["features"].apply(
            lambda f: f.get("distance_km", 0) if isinstance(f, dict) else 0
        )

# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("# 🛡️ Fraud Detection")
    st.markdown("**Real-Time Operations Dashboard**")
    st.divider()

    # Current model version
    if health:
        st.markdown("### 🤖 Active Model")
        st.code(health.get("version", "unknown"), language=None)
    else:
        st.markdown("### 🤖 Active Model")
        st.warning("API offline")

    st.divider()

    # Quick navigation
    st.markdown("### 📍 Quick Navigation")
    st.markdown("""
- [🏠 Project Overview](#real-time-fraud-detection-operations-dashboard)
- [💚 System Health](#1-system-health)
- [📊 Key Metrics](#2-key-metrics-all-time)
- [🔴 Live Predictions](#3-live-predictions-alerts)
- [📉 Data Drift](#4-data-drift-monitoring)
- [⚙️ Thresholds](#5-threshold-configuration)
- [🏆 Model Performance](#6-model-performance)
- [🏗️ System Architecture](#7-system-architecture)
- [📖 Usage Guide](#8-how-to-use-this-system)
    """)

    st.divider()

    # Auto-refresh toggle
    auto_refresh = st.toggle("🔄 Auto-Refresh (5s)", value=False)
    if auto_refresh:
        st.markdown(
            '<meta http-equiv="refresh" content="5">',
            unsafe_allow_html=True,
        )
        st.caption("Page will reload every 5 seconds.")

    st.divider()

    # Quick stats
    if metrics and metrics.get("total_predictions", 0) > 0:
        st.markdown("### ⚡ Quick Stats")
        st.metric("Predictions", f"{metrics['total_predictions']:,}")
        st.metric("Block Rate", f"{metrics['block_rate']:.2%}")
        st.metric("Avg Latency", f"{metrics['avg_inference_ms']:.1f} ms")

# ---------------------------------------------------------------------------
# SECTION A: Title + Project Overview
# ---------------------------------------------------------------------------

st.title("🛡️ Real-Time Fraud Detection — Operations Dashboard")

st.markdown("""
<div class="explain">
<strong>What is this?</strong>&nbsp; This is the live monitoring console for a
real-time transaction fraud detection system.
Every credit-card transaction flows through a machine-learning pipeline that
extracts 18 behavioural features (spending velocity, geographic distance, time
patterns, etc.), scores the transaction with an XGBoost model, and makes an
instant decision: <strong>APPROVE</strong>, <strong>REVIEW</strong>, or
<strong>BLOCK</strong>.
This dashboard gives operators, analysts, and stakeholders a single pane of
glass to see what the system is doing right now, whether the model is healthy,
and how to tune its behaviour — no ML expertise required.
</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# SECTION B: System Health
# ---------------------------------------------------------------------------

st.header("1️⃣  System Health")

st.markdown("""
<div class="explain">
Before looking at predictions, confirm the system is alive.
<strong>System Status</strong> tells you whether the FastAPI backend is responding.
<strong>Model Loaded</strong> means the ML model file was found on disk and loaded
into memory — if this is ❌, the system cannot score transactions.
<strong>Active Version</strong> shows which trained model checkpoint is serving
right now; the prefix tells you the algorithm
(<code>xgb_</code> = XGBoost, <code>lr_</code> = Logistic Regression,
<code>iforest_</code> = Isolation Forest) and the timestamp tells you when it
was trained.
</div>
""", unsafe_allow_html=True)

if health:
    h1, h2, h3 = st.columns(3)
    status = health.get("status", "unknown").upper()
    model_loaded = health.get("model_loaded", False)
    version = health.get("version", "unknown")

    h1.metric("System Status", status)
    h2.metric("Model Loaded", "✅ Yes" if model_loaded else "❌ No")
    h3.metric("Active Version", version)

    if status == "HEALTHY" and model_loaded:
        st.markdown("""
        <div class="explain-ok">
        ✅ All systems operational. The API is responding and the model is loaded
        and ready to score transactions.
        </div>
        """, unsafe_allow_html=True)
    elif not model_loaded:
        st.markdown("""
        <div class="explain-danger">
        ⚠️ The model is NOT loaded. The system cannot score transactions.
        Check the model artifacts directory and API logs.
        </div>
        """, unsafe_allow_html=True)
else:
    st.error("⚠️ Cannot reach the API. Is the FastAPI service running?")
    st.stop()

st.divider()

# ---------------------------------------------------------------------------
# SECTION C: Key Metrics
# ---------------------------------------------------------------------------

st.header("2️⃣  Key Metrics (All Time)")

st.markdown("""
<div class="explain">
Aggregate counts since the system started (or since the database was last reset).
These numbers answer the big-picture questions:
<ul style="margin:4px 0 0 0">
  <li><strong>Total Predictions</strong> — how many transactions have been scored by
      the model so far.</li>
  <li><strong>Block Rate</strong> — the percentage auto-declined. A healthy system
      usually blocks 1–5%. If this spikes above 5%, either real fraud increased or
      the model is over-triggering (too many false positives).</li>
  <li><strong>Review Rate</strong> — the percentage sent to the manual analyst queue.
      High review rates mean more human workload and slower response times.</li>
  <li><strong>Approved Count</strong> — transactions that sailed through with no issues.
      This should be the vast majority.</li>
  <li><strong>Avg Latency</strong> — time the model takes to return a decision.
      Under 10 ms is excellent for a payment gateway; above 50 ms warrants
      investigation.</li>
</ul>
</div>
""", unsafe_allow_html=True)

if metrics and metrics.get("total_predictions", 0) > 0:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Predictions", f"{metrics['total_predictions']:,}")

    block_rate = metrics.get("block_rate", 0)
    m2.metric("Block Rate", f"{block_rate:.2%}")

    m3.metric("Review Rate", f"{metrics.get('review_rate', 0):.2%}")
    m4.metric("Approved", f"{metrics.get('approve_count', 0):,}")
    m5.metric("Avg Latency", f"{metrics.get('avg_inference_ms', 0):.1f} ms")

    # Color-coded warning if block rate > 5%
    if block_rate > 0.05:
        st.markdown(f"""
        <div class="explain-danger">
        🚨 <strong>High Block Rate Alert:</strong> The block rate is
        <strong>{block_rate:.2%}</strong>, which exceeds the 5% healthy threshold.
        This could mean:<br/>
        • A genuine fraud wave — check the flagged transactions below.<br/>
        • The model is too aggressive — consider raising the block threshold
          in the Threshold Configuration section.<br/>
        • A data quality issue — sudden changes in input features can cause
          the model to over-trigger.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="explain-ok">
        ✅ Block rate is <strong>{block_rate:.2%}</strong> — within normal operating
        range (under 5%). The model is behaving as expected.
        </div>
        """, unsafe_allow_html=True)
else:
    st.info(
        "No predictions recorded yet. Stream some transactions to populate "
        "this section."
    )

st.divider()

# ---------------------------------------------------------------------------
# SECTION D: Live Predictions
# ---------------------------------------------------------------------------

st.header("3️⃣  Live Predictions & Alerts")

st.markdown("""
<div class="explain">
All scored transactions — this is the operational heart of the dashboard.
Analysts and on-call engineers spend most of their time here: spotting patterns,
confirming the model is behaving correctly, and triaging flagged transactions.
Each chart below highlights a different dimension of model behaviour.
</div>
""", unsafe_allow_html=True)

if df_pred is not None and not df_pred.empty:

    # -----------------------------------------------------------------------
    # Row 1: Decision Pie + Fraud Probability Over Time
    # -----------------------------------------------------------------------
    col_pie, col_scatter = st.columns([1, 2])

    with col_pie:
        st.subheader("🍩 Decision Split")
        st.markdown("""
        <div class="explain">
        How the all loaded predictions were classified. In a healthy production
        system, <strong>APPROVE</strong> (green) dominates at &gt;90%,
        <strong>REVIEW</strong> (orange) is a small slice, and
        <strong>BLOCK</strong> (red) is the thinnest.
        A sudden growth of the red slice signals either a fraud wave or a
        model issue that needs investigation.
        </div>
        """, unsafe_allow_html=True)

        counts = df_pred["decision"].value_counts()
        fig_pie = px.pie(
            names=counts.index,
            values=counts.values,
            color=counts.index,
            color_discrete_map=DECISION_COLORS,
            hole=0.45,
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}: %{value} txns (%{percent})<extra></extra>",
        )
        fig_pie.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10),
            height=340,
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_scatter:
        st.subheader("📈 Fraud Probability Over Time")
        st.markdown("""
        <div class="explain">
        Each dot is one transaction; the Y-axis is the model's fraud probability
        (0 = certainly legitimate, 1 = certainly fraud).
        The <span style="color:#FF4B4B"><strong>red dashed line at 0.50</strong></span>
        is the <strong>Block threshold</strong> — anything above gets auto-declined.
        The <span style="color:#FFA500"><strong>orange dashed line at 0.30</strong></span>
        is the <strong>Review threshold</strong> — scores between 0.30 and 0.50 are
        queued for a human analyst.
        Everything below 0.30 is approved instantly.
        </div>
        """, unsafe_allow_html=True)

        fig_scatter = px.scatter(
            df_pred,
            x="timestamp",
            y="fraud_probability",
            color="decision",
            color_discrete_map=DECISION_COLORS,
            hover_data=["transaction_id", "inference_ms", "anomaly_score"],
            opacity=0.7,
        )
        fig_scatter.add_hline(
            y=0.5, line_dash="dash", line_color="#FF4B4B", line_width=2,
            annotation_text="Block (0.50)",
            annotation_position="top right",
        )
        fig_scatter.add_hline(
            y=0.3, line_dash="dash", line_color="#FFA500", line_width=2,
            annotation_text="Review (0.30)",
            annotation_position="bottom right",
        )
        fig_scatter.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(t=10, b=10),
            xaxis_title="Time",
            yaxis_title="Fraud Probability",
            yaxis=dict(range=[-0.02, 1.02]),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # -----------------------------------------------------------------------
    # Row 2: Score Distribution + Inference Latency
    # -----------------------------------------------------------------------
    col_hist, col_lat = st.columns(2)

    with col_hist:
        st.subheader("📊 Score Distribution")
        st.markdown("""
        <div class="explain">
        A well-calibrated fraud model produces a <strong>bimodal</strong>
        histogram — most transactions cluster near 0 (clearly legitimate) with
        a small bump near 1 (clearly fraud). If you see scores piling up in
        the middle (0.3–0.6), the model is uncertain about many transactions
        and may need retraining on fresher data. The colour stacking shows
        which decision bucket each score fell into.
        </div>
        """, unsafe_allow_html=True)

        fig_score = px.histogram(
            df_pred,
            x="fraud_probability",
            nbins=50,
            color="decision",
            color_discrete_map=DECISION_COLORS,
            barmode="stack",
        )
        fig_score.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(t=10, b=10),
            xaxis_title="Fraud Probability",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_score, use_container_width=True)

    with col_lat:
        st.subheader("⚡ Inference Latency")
        st.markdown("""
        <div class="explain">
        How long each prediction took (in milliseconds). For a payment gateway,
        the target is <strong>&lt; 10 ms p99</strong> — meaning 99% of predictions
        should be under 10 ms. A long tail beyond 20 ms could mean the feature
        lookup is slow, the model is too large, or the server is under-resourced.
        </div>
        """, unsafe_allow_html=True)

        p50 = df_pred["inference_ms"].quantile(0.5)
        p95 = df_pred["inference_ms"].quantile(0.95)
        p99 = df_pred["inference_ms"].quantile(0.99)

        fig_lat = px.histogram(
            df_pred,
            x="inference_ms",
            nbins=40,
            color_discrete_sequence=["#636EFA"],
        )
        fig_lat.add_vline(
            x=p50, line_dash="dot", line_color="green",
            annotation_text=f"p50={p50:.1f}ms",
        )
        fig_lat.add_vline(
            x=p99, line_dash="dash", line_color="red",
            annotation_text=f"p99={p99:.1f}ms",
        )
        fig_lat.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(t=10, b=10),
            xaxis_title="Latency (ms)",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    # -----------------------------------------------------------------------
    # Row 3: Flagged Transactions Table
    # -----------------------------------------------------------------------
    st.subheader("🚨 Flagged Transactions (BLOCK + REVIEW)")
    st.markdown("""
    <div class="explain-warn">
    These are the transactions the model flagged for action. In a real payment
    system, <strong>BLOCK</strong> rows were auto-declined at the point of sale
    — the customer's card was frozen instantly.
    <strong>REVIEW</strong> rows went into a human analyst queue for manual
    investigation.
    The table is sorted by fraud probability (highest risk first) so analysts
    can prioritise the most dangerous transactions.
    </div>
    """, unsafe_allow_html=True)

    flagged = df_pred[df_pred["decision"].isin(["BLOCK", "REVIEW"])].sort_values(
        "fraud_probability", ascending=False,
    )
    if not flagged.empty:
        display_cols = [
            "timestamp", "transaction_id", "decision",
            "fraud_probability", "anomaly_score", "inference_ms",
        ]
        if "amount" in flagged.columns:
            display_cols.insert(4, "amount")
        if "distance_km" in flagged.columns:
            display_cols.append("distance_km")

        st.dataframe(
            flagged[[c for c in display_cols if c in flagged.columns]],
            use_container_width=True,
            height=320,
        )
    else:
        st.markdown("""
        <div class="explain-ok">
        ✅ No flagged transactions in the recent predictions. The model is
        quiet — all recent transactions scored below the review threshold.
        </div>
        """, unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Row 4: Financial Impact Estimator
    # -----------------------------------------------------------------------
    st.subheader("💰 Financial Impact Estimator")
    st.markdown("""
    <div class="explain">
    A rough estimate of the financial impact of the model's decisions over the
    all loaded predictions.
    <strong>Estimated $ Saved</strong> is the total dollar value of transactions
    the model <em>blocked</em> — if these were real fraud, this is money that
    didn't leave the customer's account.
    <strong>Estimated $ At Risk</strong> is the total dollar value of transactions
    sent to <em>review</em> — these are potentially fraudulent but haven't been
    confirmed yet, so the money may still be at risk until an analyst rules.
    <strong>Approved Volume</strong> is the total legitimate transaction value
    that flowed through without friction.
    </div>
    """, unsafe_allow_html=True)

    if "amount" in df_pred.columns:
        blocked_total = df_pred.loc[
            df_pred["decision"] == "BLOCK", "amount"
        ].sum()
        review_total = df_pred.loc[
            df_pred["decision"] == "REVIEW", "amount"
        ].sum()
        approved_total = df_pred.loc[
            df_pred["decision"] == "APPROVE", "amount"
        ].sum()

        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            st.markdown(f"""
            <div class="fin-card fin-card-block">
                <p>🛑 Estimated $ Saved (Blocked)</p>
                <h3>${blocked_total:,.2f}</h3>
                <p>{len(df_pred[df_pred['decision'] == 'BLOCK'])} transactions blocked</p>
            </div>
            """, unsafe_allow_html=True)
        with fc2:
            st.markdown(f"""
            <div class="fin-card fin-card-review">
                <p>⚠️ Estimated $ At Risk (In Review)</p>
                <h3>${review_total:,.2f}</h3>
                <p>{len(df_pred[df_pred['decision'] == 'REVIEW'])} transactions pending</p>
            </div>
            """, unsafe_allow_html=True)
        with fc3:
            st.markdown(f"""
            <div class="fin-card fin-card-approve">
                <p>✅ Approved Volume</p>
                <h3>${approved_total:,.2f}</h3>
                <p>{len(df_pred[df_pred['decision'] == 'APPROVE'])} transactions cleared</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info(
            "Amount data not available in prediction features. "
            "Financial impact cannot be estimated."
        )

else:
    st.info(
        "No predictions yet. Start streaming transactions to see this "
        "section light up."
    )

st.divider()

# ---------------------------------------------------------------------------
# SECTION E: Data Drift Monitoring
# ---------------------------------------------------------------------------

st.header("4️⃣  Data Drift Monitoring")

st.markdown("""
<div class="explain">
<strong>Why drift matters:</strong> ML models are trained on historical data. If the
<em>distribution</em> of live transactions shifts — people start spending more, a
new merchant category appears, fraud patterns change — the model's accuracy degrades
silently. This is called <strong>data drift</strong>, and it's the #1 reason production
ML models fail over time.
<br/><br/>
<strong>How we detect it:</strong> We compare the statistical distribution of each
input feature between the <em>training data</em> (reference) and
<em>recent production data</em> (current) using two tests:
<ul style="margin:4px 0 0 0">
  <li><strong>KS Statistic</strong> (Kolmogorov-Smirnov test) — measures the maximum
      gap between two cumulative distribution functions. A value above ~0.1 is a
      warning; above ~0.2 is serious drift. Think of it as asking: "how different are
      these two distributions at their worst point?"</li>
  <li><strong>PSI</strong> (Population Stability Index) — bins the data and compares
      the bin frequencies. PSI &lt; 0.1 = stable; 0.1–0.2 = moderate shift;
      &gt; 0.2 = significant population change. Banks commonly use PSI for
      regulatory model monitoring.</li>
</ul>
<strong>Alert Rate Shift</strong> tracks whether the overall percentage of
BLOCK + REVIEW decisions has changed compared to a historical baseline.
A sudden jump could mean a real fraud spike, or it could mean the model is
degrading and needs retraining.
</div>
""", unsafe_allow_html=True)

if drift:
    d1, d2, d3 = st.columns(3)

    total_monitored = drift.get("total_features_monitored", 0)
    features_drifted = drift.get("features_drifted", [])
    drift_detected = drift.get("drift_detected", False)
    alert_info = drift.get("alert_rate", {})

    d1.metric("Features Monitored", total_monitored)

    n_drifted = len(features_drifted)
    d2.metric(
        "Features Drifted",
        n_drifted,
        delta="⚠️ DRIFT DETECTED" if drift_detected else "✅ Stable",
        delta_color="inverse" if drift_detected else "off",
    )

    alert_val = alert_info.get("alert_rate", 0)
    d3.metric(
        "Alert Rate (Recent Window)",
        f"{alert_val:.2%}",
        delta="SHIFT vs baseline" if alert_info.get("shift_detected") else "Normal",
        delta_color="inverse" if alert_info.get("shift_detected") else "off",
    )

    # Alert rate shift warning
    if alert_info.get("shift_detected"):
        baseline = alert_info.get("baseline_rate", 0.05)
        st.markdown(f"""
        <div class="explain-danger">
        🚨 <strong>Alert Rate Shift Detected:</strong> The combined BLOCK + REVIEW
        rate is <strong>{alert_val:.1%}</strong>, which has shifted significantly from
        the expected baseline of <strong>{baseline:.1%}</strong>.<br/>
        This could indicate:
        <ul style="margin:4px 0 0 0">
          <li>A genuine fraud wave — check the flagged transactions table above.</li>
          <li>Model degradation — the model may need retraining on recent data.</li>
          <li>Data quality issues — a feature source may have changed its schema.</li>
        </ul>
        <strong>Action:</strong> Investigate the flagged transactions. If this persists,
        trigger a model retrain via the GitHub Actions pipeline.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="explain-ok">
        ✅ Alert rates are within normal bounds. The model's decision distribution
        is consistent with historical patterns.
        </div>
        """, unsafe_allow_html=True)

    # Feature-level drift bar chart
    details = drift.get("details", [])
    if details:
        st.subheader("Feature-Level Drift Scores")
        st.markdown("""
        <div class="explain">
        Each bar shows the KS statistic for one input feature. The
        <span style="color:#FFA500">orange dashed line at 0.1</span> is the
        warning threshold — features above this line have shifted enough to
        potentially degrade model accuracy. Red bars indicate drift was detected
        for that feature; green bars are stable.
        </div>
        """, unsafe_allow_html=True)

        df_drift = pd.DataFrame(details)
        fig_drift = px.bar(
            df_drift,
            x="feature_name",
            y="drift_score",
            color="drift_detected",
            color_discrete_map={True: "#FF4B4B", False: "#00CC96"},
            labels={"drift_score": "KS Statistic", "feature_name": "Feature"},
        )
        fig_drift.add_hline(
            y=0.1, line_dash="dash", line_color="#FFA500", line_width=2,
            annotation_text="Warning threshold (0.1)",
        )
        fig_drift.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(t=10, b=10),
            showlegend=True,
            legend_title_text="Drift Detected",
        )
        st.plotly_chart(fig_drift, use_container_width=True)
    else:
        st.info(
            "No feature-level drift data yet. Drift is computed when the drift "
            "monitor runs against a reference dataset. The alert-rate shift above "
            "is calculated from recent predictions alone."
        )
else:
    st.info("Drift monitor data not available. Is the API running?")

st.divider()

# ---------------------------------------------------------------------------
# SECTION F: Threshold Configuration
# ---------------------------------------------------------------------------

st.header("5️⃣  Threshold Configuration")

st.markdown("""
<div class="explain">
<strong>How decisions are made:</strong> The model outputs a probability between
0 and 1. Two thresholds turn that continuous score into a discrete action:
<ul style="margin:4px 0 0 0">
  <li><strong>Block Threshold</strong> (default 0.50) — any transaction scoring
      ≥ this value is instantly declined. Raising it means fewer false blocks but
      more real fraud slips through.</li>
  <li><strong>Review Threshold</strong> (default 0.30) — scores between Review and
      Block go to a human analyst queue. Lowering it catches more borderline fraud
      but increases analyst workload.</li>
  <li>Everything below the Review threshold is <strong>auto-approved</strong>.</li>
</ul>
<strong>The fundamental trade-off:</strong> Lower thresholds → catch more fraud but
block more legitimate customers (higher <em>false positive rate</em>). Higher
thresholds → fewer customer complaints but higher fraud losses. These sliders let
operators adjust in real time without redeploying the model.
</div>
""", unsafe_allow_html=True)

tc1, tc2, tc3 = st.columns([1, 1, 1])
with tc1:
    new_block = st.slider(
        "Block Threshold",
        min_value=0.10,
        max_value=1.00,
        value=0.50,
        step=0.05,
        help="Transactions scoring ≥ this are auto-declined.",
    )
with tc2:
    new_review = st.slider(
        "Review Threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.30,
        step=0.05,
        help="Scores between Review and Block go to analyst queue.",
    )
with tc3:
    st.write("")  # visual spacer
    st.write("")
    if st.button("🔄 Update Thresholds", use_container_width=True):
        if new_review >= new_block:
            st.error(
                "Review threshold must be lower than block threshold. "
                "Otherwise every reviewed transaction would also be blocked."
            )
        else:
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/v1/thresholds",
                    params={
                        "block_threshold": new_block,
                        "review_threshold": new_review,
                    },
                    timeout=5,
                )
                if resp.status_code == 200:
                    st.success(
                        f"✅ Thresholds updated: Block = {new_block}, "
                        f"Review = {new_review}"
                    )
                    st.cache_data.clear()
                else:
                    st.error(f"API returned {resp.status_code}: {resp.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

# --- What-If Threshold Analysis ---
if df_pred is not None and not df_pred.empty:
    st.subheader("🔮 What-If: Decision Rates at Different Thresholds")
    st.markdown("""
    <div class="explain">
    This chart simulates what would happen if you moved the Block threshold to
    different values. It uses the last 200 real predictions to show how the
    BLOCK / REVIEW / APPROVE split would change. The Review threshold is set
    proportionally at 60% of the Block threshold.
    Use this to find the sweet spot before committing a threshold change above.
    </div>
    """, unsafe_allow_html=True)

    probs = df_pred["fraud_probability"].values
    thresholds = np.arange(0.05, 0.96, 0.05)
    whatif_rows = []
    for t in thresholds:
        review_t = t * 0.6
        n_block = int((probs >= t).sum())
        n_review = int(((probs >= review_t) & (probs < t)).sum())
        n_approve = len(probs) - n_block - n_review
        whatif_rows.append({
            "Threshold": round(t, 2),
            "Block %": round(n_block / len(probs), 4),
            "Review %": round(n_review / len(probs), 4),
            "Approve %": round(max(n_approve, 0) / len(probs), 4),
        })

    df_whatif = pd.DataFrame(whatif_rows)
    fig_whatif = go.Figure()
    fig_whatif.add_trace(go.Scatter(
        x=df_whatif["Threshold"], y=df_whatif["Block %"],
        name="Block %", line=dict(color="#FF4B4B", width=3),
        mode="lines+markers",
    ))
    fig_whatif.add_trace(go.Scatter(
        x=df_whatif["Threshold"], y=df_whatif["Review %"],
        name="Review %", line=dict(color="#FFA500", width=3),
        mode="lines+markers",
    ))
    fig_whatif.add_trace(go.Scatter(
        x=df_whatif["Threshold"], y=df_whatif["Approve %"],
        name="Approve %", line=dict(color="#00CC96", width=3),
        mode="lines+markers",
    ))
    # Mark current threshold
    fig_whatif.add_vline(
        x=new_block, line_dash="dot", line_color="gray",
        annotation_text=f"Current ({new_block})",
    )
    fig_whatif.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Block Threshold",
        yaxis_title="Proportion of Transactions",
        yaxis=dict(tickformat=".0%"),
        height=380,
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_whatif, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# SECTION G: Model Performance & Comparison
# ---------------------------------------------------------------------------
st.header("6. Model Performance & Comparison")
st.markdown("""
<div class="explain">
<strong>Three models were trained on the Sparkov dataset</strong> (1.3M transactions, temporal split)
and evaluated on a held-out test set (555K transactions from a later time period).
This avoids data leakage — the model never sees future data during training.
<ul style="margin:4px 0 0 0">
  <li><strong>XGBoost</strong> (primary) — gradient-boosted trees with scale_pos_weight for class imbalance.</li>
  <li><strong>Logistic Regression</strong> (baseline) — linear model with SMOTE oversampling. Sets the performance floor.</li>
  <li><strong>Isolation Forest</strong> (anomaly) — unsupervised anomaly detector that catches novel fraud.</li>
</ul>
</div>
""", unsafe_allow_html=True)

if feature_meta:
    all_metrics = feature_meta.get("all_model_metrics", {})
    test_samples = feature_meta.get("test_samples", 0)
    test_fraud = feature_meta.get("test_fraud_count", 0)
    test_rate = feature_meta.get("test_fraud_rate", 0)

    if all_metrics:
        # --- Model Comparison Table ---
        st.subheader("📊 Model Comparison (Temporal Test Set)")
        st.markdown(f"""
        <div class="explain">
        Evaluated on <strong>{test_samples:,}</strong> test transactions
        (<strong>{test_fraud:,}</strong> fraud, <strong>{test_rate:.2%}</strong> rate)
        from a later time period than training data. Metrics at threshold = 0.50.
        </div>
        """, unsafe_allow_html=True)

        comp_rows = []
        for name in ["xgboost", "logistic_regression", "isolation_forest"]:
            m = all_metrics.get(name, {})
            if m:
                comp_rows.append({
                    "Model": name.replace("_", " ").title(),
                    "AUC-ROC": f"{m.get('auc_roc', 0):.4f}",
                    "PR-AUC": f"{m.get('auc_pr', 0):.4f}",
                    "Precision": f"{m.get('precision', 0):.1%}",
                    "Recall": f"{m.get('recall', 0):.1%}",
                    "F1 Score": f"{m.get('f1', 0):.4f}",
                    "Status": "✅ Active" if name == feature_meta.get("best_model") else "Backup",
                })
        if comp_rows:
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        # --- Bar chart comparison ---
        bar_data = []
        for name in ["xgboost", "logistic_regression", "isolation_forest"]:
            m = all_metrics.get(name, {})
            if m:
                label = name.replace("_", " ").title()
                for metric in ["auc_roc", "auc_pr", "f1"]:
                    bar_data.append({"Model": label, "Metric": metric.upper().replace("_", "-"), "Value": m.get(metric, 0)})
        if bar_data:
            fig_comp = px.bar(
                pd.DataFrame(bar_data), x="Metric", y="Value", color="Model",
                barmode="group", color_discrete_map={
                    "Xgboost": "#4a7dff", "Logistic Regression": "#ffa500", "Isolation Forest": "#00cc96"
                },
                title="Model Comparison — Key Metrics",
            )
            fig_comp.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                yaxis_range=[0, 1.05], height=400,
            )
            st.plotly_chart(fig_comp, use_container_width=True)

        # --- Threshold Sweep (XGBoost) ---
        xgb_metrics = all_metrics.get("xgboost", {})
        sweep = xgb_metrics.get("threshold_sweep", {})
        if sweep:
            st.subheader("🎯 XGBoost Threshold Analysis")
            st.markdown("""
            <div class="explain">
            The model outputs a probability (0–1). The <strong>threshold</strong> decides where to draw the line.
            A lower threshold catches more fraud (higher recall) but creates more false alarms (lower precision).
            A higher threshold is more precise but misses more fraud. The <strong>F1 score</strong> balances both.
            <br/><br/>
            <strong>Use this chart to pick the optimal threshold for your business:</strong>
            <ul style="margin:4px 0 0 0">
              <li>Minimize fraud losses → lower threshold (0.50–0.60), accept more false positives</li>
              <li>Minimize customer complaints → higher threshold (0.80–0.90), accept more missed fraud</li>
              <li>Best balance → pick the peak of the F1 curve</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

            sweep_rows = []
            for t, vals in sorted(sweep.items(), key=lambda x: float(x[0])):
                sweep_rows.append({
                    "Threshold": float(t),
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1": vals["f1"],
                    "Flagged (TP+FP)": vals["total_flagged"],
                    "Missed Fraud (FN)": vals["total_missed"],
                    "False Positives": vals["fp"],
                })
            df_sweep = pd.DataFrame(sweep_rows)

            # --- Threshold chart ---
            fig_thresh = go.Figure()
            fig_thresh.add_trace(go.Scatter(
                x=df_sweep["Threshold"], y=df_sweep["Precision"],
                name="Precision", line=dict(color="#4a7dff", width=3),
            ))
            fig_thresh.add_trace(go.Scatter(
                x=df_sweep["Threshold"], y=df_sweep["Recall"],
                name="Recall", line=dict(color="#ff4b4b", width=3),
            ))
            fig_thresh.add_trace(go.Scatter(
                x=df_sweep["Threshold"], y=df_sweep["F1"],
                name="F1 Score", line=dict(color="#00cc96", width=3, dash="dash"),
            ))
            # Mark optimal F1
            best_f1_row = df_sweep.loc[df_sweep["F1"].idxmax()]
            fig_thresh.add_annotation(
                x=best_f1_row["Threshold"], y=best_f1_row["F1"],
                text=f"Best F1={best_f1_row['F1']:.3f} @ {best_f1_row['Threshold']:.2f}",
                showarrow=True, arrowhead=2, arrowcolor="#00cc96",
                font=dict(color="#00cc96", size=12),
            )
            fig_thresh.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                title="Precision / Recall / F1 vs Threshold (XGBoost on Test Set)",
                xaxis_title="Classification Threshold",
                yaxis_title="Score",
                yaxis_range=[0, 1.05],
                height=450,
            )
            st.plotly_chart(fig_thresh, use_container_width=True)

            # --- Detailed threshold table ---
            st.markdown("**Detailed Threshold Breakdown:**")
            st.dataframe(df_sweep.style.format({
                "Threshold": "{:.2f}",
                "Precision": "{:.1%}",
                "Recall": "{:.1%}",
                "F1": "{:.4f}",
            }), use_container_width=True, hide_index=True)

            st.markdown("""
            <div class="explain-warn">
            <strong>Recommended thresholds:</strong><br/>
            • <strong>0.70</strong> — best for minimising fraud losses (95.9% recall, 1,382 false positives)<br/>
            • <strong>0.80</strong> — best balanced (95.0% recall, 1,002 false positives, F1=0.786)<br/>
            • <strong>0.90</strong> — best for minimising customer complaints (75.8% precision, 643 false positives)
            </div>
            """, unsafe_allow_html=True)

    else:
        st.info("Run training with `--save-metrics` to see full model comparison data.")

    # --- Feature columns ---
    st.subheader("📋 Feature Columns")
    feature_cols = feature_meta.get("feature_columns", [])
    if feature_cols:
        feat_df = pd.DataFrame({
            "#": range(1, len(feature_cols) + 1),
            "Feature Name": feature_cols,
            "Category": [_categorize_feature(f) for f in feature_cols],
        })
        st.dataframe(feat_df, use_container_width=True, height=300, hide_index=True)

    # --- Model artifacts ---
    st.subheader("📦 Trained Model Artifacts")
    artifacts_dir = FEATURE_META_PATH.parent
    if artifacts_dir.exists():
        best_version = feature_meta.get("best_version", "")
        anomaly_version = feature_meta.get("anomaly_version", "")
        model_files = sorted(artifacts_dir.glob("*.joblib"))
        if model_files:
            artifact_rows = []
            for mf in model_files:
                name = mf.stem
                size_kb = mf.stat().st_size / 1024
                if name.startswith("xgb"):
                    model_type = "XGBoost"
                elif name.startswith("lr"):
                    model_type = "Logistic Regression"
                elif name.startswith("iforest"):
                    model_type = "Isolation Forest"
                else:
                    model_type = "Scaler" if "scaler" in name else "Unknown"
                is_active = best_version in name or anomaly_version in name
                artifact_rows.append({
                    "File": mf.name,
                    "Model Type": model_type,
                    "Size (KB)": f"{size_kb:.1f}",
                    "Active": "\u2705" if is_active else "",
                })
            st.dataframe(pd.DataFrame(artifact_rows), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# SECTION H: System Architecture
# ---------------------------------------------------------------------------

st.header("7️⃣  System Architecture")

st.markdown("""
<div class="explain">
Understanding the system architecture helps operators diagnose issues and
understand data flow. Click below to see the full architecture diagram,
model explanations, feature engineering details, and decision logic — all
in one place.
</div>
""", unsafe_allow_html=True)

with st.expander("🏗️ Click to expand — Full Architecture Diagram & Technical Reference", expanded=False):

    st.markdown("""
    ### 🔄 Data Flow Architecture

    ```
    ┌─────────────┐     ┌──────────────────┐     ┌────────────────┐     ┌──────────┐
    │  Transaction │     │  Feature Engine   │     │   ML Models    │     │ Decision │
    │   Stream     │────▶│  (18 features)   │────▶│ XGBoost +      │────▶│  Engine  │
    │  (JSON/API)  │     │  Velocity, Geo,  │     │ Isolation      │     │ APPROVE/ │
    │              │     │  Time, Amount    │     │ Forest         │     │ REVIEW/  │
    └─────────────┘     └──────────────────┘     └────────────────┘     │ BLOCK    │
                                                                         └────┬─────┘
                                                                              │
                              ┌────────────────────────────────────────────────┤
                              │                                               │
                              ▼                                               ▼
                        ┌──────────┐                                   ┌──────────────┐
                        │ Database │                                   │  This        │
                        │ Postgres │                                   │  Dashboard   │
                        │ /SQLite  │                                   │  (Streamlit) │
                        └──────────┘                                   └──────────────┘
    ```

    ### 🤖 Model Details

    | Model | Type | Role | Training Approach |
    |-------|------|------|-------------------|
    | **XGBoost** | Supervised Classifier | Primary fraud scorer (probability 0→1) | Gradient-boosted trees with `scale_pos_weight` for class imbalance. Trained on labelled historical fraud data. |
    | **Logistic Regression** | Supervised Classifier | Baseline comparator | Linear model with SMOTE oversampling. Fast and interpretable. Sets performance floor. |
    | **Isolation Forest** | Unsupervised Anomaly Detector | Novelty detection | Isolates anomalies by random partitioning. No labels needed. Catches fraud patterns not in training data. |

    ### 📐 Feature Engineering (18 Features)

    | # | Feature | Category | Description |
    |---|---------|----------|-------------|
    | 1 | `amount` | Transaction | Dollar value of the transaction |
    | 2 | `hour_of_day` | Temporal | Hour (0–23) — fraud peaks at night |
    | 3 | `day_of_week` | Temporal | Day (0=Mon…6=Sun) |
    | 4 | `is_weekend` | Temporal | Binary weekend flag |
    | 5 | `category_encoded` | Merchant | Encoded merchant category (grocery, travel, etc.) |
    | 6 | `distance_km` | Geographic | Haversine distance from cardholder home to merchant |
    | 7 | `amount_to_median_ratio` | Statistical | Current amount ÷ cardholder's median — >3× is unusual |
    | 8 | `txn_count_1h` | Velocity | Transactions in last 1 hour |
    | 9 | `txn_count_6h` | Velocity | Transactions in last 6 hours |
    | 10 | `txn_count_24h` | Velocity | Transactions in last 24 hours |
    | 11 | `total_spend_1h` | Velocity | Total $ spent in last 1 hour |
    | 12 | `total_spend_6h` | Velocity | Total $ spent in last 6 hours |
    | 13 | `total_spend_24h` | Velocity | Total $ spent in last 24 hours |
    | 14 | `avg_spend_24h` | Statistical | Average transaction amount over 24 hours |
    | 15 | `time_since_last_txn_seconds` | Velocity | Gap since last transaction — short gaps = bot-like |
    | 16 | `amt_zscore_24h` | Statistical | Z-score of amount vs 24h mean — statistical anomaly flag |
    | 17 | `unique_merchants_24h` | Diversity | Distinct merchants visited in 24 hours |
    | 18 | `unique_categories_24h` | Diversity | Distinct merchant categories in 24 hours |

    ### ⚖️ Decision Logic

    ```
    if fraud_probability ≥ BLOCK_THRESHOLD (default 0.50):
        → BLOCK   (auto-decline, card frozen, alert issued)

    elif fraud_probability ≥ REVIEW_THRESHOLD (default 0.30):
        → REVIEW  (queued for human fraud analyst)

    else:
        → APPROVE (transaction proceeds normally)
    ```

    ### 📉 Drift Detection

    Models degrade when real-world data shifts away from training data. We
    monitor each feature's distribution with:

    - **KS Test** (Kolmogorov-Smirnov): Compares cumulative distributions.
      p-value < 0.01 → drift detected.
    - **PSI** (Population Stability Index): Bins the data and compares
      frequencies. PSI > 0.2 → significant population shift.

    When drift is detected, the system flags it on this dashboard and can
    trigger automated retraining via the GitHub Actions CI/CD pipeline.
    """)

st.divider()

# ---------------------------------------------------------------------------
# SECTION I: How to Use This System
# ---------------------------------------------------------------------------

st.header("8️⃣  How to Use This System")

st.markdown("""
<div class="explain">
This section is a quick-start guide for anyone who wants to run the fraud
detection system themselves — whether for a demo, local development, or
production deployment.
</div>
""", unsafe_allow_html=True)

with st.expander("📖 Click to expand — Step-by-Step Usage Guide", expanded=False):

    st.markdown("""
    ### 🖥️ Running Locally (Development)

    **Prerequisites:** Python 3.10+, pip, and optionally Docker.

    ```bash
    # 1. Clone the repository
    git clone <repo-url> && cd fraud-detection-system

    # 2. Create a virtual environment
    python -m venv .venv && source .venv/bin/activate

    # 3. Install dependencies
    pip install -r requirements.txt

    # 4. Set up the database (SQLite for local dev)
    python scripts/setup_db.py

    # 5. Train the models (downloads sample data + trains all 3 models)
    python scripts/train_models.py

    # 6. Start the FastAPI backend
    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

    # 7. In a new terminal, start the Streamlit dashboard
    API_URL=http://localhost:8000 streamlit run src/dashboard/streamlit_app.py

    # 8. In a third terminal, stream sample transactions
    python scripts/replay_stream.py
    ```

    ### 🐳 Running with Docker Compose (Recommended)

    ```bash
    # 1. Copy the environment file
    cp .env.example .env   # edit as needed

    # 2. Build and start all services
    docker compose up --build

    # Services:
    #   - API:       http://localhost:8000
    #   - Dashboard: http://localhost:8501
    #   - Postgres:  localhost:5432
    ```

    ### 🏭 Production Deployment

    For production, we recommend:

    1. **Database:** Use a managed PostgreSQL instance (AWS RDS, Cloud SQL, etc.)
    2. **API:** Deploy the FastAPI container behind a load balancer with
       auto-scaling (ECS, EKS, or Cloud Run).
    3. **Dashboard:** Deploy the Streamlit container as an internal tool
       behind your VPN or SSO.
    4. **Model Retraining:** Use the GitHub Actions workflow
       (`.github/workflows/retrain.yml`) to retrain on a schedule or
       when drift is detected.
    5. **Monitoring:** Set up alerts on the `/health` endpoint and the
       block rate metric.

    ### 🔧 Key Environment Variables

    | Variable | Default | Description |
    |----------|---------|-------------|
    | `API_URL` | `http://api:8000` | FastAPI backend URL |
    | `DATABASE_URL` | `sqlite:///data/fraud.db` | Database connection string |
    | `MODEL_DIR` | `model_artifacts/` | Path to trained model files |
    | `BLOCK_THRESHOLD` | `0.50` | Initial block threshold |
    | `REVIEW_THRESHOLD` | `0.30` | Initial review threshold |

    ### 🧪 Running Tests

    ```bash
    pytest -v                    # Run all tests
    pytest tests/ -k "test_api"  # Run API tests only
    ```
    """)

st.divider()

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------

st.caption(
    f"Dashboard auto-refreshes cached data every {REFRESH_TTL} seconds. "
    "Click below to force a full refresh."
)

col_refresh, col_ts = st.columns([1, 3])
with col_refresh:
    if st.button("🔄 Refresh Now", key="footer_refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
with col_ts:
    st.caption(f"Last loaded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

