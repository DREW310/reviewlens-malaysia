"""One-page Streamlit client for the ReviewLens FastAPI service."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import httpx2
import pandas as pd
import streamlit as st

API_URL = os.getenv("REVIEWLENS_API_URL", "http://localhost:8000").rstrip("/")
SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "sample" / "reviews_example.csv"
REQUEST_TIMEOUT = 60.0

st.set_page_config(page_title="ReviewLens Malaysia", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_status() -> tuple[bool, str]:
    """Check whether the model service is ready."""
    try:
        response = httpx2.get(f"{API_URL}/health", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        return bool(payload.get("model_loaded")), payload.get("status", "unknown")
    except httpx2.HTTPError as exc:
        return False, str(exc)


def analyse_csv(csv_bytes: bytes, filename: str) -> dict[str, object]:
    """Send a CSV to FastAPI and return its JSON response."""
    response = httpx2.post(
        f"{API_URL}/api/v1/analyse",
        files={"file": (filename, csv_bytes, "text/csv")},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def prediction_table(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Flatten API rows for display and CSV download."""
    flattened = []
    for row in rows:
        item = {key: value for key, value in row.items() if key != "probabilities"}
        probabilities = row.get("probabilities", {})
        for label, value in probabilities.items():
            item[f"{label}_probability"] = value
        flattened.append(item)
    return pd.DataFrame(flattened)


connected, status_message = api_status()
heading, service = st.columns([4, 1], gap="large", vertical_alignment="center")
with heading:
    st.title("ReviewLens Malaysia")
    st.caption("Analyse app feedback, spot recurring complaints, and prioritise negative reviews.")
with service:
    if connected:
        st.success("Service ready", icon="✅")
    else:
        st.error("Service offline", icon="⚠️")

if not connected:
    st.caption(f"FastAPI is unavailable at {API_URL}: {status_message}")

with st.container(border=True):
    st.subheader("Batch review analysis")
    st.caption("Choose one input method. The included sample is synthetic and safe to explore.")
    upload_tab, paste_tab, sample_tab = st.tabs(["Upload CSV", "Paste reviews", "Use sample data"])

    with upload_tab:
        uploaded = st.file_uploader(
            "CSV columns: text (required), app_name, review_date, thumbs_up_count",
            type=["csv"],
        )
        if st.button("Analyse uploaded CSV", disabled=uploaded is None or not connected, type="primary"):
            try:
                st.session_state["analysis"] = analyse_csv(uploaded.getvalue(), uploaded.name)
            except httpx2.HTTPError as exc:
                st.error(f"Analysis failed: {exc}")

    with paste_tab:
        pasted = st.text_area("Enter one review per line", height=150)
        if st.button("Analyse pasted reviews", disabled=not pasted.strip() or not connected, type="primary"):
            rows = [line.strip() for line in pasted.splitlines() if line.strip()]
            buffer = BytesIO()
            pd.DataFrame({"text": rows}).to_csv(buffer, index=False)
            try:
                st.session_state["analysis"] = analyse_csv(buffer.getvalue(), "pasted_reviews.csv")
            except httpx2.HTTPError as exc:
                st.error(f"Analysis failed: {exc}")

    with sample_tab:
        sample_frame = pd.read_csv(SAMPLE_PATH)
        st.caption(f"{len(sample_frame)} example reviews covering positive, neutral, and negative feedback.")
        if st.button("Analyse sample CSV", disabled=not connected, type="primary"):
            try:
                st.session_state["analysis"] = analyse_csv(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)
            except httpx2.HTTPError as exc:
                st.error(f"Analysis failed: {exc}")
        with st.expander("Preview sample CSV"):
            st.dataframe(sample_frame, hide_index=True, width="stretch")

analysis = st.session_state.get("analysis")
if analysis:
    summary = analysis["sentiment_summary"]
    st.subheader("Analysis overview")
    columns = st.columns(4, gap="medium")
    columns[0].metric("Reviews", summary["total_reviews"], border=True)
    for column, label in zip(columns[1:], ("negative", "neutral", "positive"), strict=True):
        column.metric(label.title(), summary["counts"].get(label, 0), border=True)

    sentiment_column, complaint_column = st.columns([3, 2], gap="large")
    with sentiment_column:
        st.markdown("#### Sentiment distribution")
        sentiment_frame = pd.DataFrame(
            {
                "sentiment": ["Negative", "Neutral", "Positive"],
                "reviews": [summary["counts"].get(label, 0) for label in ("negative", "neutral", "positive")],
            }
        )
        st.vega_lite_chart(
            sentiment_frame,
            {
                "mark": {"type": "bar", "cornerRadiusEnd": 6, "tooltip": True},
                "encoding": {
                    "x": {
                        "field": "sentiment",
                        "type": "nominal",
                        "sort": ["Negative", "Neutral", "Positive"],
                        "axis": {"title": None, "labelAngle": 0},
                    },
                    "y": {
                        "field": "reviews",
                        "type": "quantitative",
                        "axis": {"title": "Reviews", "tickMinStep": 1},
                    },
                    "color": {
                        "field": "sentiment",
                        "type": "nominal",
                        "scale": {
                            "domain": ["Negative", "Neutral", "Positive"],
                            "range": ["#dc2626", "#64748b", "#16a34a"],
                        },
                        "legend": None,
                    },
                },
            },
            height=260,
            width="stretch",
            alt="Bar chart showing the number of negative, neutral, and positive reviews.",
        )

    with complaint_column:
        st.markdown("#### Complaint areas")
        complaint_areas = analysis["complaint_areas"]
        if complaint_areas:
            complaint_frame = pd.DataFrame(
                [
                    (area.replace("_", " ").capitalize(), count)
                    for area, count in sorted(complaint_areas.items(), key=lambda item: item[1], reverse=True)
                ],
                columns=["complaint area", "reviews"],
            )
            st.vega_lite_chart(
                complaint_frame,
                {
                    "mark": {"type": "bar", "cornerRadiusEnd": 6, "tooltip": True},
                    "encoding": {
                        "y": {
                            "field": "complaint area",
                            "type": "nominal",
                            "sort": "-x",
                            "axis": {"title": None, "labelLimit": 170},
                        },
                        "x": {
                            "field": "reviews",
                            "type": "quantitative",
                            "axis": {"title": "Reviews", "tickMinStep": 1},
                        },
                        "color": {"value": "#3b82f6"},
                    },
                },
                height=260,
                width="stretch",
                alt="Horizontal bar chart showing negative reviews by complaint area.",
            )
        else:
            st.info("No negative complaint areas were found.")

    negative_rows = analysis["prioritised_negative_reviews"]
    st.subheader("Prioritised negative reviews")
    if negative_rows:
        for row in negative_rows[:5]:
            complaint_area = str(row["complaint_area"]).replace("_", " ").capitalize()
            with st.container(border=True):
                st.markdown(f"**Row {row['row_number']} · {complaint_area}**")
                st.write(row["text"])
                st.caption(
                    f"Priority {float(row['priority_score']):.3f} · "
                    f"Negative probability {float(row['probabilities']['negative']):.3f}"
                )
                evidence = row.get("most_negative_sentence")
                if evidence and evidence != row["text"]:
                    st.caption(f"Supporting evidence: {evidence}")
        if len(negative_rows) > 5:
            st.caption(f"Showing the 5 highest-priority reviews out of {len(negative_rows)}.")
    else:
        st.info("No reviews were predicted as negative.")

    analysed_frame = prediction_table(analysis["results"])
    st.download_button(
        "Download analysed CSV",
        analysed_frame.to_csv(index=False).encode(),
        file_name="reviewlens_analysis.csv",
        mime="text/csv",
        type="primary",
    )

st.divider()
with st.expander("Quick single-review check"):
    st.caption("Use this for a fast prediction without preparing a CSV.")
    quick_text = st.text_area("Review text", key="quick_review", height=100)
    if st.button("Check review", disabled=not quick_text.strip() or not connected):
        try:
            response = httpx2.post(
                f"{API_URL}/api/v1/predict",
                json={"text": quick_text},
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            result = response.json()["results"][0]
            st.metric(
                "Predicted sentiment",
                result["label"].title(),
                f"{result['confidence']:.1%} confidence",
                border=True,
            )
            st.json(result["probabilities"])
        except httpx2.HTTPError as exc:
            st.error(f"Prediction failed: {exc}")
