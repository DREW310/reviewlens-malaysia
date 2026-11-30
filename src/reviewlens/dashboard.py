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
    .block-container {max-width: 1180px; padding-top: 2rem;}
    [data-testid="stMetric"] {background: transparent; border: 1px solid #64748b; padding: 0.75rem;}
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


st.title("ReviewLens Malaysia")
st.caption("Analyse mobile app feedback, find recurring complaints, and prioritise negative reviews.")

connected, status_message = api_status()
if connected:
    st.success(f"API connected: {status_message}", icon="✅")
else:
    st.error(f"API unavailable at {API_URL}: {status_message}", icon="⚠️")

st.subheader("Batch review analysis")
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
    if st.button("Analyse pasted reviews", disabled=not pasted.strip() or not connected):
        rows = [line.strip() for line in pasted.splitlines() if line.strip()]
        buffer = BytesIO()
        pd.DataFrame({"text": rows}).to_csv(buffer, index=False)
        try:
            st.session_state["analysis"] = analyse_csv(buffer.getvalue(), "pasted_reviews.csv")
        except httpx2.HTTPError as exc:
            st.error(f"Analysis failed: {exc}")

with sample_tab:
    sample_frame = pd.read_csv(SAMPLE_PATH)
    st.dataframe(sample_frame, hide_index=True, use_container_width=True)
    if st.button("Analyse sample CSV", disabled=not connected):
        try:
            st.session_state["analysis"] = analyse_csv(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)
        except httpx2.HTTPError as exc:
            st.error(f"Analysis failed: {exc}")

analysis = st.session_state.get("analysis")
if analysis:
    summary = analysis["sentiment_summary"]
    columns = st.columns(4)
    columns[0].metric("Reviews", summary["total_reviews"])
    for column, label in zip(columns[1:], ("negative", "neutral", "positive"), strict=True):
        column.metric(label.title(), summary["counts"].get(label, 0))

    st.subheader("Sentiment distribution")
    chart_frame = pd.DataFrame.from_dict(summary["counts"], orient="index", columns=["reviews"])
    st.bar_chart(chart_frame, color="#2563eb")

    negative_rows = analysis["prioritised_negative_reviews"]
    st.subheader("Prioritised negative reviews")
    if negative_rows:
        negative_table = prediction_table(negative_rows)
        st.dataframe(
            negative_table[
                [
                    "row_number",
                    "text",
                    "complaint_area",
                    "negative_probability",
                    "priority_score",
                    "most_negative_sentence",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No reviews were predicted as negative.")

    st.subheader("Complaint areas")
    complaint_areas = analysis["complaint_areas"]
    if complaint_areas:
        st.bar_chart(pd.DataFrame.from_dict(complaint_areas, orient="index", columns=["reviews"]))
    else:
        st.info("No negative complaint areas were found.")

    analysed_frame = prediction_table(analysis["results"])
    st.download_button(
        "Download analysed CSV",
        analysed_frame.to_csv(index=False).encode(),
        file_name="reviewlens_analysis.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("Quick review check")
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
        st.metric("Predicted sentiment", result["label"].title(), f"{result['confidence']:.1%} confidence")
        st.json(result["probabilities"])
    except httpx2.HTTPError as exc:
        st.error(f"Prediction failed: {exc}")
