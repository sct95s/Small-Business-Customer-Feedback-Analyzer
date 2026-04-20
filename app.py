from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from feedback_analyzer import (
    analyze_feedback,
    build_recommendations,
    ensure_required_columns,
    get_date_range,
    load_data,
    sentiment_summary,
)

st.set_page_config(
    page_title="Customer Feedback Analyzer",
    page_icon="📊",
    layout="wide",
)

SAMPLE_PATH = Path(__file__).parent / "sample_feedback.csv"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def show_overview(analyzed_df: pd.DataFrame) -> None:
    total_reviews, avg_rating, positive_pct, negative_pct = sentiment_summary(analyzed_df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total reviews", f"{total_reviews:,}")
    col2.metric("Average rating", avg_rating)
    col3.metric("Positive feedback", positive_pct)
    col4.metric("Negative feedback", negative_pct)

    left, right = st.columns(2)

    with left:
        st.subheader("Sentiment distribution")
        sentiment_counts = (
            analyzed_df["sentiment_label"]
            .value_counts()
            .rename_axis("sentiment")
            .reset_index(name="count")
        )
        st.bar_chart(sentiment_counts.set_index("sentiment"))

    with right:
        st.subheader("Top issue categories")
        issue_counts = (
            analyzed_df[analyzed_df["primary_category"] != "Other"]
            ["primary_category"]
            .value_counts()
            .rename_axis("category")
            .reset_index(name="count")
        )
        if issue_counts.empty:
            st.info("No issue categories were detected in the current data.")
        else:
            st.bar_chart(issue_counts.set_index("category"))

    st.subheader("Volume over time")
    if analyzed_df["parsed_date"].notna().any():
        daily = (
            analyzed_df.dropna(subset=["parsed_date"])
            .assign(day=lambda df: df["parsed_date"].dt.date)
            .groupby("day")
            .size()
            .rename("reviews")
        )
        st.line_chart(daily)
    else:
        st.info("No valid dates found, so the time trend chart is hidden.")


def show_recommendations(analyzed_df: pd.DataFrame) -> None:
    recommendations = build_recommendations(analyzed_df)

    st.subheader("Recommended actions")
    if not recommendations:
        st.success("No urgent issues detected. Keep monitoring customer feedback weekly.")
        return

    for idx, item in enumerate(recommendations, start=1):
        with st.container(border=True):
            st.markdown(f"**{idx}. {item['title']}**")
            st.write(item["why_it_matters"])
            st.write(f"**Suggested action:** {item['action']}")
            st.write(f"**Evidence:** {item['evidence']}")


def show_detail_table(analyzed_df: pd.DataFrame) -> None:
    st.subheader("Analyzed feedback")
    display_columns = [
        "review_id",
        "source",
        "date",
        "rating",
        "text",
        "sentiment_label",
        "sentiment_score",
        "primary_category",
        "matched_keywords",
    ]
    available_columns = [col for col in display_columns if col in analyzed_df.columns]
    st.dataframe(analyzed_df[available_columns], use_container_width=True, hide_index=True)


def main() -> None:
    st.title("Small Business Customer Feedback Analyzer")
    st.caption(
        "Upload customer reviews or survey comments, then turn them into sentiment, issue categories, and business recommendations."
    )

    with st.sidebar:
        st.header("Data source")
        uploaded_file = st.file_uploader(
            "Upload a CSV or Excel file",
            type=["csv", "xlsx"],
            help="Expected columns: text, rating, date, source, review_id. Only text is required.",
        )
        use_sample = st.checkbox("Use sample dataset", value=uploaded_file is None)

        st.header("Filters")
        selected_sources: list[str] = []
        selected_sentiments: list[str] = []

    try:
        if uploaded_file is not None:
            raw_df = load_data(uploaded_file)
        elif use_sample:
            raw_df = pd.read_csv(SAMPLE_PATH)
        else:
            st.info("Upload a file or enable the sample dataset to continue.")
            st.stop()

        raw_df = ensure_required_columns(raw_df)
        analyzed_df = analyze_feedback(raw_df)

        with st.sidebar:
            source_options = sorted(
                [str(value) for value in analyzed_df["source"].dropna().unique() if str(value).strip()]
            )
            if source_options:
                selected_sources = st.multiselect("Filter by source", options=source_options)

            sentiment_options = ["Positive", "Neutral", "Negative"]
            selected_sentiments = st.multiselect(
                "Filter by sentiment",
                options=sentiment_options,
                default=sentiment_options,
            )

            min_date, max_date = get_date_range(analyzed_df)
            date_range = None
            if min_date is not None and max_date is not None:
                date_range = st.date_input(
                    "Filter by date range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
            else:
                date_range = None

        filtered_df = analyzed_df.copy()
        if selected_sources:
            filtered_df = filtered_df[filtered_df["source"].astype(str).isin(selected_sources)]

        if selected_sentiments:
            filtered_df = filtered_df[filtered_df["sentiment_label"].isin(selected_sentiments)]

        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
            if start_date and end_date:
                parsed_dates = filtered_df["parsed_date"].dt.date
                filtered_df = filtered_df[(parsed_dates >= start_date) & (parsed_dates <= end_date)]

        if filtered_df.empty:
            st.warning("No records matched the selected filters.")
            st.stop()

        tab1, tab2, tab3 = st.tabs(["Overview", "Detailed results", "Recommendations"])

        with tab1:
            show_overview(filtered_df)

        with tab2:
            show_detail_table(filtered_df)
            st.download_button(
                label="Download analyzed CSV",
                data=dataframe_to_csv_bytes(filtered_df),
                file_name="analyzed_feedback.csv",
                mime="text/csv",
            )

        with tab3:
            show_recommendations(filtered_df)

        with st.expander("How the analysis works"):
            st.write(
                "This starter project uses a rule-based sentiment and keyword categorization approach. That keeps it easy to explain, easy to demo, and easy to improve later with a real ML or LLM pipeline."
            )
            st.write(
                "Upgrade ideas: add topic modeling, connect live Google Reviews or survey exports, compare locations, or summarize feedback with an LLM."
            )

    except ValueError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
