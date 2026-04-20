from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

POSITIVE_WORDS = {
    "amazing",
    "awesome",
    "best",
    "clean",
    "easy",
    "excellent",
    "fast",
    "friendly",
    "good",
    "great",
    "helpful",
    "love",
    "loved",
    "perfect",
    "quick",
    "responsive",
    "smooth",
    "super",
    "useful",
}

NEGATIVE_WORDS = {
    "angry",
    "bad",
    "broken",
    "confusing",
    "delay",
    "delayed",
    "dirty",
    "disappointed",
    "expensive",
    "hate",
    "horrible",
    "issue",
    "late",
    "poor",
    "refund",
    "slow",
    "terrible",
    "unhelpful",
    "wait",
    "worst",
}

CATEGORY_KEYWORDS = {
    "Product Quality": ["broken", "quality", "defect", "damaged", "fresh", "taste", "cold"],
    "Customer Service": ["staff", "rude", "friendly", "service", "helpful", "attitude"],
    "Pricing": ["price", "pricing", "expensive", "cheap", "value", "cost"],
    "Delivery & Speed": ["late", "delay", "slow", "delivery", "wait", "quick", "fast"],
    "Website & App UX": ["app", "website", "checkout", "login", "bug", "confusing", "payment"],
    "Support & Resolution": ["support", "refund", "exchange", "response", "resolved", "resolution"],
}

COLUMN_ALIASES = {
    "text": ["text", "review", "comment", "feedback", "message", "response"],
    "rating": ["rating", "stars", "score"],
    "date": ["date", "created_at", "timestamp", "review_date"],
    "source": ["source", "channel", "platform"],
    "review_id": ["review_id", "id", "ticket_id", "record_id"],
}


@dataclass
class MatchResult:
    category: str
    keywords: list[str]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    lower_map = {col.lower().strip(): col for col in df.columns}

    for canonical_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_map:
                renamed[lower_map[alias]] = canonical_name
                break

    return df.rename(columns=renamed)


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df.copy())

    if "text" not in df.columns:
        raise ValueError(
            "Your file must include a text column. Accepted names include: text, review, comment, feedback, message, response."
        )

    if "review_id" not in df.columns:
        df["review_id"] = range(1, len(df) + 1)

    if "source" not in df.columns:
        df["source"] = "Unknown"

    if "date" not in df.columns:
        df["date"] = pd.NA

    if "rating" not in df.columns:
        df["rating"] = pd.NA

    df["text"] = df["text"].fillna("").astype(str)
    return df


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    return clean_text(text).split()


def analyze_sentiment(text: str, rating: object) -> tuple[float, str]:
    tokens = tokenize(text)
    positive_hits = sum(1 for word in tokens if word in POSITIVE_WORDS)
    negative_hits = sum(1 for word in tokens if word in NEGATIVE_WORDS)

    score = positive_hits - negative_hits

    try:
        numeric_rating = float(rating)
        if numeric_rating >= 4:
            score += 1
        elif numeric_rating <= 2:
            score -= 1
    except (TypeError, ValueError):
        pass

    if score >= 1:
        return float(score), "Positive"
    if score <= -1:
        return float(score), "Negative"
    return float(score), "Neutral"


def match_category(text: str) -> MatchResult:
    cleaned = clean_text(text)
    matched_counts: dict[str, list[str]] = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        found = [keyword for keyword in keywords if keyword in cleaned]
        if found:
            matched_counts[category] = found

    if not matched_counts:
        return MatchResult(category="Other", keywords=[])

    best_category = max(matched_counts, key=lambda item: len(matched_counts[item]))
    return MatchResult(category=best_category, keywords=matched_counts[best_category])


def analyze_feedback(df: pd.DataFrame) -> pd.DataFrame:
    analyzed = df.copy()
    analyzed["parsed_date"] = pd.to_datetime(analyzed["date"], errors="coerce")

    sentiment_results = analyzed.apply(
        lambda row: analyze_sentiment(row["text"], row.get("rating")), axis=1
    )
    analyzed["sentiment_score"] = [result[0] for result in sentiment_results]
    analyzed["sentiment_label"] = [result[1] for result in sentiment_results]

    category_results = analyzed["text"].apply(match_category)
    analyzed["primary_category"] = [result.category for result in category_results]
    analyzed["matched_keywords"] = [", ".join(result.keywords) for result in category_results]

    analyzed["rating"] = pd.to_numeric(analyzed["rating"], errors="coerce")
    return analyzed


def sentiment_summary(df: pd.DataFrame) -> tuple[int, str, str, str]:
    total_reviews = len(df)
    avg_rating_value = df["rating"].dropna().mean()
    avg_rating = f"{avg_rating_value:.2f}/5" if pd.notna(avg_rating_value) else "N/A"

    positive_pct_value = (df["sentiment_label"].eq("Positive").mean() * 100) if total_reviews else 0
    negative_pct_value = (df["sentiment_label"].eq("Negative").mean() * 100) if total_reviews else 0

    return (
        total_reviews,
        avg_rating,
        f"{positive_pct_value:.1f}%",
        f"{negative_pct_value:.1f}%",
    )


def get_date_range(df: pd.DataFrame):
    valid_dates = df["parsed_date"].dropna()
    if valid_dates.empty:
        return None, None
    return valid_dates.min().date(), valid_dates.max().date()


def build_recommendations(df: pd.DataFrame) -> list[dict[str, str]]:
    recommendations: list[dict[str, str]] = []

    issue_df = df[df["sentiment_label"] == "Negative"]
    if issue_df.empty:
        return recommendations

    issue_counts = issue_df["primary_category"].value_counts()
    total_negative = len(issue_df)

    for category, count in issue_counts.items():
        if category == "Other":
            continue
        ratio = count / total_negative
        if ratio < 0.2:
            continue

        if category == "Delivery & Speed":
            action = "Review turnaround times, staffing coverage, and queue bottlenecks during peak periods."
        elif category == "Customer Service":
            action = "Coach frontline staff on service recovery, tone, and escalation handling."
        elif category == "Pricing":
            action = "Re-check pricing communication, bundle value, and competitor positioning."
        elif category == "Website & App UX":
            action = "Audit the most common user journey and fix friction points in login, checkout, or payment flow."
        elif category == "Support & Resolution":
            action = "Measure response times and create a clearer resolution workflow for complaints and refund requests."
        elif category == "Product Quality":
            action = "Inspect product consistency, freshness, or defect rates and identify the main failure point."
        else:
            action = "Review this category in more detail and define a corrective action plan."

        evidence = f"{count} of {total_negative} negative comments ({ratio * 100:.1f}%) mention {category.lower()}."

        recommendations.append(
            {
                "title": f"Investigate {category}",
                "why_it_matters": "This category appears frequently in negative customer feedback and may be affecting retention or satisfaction.",
                "action": action,
                "evidence": evidence,
            }
        )

    return recommendations


def load_data(uploaded_file) -> pd.DataFrame:
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if file_name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Only CSV and XLSX files are supported.")
