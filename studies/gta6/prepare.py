"""Example data preparation script for the GTA 6 study using the modular Sociomancy toolkit.

Run with:
    uv run sociomancy prepare gta6

Note: Existing processed CSVs already live in ../../data/processed/gta6/.
This script shows how a study's prepare.py pulls fresh data with the reusable
source clients and local ONNX NLP API.
"""

from __future__ import annotations

from pathlib import Path

from sociomancy.nlp import NLP
from sociomancy.sources import GoogleTrendsSource, RedditSource, YouTubeSource

STUDY_DIR = Path(__file__).resolve().parent
RAW_DIR = STUDY_DIR / "data" / "raw"
DATA_DIR = STUDY_DIR / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Google Trends
    trends = GoogleTrendsSource(cache_dir=RAW_DIR)
    df_trends = trends.interest_over_time(["GTA 6", "GTA VI"], timeframe="2026-11-12 2026-11-22")
    if not df_trends.empty:
        df_trends.to_csv(DATA_DIR / "google_trends.csv", index=False)

    df_region = trends.interest_by_region("GTA 6", timeframe="2026-11-12 2026-11-22", top_n=15)
    if not df_region.empty:
        df_region.to_csv(DATA_DIR / "google_trends_region.csv", index=False)

    # 2. Reddit posts + Local ONNX enrichment
    reddit = RedditSource(cache_dir=RAW_DIR)
    df_reddit = reddit.fetch_posts("GTA6", limit=25)
    if not df_reddit.empty:
        nlp = NLP()
        df_reddit = nlp.enrich(
            df_reddit,
            text_col="text",
            id_col="item_id",
            tasks=["toxicity", "emotions", "sentiment"],
            classify_labels={
                "Technical / Performance": "about technical performance, bugs, crashes, or framerate",
                "Gameplay & Design": "about gameplay, missions, story, or game design",
                "Pricing / Value": "about price, monetization, or value for money",
            },
            classify_col="complaint_category",
            classify_mask=lambda d: d["sentiment"] == "Negative",
            cache_path=DATA_DIR / "reddit_scored.csv",
        )
        print(f"[saved] {DATA_DIR / 'reddit_scored.csv'} ({len(df_reddit)} rows)")


if __name__ == "__main__":
    main()
