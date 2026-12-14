"""Reusable social media and web data source clients."""

from sociomancy.sources.metacritic_client import MetacriticSource
from sociomancy.sources.reddit_client import RedditSource
from sociomancy.sources.trends_client import GoogleTrendsSource
from sociomancy.sources.youtube_client import YouTubeSource

__all__ = [
    "GoogleTrendsSource",
    "MetacriticSource",
    "RedditSource",
    "YouTubeSource",
]
