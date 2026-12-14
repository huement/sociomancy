"""Standalone YouTube Data API v3 client with disk caching."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Sequence

import isodate
import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from sociomancy.sources.cache import cached_fetch, clean_text
from sociomancy.sources.windows import iso_day


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")[:48] or "query"


def parse_duration_seconds(iso_duration: str) -> int:
    if not iso_duration:
        return 0
    try:
        return int(isodate.parse_duration(iso_duration).total_seconds())
    except Exception:
        return 0


class YouTubeSource:
    """Fetch YouTube videos, channel stats, and comments as DataFrames.

    Reads ``YOUTUBE_API_KEY`` from ``.env`` / environment unless ``api_key`` is passed.

    Example::

        yt = YouTubeSource(cache_dir="studies/my_study/data/raw")
        videos = yt.search_videos("GTA 6", max_results=25)
        comments = yt.fetch_comments(videos["video_id"].tolist(), comments_per_video=30)
    """

    def __init__(self, api_key: str | None = None, cache_dir: str | Path | None = None):
        load_dotenv()
        self.api_key = (api_key or os.getenv("YOUTUBE_API_KEY", "")).strip()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError("Missing YOUTUBE_API_KEY in environment or .env")
            self._client = build("youtube", "v3", developerKey=self.api_key)
        return self._client

    def _cache_path(self, prefix: str, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        return self.cache_dir / f"youtube_{prefix}_{_slug(key)}_{digest}.json"

    def _fetch(self, prefix: str, key: str, refresh: bool, fn):
        path = self._cache_path(prefix, key)
        if path is None:
            return fn()
        return cached_fetch(path, refresh, fn)

    def _hydrate(self, video_ids: list[str]) -> tuple[dict[str, dict], dict[str, dict]]:
        videos: dict[str, dict] = {}
        channel_ids: set[str] = set()
        for i in range(0, len(video_ids), 50):
            batch = video_ids[i : i + 50]
            resp = (
                self.client.videos()
                .list(part="snippet,statistics,contentDetails", id=",".join(batch))
                .execute()
            )
            for item in resp.get("items", []):
                videos[item["id"]] = item
                ch_id = (item.get("snippet") or {}).get("channelId")
                if ch_id:
                    channel_ids.add(ch_id)

        channels: dict[str, dict] = {}
        ch_list = sorted(channel_ids)
        for i in range(0, len(ch_list), 50):
            batch = ch_list[i : i + 50]
            resp = (
                self.client.channels()
                .list(part="snippet,statistics", id=",".join(batch))
                .execute()
            )
            for item in resp.get("items", []):
                channels[item["id"]] = item
        return videos, channels

    def search_videos(
        self,
        query: str,
        *,
        published_after: str | None = None,
        published_before: str | None = None,
        order: str = "relevance",
        max_results: int = 25,
        min_duration_sec: int = 0,
        min_comments: int = 0,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Search YouTube videos and hydrate video + channel statistics."""
        cache_key = f"{query}_{published_after}_{published_before}_{order}_{max_results}"

        def _query() -> list[dict]:
            found_ids: list[str] = []
            page_token = None
            pages = max((max_results + 49) // 50, 1)
            for _ in range(pages):
                kwargs = {
                    "part": "id",
                    "q": query,
                    "type": "video",
                    "order": order,
                    "maxResults": min(50, max_results - len(found_ids) + 10),
                }
                if published_after:
                    kwargs["publishedAfter"] = published_after
                if published_before:
                    kwargs["publishedBefore"] = published_before
                if page_token:
                    kwargs["pageToken"] = page_token
                resp = self.client.search().list(**kwargs).execute()
                for item in resp.get("items", []):
                    vid = (item.get("id") or {}).get("videoId")
                    if vid and vid not in found_ids:
                        found_ids.append(vid)
                page_token = resp.get("nextPageToken")
                if not page_token or len(found_ids) >= max_results * 2:
                    break

            videos, channels = self._hydrate(found_ids)
            rows = []
            for vid in found_ids:
                item = videos.get(vid)
                if not item:
                    continue
                snippet = item.get("snippet") or {}
                stats = item.get("statistics") or {}
                details = item.get("contentDetails") or {}
                duration = parse_duration_seconds(details.get("duration", ""))
                ch = channels.get(snippet.get("channelId", ""), {})
                ch_stats = ch.get("statistics") or {}
                hidden = bool(ch_stats.get("hiddenSubscriberCount"))
                subs = 0 if hidden else int(ch_stats.get("subscriberCount") or 0)
                published = snippet.get("publishedAt") or ""
                rows.append(
                    {
                        "video_id": vid,
                        "title": snippet.get("title") or "",
                        "description": (snippet.get("description") or "")[:1500],
                        "channel_id": snippet.get("channelId") or "",
                        "channel_title": snippet.get("channelTitle") or "",
                        "subscriber_count": subs,
                        "subscribers_hidden": hidden,
                        "published_at": published,
                        "day": iso_day(published),
                        "view_count": int(stats.get("viewCount") or 0),
                        "like_count": int(stats.get("likeCount") or 0),
                        "comment_count": int(stats.get("commentCount") or 0),
                        "duration_sec": duration,
                    }
                )
            return rows

        rows = self._fetch("search", cache_key, refresh, _query)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        if min_duration_sec:
            df = df[df["duration_sec"] >= min_duration_sec]
        if min_comments:
            df = df[df["comment_count"] >= min_comments]
        return df.head(max_results).reset_index(drop=True)

    def fetch_comments(
        self,
        video_ids: Sequence[str],
        *,
        comments_per_video: int = 40,
        order: str = "relevance",
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch top-level comments for a list of YouTube video IDs."""
        ids = [str(v).strip() for v in video_ids if str(v).strip()]
        if not ids:
            return pd.DataFrame()

        cache_key = f"{'_'.join(ids[:5])}_{len(ids)}_{comments_per_video}_{order}"

        def _query() -> list[dict]:
            all_rows: list[dict] = []
            for vid in ids:
                collected = 0
                page_token = None
                while collected < comments_per_video:
                    try:
                        kwargs = {
                            "part": "snippet",
                            "videoId": vid,
                            "maxResults": min(100, comments_per_video - collected),
                            "order": order,
                            "textFormat": "plainText",
                        }
                        if page_token:
                            kwargs["pageToken"] = page_token
                        resp = self.client.commentThreads().list(**kwargs).execute()
                    except HttpError as exc:
                        print(f"  [warn] Skipping comments for {vid} ({exc.resp.status})")
                        break

                    items = resp.get("items", [])
                    if not items:
                        break
                    for thread in items:
                        top = (thread.get("snippet") or {}).get("topLevelComment") or {}
                        snippet = top.get("snippet") or {}
                        text = clean_text(snippet.get("textDisplay"))
                        if not text:
                            continue
                        cid = top.get("id") or thread.get("id") or ""
                        pub = snippet.get("publishedAt") or ""
                        all_rows.append(
                            {
                                "item_id": f"youtube:{cid}",
                                "source": "youtube",
                                "video_id": vid,
                                "thread_id": vid,
                                "author": snippet.get("authorDisplayName") or "",
                                "text": text,
                                "engagement": int(snippet.get("likeCount") or 0),
                                "created_at": pub,
                                "day": iso_day(pub),
                            }
                        )
                        collected += 1
                    page_token = resp.get("nextPageToken")
                    if not page_token:
                        break
            return all_rows

        rows = self._fetch("comments", cache_key, refresh, _query)
        return pd.DataFrame(rows)
