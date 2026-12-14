"""Standalone Reddit client with OAuth -> public JSON -> Arctic Shift fallback."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from sociomancy.sources.cache import cached_fetch, clean_text, http_get_json
from sociomancy.sources.windows import iso_day

ARCTIC_ROOT = "https://arctic-shift.photon-reddit.com/api"
DEFAULT_UA = "sociomancy/0.2 (local research)"


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")[:48] or "reddit"


class RedditSource:
    """Fetch Reddit posts and comments as DataFrames.

    Uses Reddit OAuth if ``REDDIT_CLIENT_ID`` and ``REDDIT_CLIENT_SECRET`` are set,
    otherwise falls back to public ``reddit.com/*.json`` and finally Arctic Shift.

    Example::

        reddit = RedditSource(cache_dir="studies/my_study/data/raw")
        posts = reddit.fetch_posts("gaming", query="GTA 6", limit=50)
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        user_agent: str = DEFAULT_UA,
        pause: float = 1.0,
    ):
        load_dotenv()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.user_agent = user_agent
        self.pause = pause
        self._session: requests.Session | None = None
        self._oauth: bool = False

    def _get_session(self) -> requests.Session:
        if self._session is not None:
            return self._session
        session = requests.Session()
        session.headers.update({"User-Agent": self.user_agent, "Accept": "application/json"})

        client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
        client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        if client_id and client_secret:
            resp = session.post(
                "https://www.reddit.com/api/v1/access_token",
                auth=(client_id, client_secret),
                data={"grant_type": "client_credentials"},
                timeout=20,
            )
            if resp.status_code == 200 and resp.json().get("access_token"):
                session.headers["Authorization"] = f"bearer {resp.json()['access_token']}"
                self._oauth = True

        self._session = session
        return session

    def _cache_path(self, prefix: str, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        return self.cache_dir / f"reddit_{prefix}_{_slug(key)}_{digest}.json"

    def _fetch(self, prefix: str, key: str, refresh: bool, fn):
        path = self._cache_path(prefix, key)
        if path is None:
            return fn()
        return cached_fetch(path, refresh, fn)

    def _listing_url(self, path: str) -> str:
        if self._oauth:
            return f"https://oauth.reddit.com{path}"
        return f"https://www.reddit.com{path}.json"

    def _fetch_reddit_listing(
        self,
        subreddit: str,
        *,
        query: str | None,
        sort: str,
        time_filter: str,
        limit: int,
    ) -> list[dict]:
        session = self._get_session()
        if query:
            url = self._listing_url(f"/r/{subreddit}/search")
            params = {
                "q": query,
                "restrict_sr": "on",
                "sort": sort,
                "t": time_filter,
                "limit": min(limit, 100),
            }
        else:
            url = self._listing_url(f"/r/{subreddit}/{sort}")
            params = {"t": time_filter, "limit": min(limit, 100)}
        payload = http_get_json(session, url, params=params, pause=self.pause)
        children = (payload.get("data") or {}).get("children") or []
        return [c.get("data") or {} for c in children if isinstance(c, dict)]

    def _fetch_arctic_posts(
        self,
        subreddit: str,
        *,
        query: str | None,
        limit: int,
        after: str | None = None,
        before: str | None = None,
    ) -> list[dict]:
        session = requests.Session()
        params: dict = {"subreddit": subreddit, "limit": min(limit, 100), "sort": "desc"}
        if query:
            params["query"] = query
        if after:
            params["after"] = after
        if before:
            params["before"] = before
        payload = http_get_json(session, f"{ARCTIC_ROOT}/posts/search", params=params, pause=0.5)
        return list(payload.get("data") or [])

    def fetch_posts(
        self,
        subreddit: str,
        *,
        query: str | None = None,
        limit: int = 25,
        sort: str = "top",
        time_filter: str = "month",
        after: str | None = None,
        before: str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch posts from a subreddit (optionally filtered by search query)."""
        sub = subreddit.lstrip("r/").strip()
        cache_key = f"{sub}_{query or 'all'}_{sort}_{time_filter}_{limit}_{after}_{before}"

        def _query() -> list[dict]:
            raw_posts: list[dict] = []
            if after or before:
                # reddit.com listings cannot filter by date, so a dated window
                # (e.g. a 2013 launch week) goes straight to the Arctic Shift archive.
                raw_posts = self._fetch_arctic_posts(
                    sub, query=query, limit=limit, after=after, before=before
                )
            else:
                try:
                    raw_posts = self._fetch_reddit_listing(
                        sub, query=query, sort=sort, time_filter=time_filter, limit=limit
                    )
                except Exception as exc:
                    print(f"  [warn] Reddit direct fetch failed for r/{sub} ({exc}); trying Arctic Shift...")
                    raw_posts = self._fetch_arctic_posts(
                        sub, query=query, limit=limit, after=after, before=before
                    )

            rows = []
            for item in raw_posts[:limit]:
                title = clean_text(item.get("title"))
                body = clean_text(item.get("selftext"))
                text = title if not body else f"{title}\n\n{body}"
                if not text:
                    continue
                post_id = str(item.get("id") or "")
                created = item.get("created_utc")
                rows.append(
                    {
                        "item_id": f"reddit:t3_{post_id}",
                        "source": "reddit",
                        "kind": "post",
                        "subreddit": str(item.get("subreddit") or sub),
                        "thread_id": post_id,
                        "title": title,
                        "text": text,
                        "engagement": int(item.get("score") or item.get("ups") or 0),
                        "num_comments": int(item.get("num_comments") or 0),
                        "created_at": str(created or ""),
                        "day": iso_day(created),
                        "permalink": item.get("permalink") or "",
                    }
                )
            return rows

        rows = self._fetch("posts", cache_key, refresh, _query)
        return pd.DataFrame(rows)

    def fetch_comments(
        self,
        post_id: str,
        *,
        subreddit: str | None = None,
        limit: int = 20,
        sort: str = "top",
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch top-level comments for a Reddit post ID."""
        clean_id = post_id.replace("t3_", "").strip()
        cache_key = f"{clean_id}_{sort}_{limit}"

        def _query() -> list[dict]:
            session = self._get_session()
            raw_comments: list[dict] = []
            try:
                path = f"/r/{subreddit}/comments/{clean_id}" if subreddit else f"/comments/{clean_id}"
                url = self._listing_url(path)
                payload = http_get_json(
                    session, url, params={"sort": sort, "limit": limit}, pause=self.pause
                )
                if isinstance(payload, list) and len(payload) > 1:
                    children = (payload[1].get("data") or {}).get("children") or []
                    raw_comments = [
                        c.get("data") or {}
                        for c in children
                        if isinstance(c, dict) and c.get("kind") == "t1"
                    ]
            except Exception as exc:
                print(f"  [warn] Reddit comment fetch failed for {clean_id} ({exc}); trying Arctic Shift...")
                as_session = requests.Session()
                payload = http_get_json(
                    as_session,
                    f"{ARCTIC_ROOT}/comments/search",
                    params={"link_id": f"t3_{clean_id}", "limit": min(limit * 3, 100)},
                    pause=0.5,
                )
                raw_comments = list(payload.get("data") or [])
                raw_comments.sort(key=lambda c: int(c.get("score") or 0), reverse=True)

            rows = []
            for item in raw_comments[:limit]:
                text = clean_text(item.get("body"))
                if not text:
                    continue
                cid = str(item.get("id") or "")
                created = item.get("created_utc")
                rows.append(
                    {
                        "item_id": f"reddit:t1_{cid}",
                        "source": "reddit",
                        "kind": "comment",
                        "subreddit": str(item.get("subreddit") or subreddit or ""),
                        "thread_id": clean_id,
                        "text": text,
                        "engagement": int(item.get("score") or item.get("ups") or 0),
                        "created_at": str(created or ""),
                        "day": iso_day(created),
                    }
                )
            return rows

        rows = self._fetch("comments", cache_key, refresh, _query)
        return pd.DataFrame(rows)
