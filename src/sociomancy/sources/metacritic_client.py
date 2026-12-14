"""Standalone Metacritic user reviews client with disk caching."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

from sociomancy.sources.cache import cached_fetch, clean_text, http_get_json
from sociomancy.sources.windows import iso_day

PUBLIC_API_KEY = "1MOZgmNFxvmljaQR1X9KAij9Mo4xAY3u"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


class MetacriticSource:
    """Fetch Metacritic user reviews for a game slug as a DataFrame."""

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def fetch_reviews(
        self,
        slug: str,
        *,
        max_reviews: int = 200,
        stop_before: str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        url = f"https://backend.metacritic.com/reviews/metacritic/user/games/{slug}/web"

        def _query() -> list[dict]:
            session = requests.Session()
            collected: list[dict] = []
            offset = 0
            use_key = False
            while len(collected) < max_reviews:
                params = {
                    "offset": offset,
                    "limit": 50,
                    "filterBySentiment": "all",
                    "sort": "date",
                }
                if use_key:
                    params["apiKey"] = PUBLIC_API_KEY
                try:
                    payload = http_get_json(session, url, params=params, headers=HEADERS, pause=0.4)
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else None
                    if status in {401, 403} and not use_key:
                        use_key = True
                        continue
                    raise
                data = payload.get("data") if isinstance(payload, dict) else {}
                items = (data or {}).get("items") or (data or {}).get("reviews") or []
                total = int((data or {}).get("totalResults") or (data or {}).get("total") or 0)
                if not items:
                    break
                collected.extend(items)
                if stop_before:
                    dates = [iso_day(i.get("date") or i.get("createdAt")) for i in items]
                    dates = [d for d in dates if d]
                    if dates and min(dates) < stop_before:
                        break
                offset += 50
                if total and offset >= total:
                    break

            rows = []
            for item in collected[:max_reviews]:
                created = str(item.get("date") or item.get("createdAt") or "")
                text = clean_text(item.get("quote") or item.get("review") or item.get("text"))
                raw_id = item.get("id") or item.get("reviewId")
                if raw_id:
                    item_id = f"metacritic:{raw_id}"
                else:
                    digest = hashlib.sha1(f"{created}|{item.get('score')}|{text[:160]}".encode()).hexdigest()[:16]
                    item_id = f"metacritic:{digest}"
                rows.append(
                    {
                        "item_id": item_id,
                        "source": "metacritic",
                        "kind": "review",
                        "text": text,
                        "user_score": item.get("score"),
                        "platform": str(item.get("platform") or ""),
                        "engagement": int(item.get("thumbsUp") or item.get("thumbs_up") or 0),
                        "created_at": created,
                        "day": iso_day(created),
                    }
                )
            return rows

        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"metacritic_{slug}_{max_reviews}.json"
            rows = cached_fetch(cache_file, refresh, _query)
        else:
            rows = _query()
        return pd.DataFrame(rows)
