"""Standalone Google Trends client with disk caching."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import pandas as pd
from trendspy import Trends

from sociomancy.sources.cache import cached_fetch


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")[:64] or "query"


class GoogleTrendsSource:
    """Fetch Google Trends interest, regions, and related queries as DataFrames.

    Example::

        trends = GoogleTrendsSource(cache_dir="studies/my_study/data/raw")
        df = trends.interest_over_time(["GTA 6", "GTA VI"], timeframe="2026-11-12 2026-11-22")
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        request_delay: float = 4.0,
        max_retries: int = 1,
    ):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.request_delay = request_delay
        self.max_retries = max_retries
        self._client: Trends | None = None

    @property
    def client(self) -> Trends:
        if self._client is None:
            self._client = Trends(request_delay=self.request_delay, max_retries=self.max_retries)
        return self._client

    def _cache_path(self, prefix: str, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        return self.cache_dir / f"trends_{prefix}_{_slug(key)}_{digest}.json"

    def _fetch(self, prefix: str, key: str, refresh: bool, fn):
        path = self._cache_path(prefix, key)
        if path is None:
            return fn()
        return cached_fetch(path, refresh, fn)

    def interest_over_time(
        self,
        keywords: Sequence[str],
        *,
        timeframe: str = "today 3-m",
        gprop: str = "",
        geo: str = "",
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Return daily/weekly search interest (0-100) for one or more keywords."""
        kw_list = [str(k).strip() for k in keywords if str(k).strip()]
        if not kw_list:
            return pd.DataFrame()

        cache_key = f"{'|'.join(kw_list)}_{timeframe}_{gprop}_{geo}"

        def _query() -> list[dict]:
            kwargs = {"timeframe": timeframe}
            if gprop:
                kwargs["gprop"] = gprop
            if geo:
                kwargs["geo"] = geo
            frame = self.client.interest_over_time(kw_list, **kwargs)
            if frame is None or frame.empty:
                return []
            frame = frame.drop(columns=["isPartial"], errors="ignore")
            frame.index.name = "date"
            frame = frame.reset_index()
            frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
            value_cols = [c for c in frame.columns if c != "date"]
            frame[value_cols] = frame[value_cols].apply(pd.to_numeric, errors="coerce")
            return frame.groupby("date", as_index=False)[value_cols].max().to_dict(orient="records")

        records = self._fetch("iot", cache_key, refresh, _query)
        df = pd.DataFrame(records)
        if not df.empty and "date" in df.columns:
            df = df.sort_values("date").reset_index(drop=True)
        return df

    def interest_by_region(
        self,
        keyword: str,
        *,
        timeframe: str = "today 3-m",
        resolution: str = "COUNTRY",
        top_n: int = 15,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Return top regions by relative search interest for a keyword."""
        cache_key = f"{keyword}_{timeframe}_{resolution}"

        def _query() -> list[dict]:
            frame = self.client.interest_by_region(
                keyword, timeframe=timeframe, resolution=resolution
            )
            if frame is None or frame.empty or "geoName" not in frame.columns:
                return []
            val_col = keyword if keyword in frame.columns else ""
            if not val_col:
                skip = {"geoName", "geoCode", "lat", "lng"}
                numeric = [c for c in frame.columns if c not in skip]
                val_col = numeric[0] if numeric else ""
            if not val_col:
                return []
            cols = ["geoName", val_col] + (["geoCode"] if "geoCode" in frame.columns else [])
            keep = frame[cols].rename(columns={val_col: "interest", "geoName": "region"}).copy()
            keep["interest"] = pd.to_numeric(keep["interest"], errors="coerce")
            keep = keep.dropna(subset=["interest"]).sort_values("interest", ascending=False)
            keep["keyword"] = keyword
            return keep.to_dict(orient="records")

        records = self._fetch("region", cache_key, refresh, _query)
        df = pd.DataFrame(records)
        if not df.empty and top_n:
            df = df.head(top_n).reset_index(drop=True)
        return df

    def related_queries(
        self,
        keyword: str,
        *,
        timeframe: str = "today 3-m",
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Return top and rising related queries for a keyword."""
        cache_key = f"{keyword}_{timeframe}"

        def _query() -> list[dict]:
            payload = self.client.related_queries(keyword, timeframe=timeframe) or {}
            rows = []
            for kind in ("top", "rising"):
                for item in payload.get(kind) or []:
                    raw = item.get("value")
                    num = pd.to_numeric(raw, errors="coerce")
                    rows.append(
                        {
                            "keyword": keyword,
                            "kind": kind,
                            "query": item.get("query") or item.get("title") or "",
                            "value": "" if raw is None else str(raw),
                            "value_num": None if pd.isna(num) else float(num),
                        }
                    )
            return rows

        records = self._fetch("related", cache_key, refresh, _query)
        return pd.DataFrame(records)
