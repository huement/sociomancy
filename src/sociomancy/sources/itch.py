"""itch.io games under the tags in a study config.

Browse pages such as https://itch.io/games/top-rated/tag-vibe-coding are read
with `?format=json`, which returns the same game cells as HTML in a `content`
field, 30 games a page. Each cell gives the title, URL, author and short
description. With `itch.read_game_pages`, each game's own page is opened for
its rating average and count (from the page's schema.org JSON-LD).

The browse position is kept as `rank`: itch.io's own order is a popularity
signal for games that have few ratings. Rows are tagged with roster games by
title and URL, and written to `itch_games.csv`.
"""

from __future__ import annotations

import json
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

from sociomancy.sources.cache import cached_fetch, clean_text, http_get_json
from sociomancy.sources.games import tag_games
from sociomancy.studies.config import Study

BROWSE_URL = "https://itch.io/games/{sort}tag-{tag}"
SORT_PATHS = {"popular": "", "top-rated": "top-rated/", "newest": "newest/", "top-sellers": "top-sellers/"}
USER_AGENT = "sociomancy/0.1 (ai games study; local research)"
PAUSE = 1.0


def browse_url(sort: str, tag: str) -> str:
    if sort not in SORT_PATHS:
        raise ValueError(f"itch sort must be one of {', '.join(SORT_PATHS)}, got {sort!r}")
    return BROWSE_URL.format(sort=SORT_PATHS[sort], tag=tag)


def parse_browse_cells(html: str) -> list[dict]:
    soup = BeautifulSoup(html or "", "html.parser")
    games = []
    for cell in soup.select("div.game_cell"):
        link = cell.select_one("a.title.game_link") or cell.select_one("a.game_link")
        if link is None:
            continue
        author = cell.select_one(".game_author a") or cell.select_one(".game_author")
        text = cell.select_one(".game_text")
        genre = cell.select_one(".game_genre")
        rating = cell.select_one(".game_rating")
        rating_count = None
        if rating is not None:
            count_el = rating.select_one(".rating_count")
            digits = re.sub(r"[^\d]", "", count_el.get_text() if count_el else "")
            rating_count = int(digits) if digits else None
        games.append(
            {
                "itch_id": str(cell.get("data-game_id") or ""),
                "title": link.get_text(strip=True),
                "url": str(link.get("href") or "").split("?")[0],
                "author": author.get_text(strip=True) if author else "",
                "short_text": clean_text(text.get_text(" ", strip=True)) if text else "",
                "genre": genre.get_text(strip=True) if genre else "",
                "browse_rating_count": rating_count,
            }
        )
    return games


def parse_game_page(html: str) -> dict:
    """Rating average and count from the JSON-LD block of a game page."""
    soup = BeautifulSoup(html or "", "html.parser")
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (TypeError, ValueError):
            continue
        for item in data if isinstance(data, list) else [data]:
            rating = item.get("aggregateRating") if isinstance(item, dict) else None
            if isinstance(rating, dict):
                return {
                    "rating_avg": float(rating.get("ratingValue") or 0) or None,
                    "rating_count": int(rating.get("ratingCount") or 0),
                }
    return {"rating_avg": None, "rating_count": 0}


def _fetch(study: Study, session: requests.Session) -> dict:
    found: dict[str, dict] = {}
    for tag in study.itch_tags:
        for sort in study.itch_sorts:
            url = browse_url(sort, tag)
            print(f"  [itch] {url}")
            rank = 0
            for page in range(1, study.itch_pages + 1):
                try:
                    payload = http_get_json(session, url, params={"format": "json", "page": page}, pause=PAUSE)
                except (requests.RequestException, ValueError) as exc:
                    print(f"  [skip] {url} page {page}: {exc}")
                    break
                cells = parse_browse_cells(str((payload or {}).get("content") or ""))
                if not cells:
                    break
                for cell in cells:
                    rank += 1
                    key = cell["url"] or cell["itch_id"]
                    entry = found.setdefault(key, {**cell, "listings": []})
                    entry["listings"].append({"tag": tag, "sort": sort, "rank": rank})

    if study.itch_read_game_pages:
        print(f"  [itch] reading {len(found)} game pages for ratings")
        for entry in found.values():
            if not entry["url"]:
                continue
            try:
                response = session.get(entry["url"], timeout=20)
                response.raise_for_status()
                entry.update(parse_game_page(response.text))
            except requests.RequestException as exc:
                print(f"  [skip] {entry['url']}: {exc}")
            time.sleep(PAUSE)
    return {"games": list(found.values())}


def games_frame(study: Study, raw: dict) -> pd.DataFrame:
    rows = []
    for entry in raw.get("games") or []:
        listings = entry.get("listings") or []
        best = min((item["rank"] for item in listings), default=None)
        rows.append(
            {
                "itch_id": entry.get("itch_id", ""),
                "title": entry.get("title", ""),
                "url": entry.get("url", ""),
                "author": entry.get("author", ""),
                "genre": entry.get("genre", ""),
                "short_text": entry.get("short_text", ""),
                "tags": ";".join(sorted({item["tag"] for item in listings})),
                "listed_in": len(listings),
                "best_rank": best,
                "rating_avg": entry.get("rating_avg"),
                "rating_count": entry.get("rating_count", entry.get("browse_rating_count")),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    tagged = tag_games(frame.rename(columns={"title": "post_title", "url": "link_url"}), study.games)
    frame["game_id"] = tagged["game_id"]
    frame["rating_count"] = pd.to_numeric(frame["rating_count"], errors="coerce").fillna(0).astype(int)
    return frame.sort_values(["rating_count", "listed_in"], ascending=False).reset_index(drop=True)


def collect_itch(study: Study, refresh: bool = False, session: requests.Session | None = None) -> pd.DataFrame:
    if not study.itch_tags:
        print("  [skip] No itch.tags in the study config.")
        return pd.DataFrame()
    print(f"Collecting itch.io games ({', '.join(study.itch_tags)})...")
    session = session or requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    study.ensure_dirs()
    raw = cached_fetch(study.raw_dir / "itch_raw.json", refresh, lambda: _fetch(study, session))
    frame = games_frame(study, raw)
    if frame.empty:
        print("  [warn] itch.io returned no games for these tags.")
        return frame
    out = study.processed_dir / "itch_games.csv"
    frame.to_csv(out, index=False)
    roster_hits = int((frame["game_id"] != "").sum())
    print(f"  [saved] {out} ({len(frame)} games; {roster_hits} in the roster)")
    return frame
