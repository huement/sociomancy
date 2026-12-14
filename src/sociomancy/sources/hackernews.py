"""Hacker News stories about the study's games, from the free Algolia search API.

Searches every `hackernews.queries` term, and with `search_game_names` each
roster game's name (as a phrase) and URL host (restricted to the story URL).
Only stories created inside the study window are kept. Rows use the shared
text schema (`hn_items.csv`, `engagement` = points), are tagged with roster
games, and get a per-game summary in `hn_game_mentions.csv`.
"""

from __future__ import annotations

import pandas as pd
import requests

from sociomancy.sources.cache import cached_fetch, clean_text, http_get_json
from sociomancy.sources.games import summarize_mentions, tag_games
from sociomancy.sources.windows import iso_day
from sociomancy.studies.config import Study

SEARCH_URL = "https://hn.algolia.com/api/v1/search"
PAUSE = 0.5


def search_plan(study: Study) -> list[dict]:
    """One entry per Algolia request: query text plus optional URL restriction."""
    plan = [{"query": query, "url_only": False} for query in study.hn_queries]
    if study.hn_search_game_names:
        for game in study.games:
            plan.append({"query": f'"{game.name}"', "url_only": False})
            if game.host:
                plan.append({"query": game.host, "url_only": True})
    return plan


def hit_row(study: Study, hit: dict) -> dict | None:
    created = hit.get("created_at_i")
    if not study.in_window(created):
        return None
    title = clean_text(hit.get("title"))
    body = clean_text(hit.get("story_text"))
    text = title if not body else f"{title}\n\n{body}"
    if not text:
        return None
    story_id = str(hit.get("objectID") or hit.get("story_id") or "")
    return {
        "item_id": f"hn:story_{story_id}",
        "source": "hn",
        "kind": "post",
        "text": text,
        "engagement": int(hit.get("points") or 0),
        "num_comments": int(hit.get("num_comments") or 0),
        "created_at": str(created),
        "day": iso_day(created),
        "window": study.window_for(created),
        "group": "show_hn" if title.lower().startswith("show hn") else "hackernews",
        "thread_id": story_id,
        "post_title": title,
        "permalink": f"https://news.ycombinator.com/item?id={story_id}",
        "link_url": str(hit.get("url") or ""),
    }


def _fetch(study: Study, session: requests.Session) -> dict:
    start, end = study.epoch_bounds()
    hits: dict[str, dict] = {}
    for entry in search_plan(study):
        params = {
            "query": entry["query"],
            "tags": "story",
            "hitsPerPage": study.hn_hits_per_query,
            "numericFilters": f"created_at_i>={start},created_at_i<{end}",
        }
        if entry["url_only"]:
            params["restrictSearchableAttributes"] = "url"
        try:
            payload = http_get_json(session, SEARCH_URL, params=params, pause=PAUSE)
        except (requests.RequestException, ValueError) as exc:
            print(f"  [skip] HN search {entry['query']!r}: {exc}")
            continue
        page_hits = (payload or {}).get("hits") or []
        for hit in page_hits:
            hits.setdefault(str(hit.get("objectID")), hit)
        print(f"  [hn] {entry['query']!r}: {len(page_hits)} stories")
    return {"hits": list(hits.values())}


def collect_hackernews(study: Study, refresh: bool = False, session: requests.Session | None = None) -> pd.DataFrame:
    if not study.hn_queries and not (study.hn_search_game_names and study.games):
        print("  [skip] No hackernews queries or roster games in the study config.")
        return pd.DataFrame()
    print("Collecting Hacker News stories...")
    session = session or requests.Session()
    study.ensure_dirs()
    raw = cached_fetch(study.raw_dir / "hn_raw.json", refresh, lambda: _fetch(study, session))
    rows = [row for hit in raw.get("hits") or [] if (row := hit_row(study, hit))]
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("  [warn] Hacker News returned no stories in the study window.")
        return frame
    frame = tag_games(frame.drop_duplicates(subset=["item_id"]), study.games)
    frame = frame.sort_values("engagement", ascending=False).reset_index(drop=True)
    out = study.processed_dir / "hn_items.csv"
    frame.to_csv(out, index=False)
    print(f"  [saved] {out} ({len(frame)} stories)")
    summarize_mentions(study, frame, "hn")
    return frame
