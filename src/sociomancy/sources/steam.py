"""Steam store data for a study: AI disclosures, player counts, reviews.

No API key is needed. Four public endpoints are used:

- store pages (HTML), for the "AI Generated Content Disclosure" block
- `store.steampowered.com/appreviews/<appid>`, for review totals and review text
- `store.steampowered.com/api/appdetails`, for name, release date, price, genres
- `api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers`, for players now

Three entry points:

- `discover_steam` searches the store for `steam.discover_terms`, opens each
  result's page, and keeps the ones with an AI disclosure (`steam_ai_games.csv`).
- `snapshot_steam` records players now, review totals and details for every
  roster game with an appid. Rows are appended to `steam_snapshots.csv`, so a
  daily run builds a player history (Steam gives none).
- `collect_steam_reviews` saves recent review text in the shared text schema
  (`steam_reviews.csv`) so `score` runs toxicity and sentiment on it.

Roster games without `steam_appid` are looked up by exact title on Steam
search. Matches are printed and saved to `steam_appids.csv` so you can copy
them into the config.

Store page fetching started from Derek's SteamAIDisclosureScraper.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from sociomancy.sources.cache import clean_text, http_get_json
from sociomancy.sources.windows import iso_day
from sociomancy.studies.config import Game, Study

STORE_PAGE = "https://store.steampowered.com/app/{appid}/"
REVIEWS_URL = "https://store.steampowered.com/appreviews/{appid}"
DETAILS_URL = "https://store.steampowered.com/api/appdetails"
SEARCH_URL = "https://store.steampowered.com/search/results/"
PLAYERS_URL = "https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/"
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DISCLOSURE_HEADING = "ai generated content disclosure"
DISCLOSURE_PREAMBLE = re.compile(
    r"^the developers? describes? how (?:their|its) (?:game|product|app) uses ai generated content like this:?\s*",
    re.IGNORECASE,
)
# Phrases that suggest content is generated while the game runs. A first pass
# only; step 4's local classifier replaces this.
LIVE_HINTS = re.compile(
    r"\b(real[- ]?time|live[- ]generated|during gameplay|at runtime|runtime|on the fly|dynamically generated"
    r"|generated (?:live|in real time|during play)|LLM|large language model|chatgpt|gpt-?\d|voice recognition"
    r"|ai[- ]driven (?:npc|character|dialogue)|unscripted)\b",
    re.IGNORECASE,
)


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"})
    # Skip the mature-content age gate and force English store text.
    for name, value in {
        "birthtime": "568022401",
        "lastagecheckage": "1-0-1988",
        "wants_mature_content": "1",
        "Steam_Language": "english",
    }.items():
        session.cookies.set(name, value, domain="store.steampowered.com")
    return session


# ---------------------------------------------------------------- parsing


def parse_store_page(html: str) -> dict:
    """Title and AI disclosure text from a store page."""
    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.find(id="appHubAppName") or soup.find("div", class_="apphub_AppName")
    title = title_el.get_text(strip=True) if title_el else ""

    disclosure = ""
    for heading in soup.find_all(["h2", "h3", "div", "span"]):
        if heading.get_text(" ", strip=True).lower() != DISCLOSURE_HEADING:
            continue
        # Prefer the siblings after the heading; fall back to the parent's text.
        parts = []
        for sibling in heading.next_siblings:
            if getattr(sibling, "name", None) in {"h2", "h3"}:
                break
            text = sibling.get_text(" ", strip=True) if hasattr(sibling, "get_text") else str(sibling).strip()
            if text:
                parts.append(text)
        text = " ".join(parts)
        if not text and heading.parent is not None:
            text = heading.parent.get_text(" ", strip=True)
            text = re.sub(re.escape(heading.get_text(" ", strip=True)), "", text, count=1, flags=re.IGNORECASE)
        disclosure = DISCLOSURE_PREAMBLE.sub("", clean_text(text)).strip()
        break

    return {
        "title": title,
        "has_ai_disclosure": bool(disclosure),
        "ai_disclosure": disclosure,
        "live_generated_hint": bool(disclosure and LIVE_HINTS.search(disclosure)),
    }


def parse_search_appids(results_html: str) -> list[int]:
    """Appids in Steam search results HTML, in order, without duplicates."""
    seen: list[int] = []
    for match in re.finditer(r'data-ds-appid="(\d+)', results_html or ""):
        appid = int(match.group(1))
        if appid not in seen:
            seen.append(appid)
    return seen


def parse_search_titles(results_html: str) -> list[tuple[int, str]]:
    soup = BeautifulSoup(results_html or "", "html.parser")
    rows = []
    for link in soup.select("a[data-ds-appid]"):
        appid_text = str(link.get("data-ds-appid") or "").split(",")[0]
        title_el = link.select_one(".title")
        if appid_text.isdigit() and title_el:
            rows.append((int(appid_text), title_el.get_text(strip=True)))
    return rows


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def review_summary_row(summary: dict) -> dict:
    total = int(summary.get("total_reviews") or 0)
    positive = int(summary.get("total_positive") or 0)
    return {
        "total_reviews": total,
        "total_positive": positive,
        "total_negative": int(summary.get("total_negative") or 0),
        "review_score_desc": str(summary.get("review_score_desc") or ""),
        "positive_ratio": round(positive / total, 4) if total else None,
    }


def details_row(payload: dict, appid: int) -> dict:
    entry = (payload or {}).get(str(appid)) or {}
    data = entry.get("data") if entry.get("success") else None
    if not isinstance(data, dict):
        return {}
    price = data.get("price_overview") or {}
    return {
        "steam_name": str(data.get("name") or ""),
        "release_date": str((data.get("release_date") or {}).get("date") or ""),
        "is_free": bool(data.get("is_free")),
        "price_usd": round(price.get("initial", 0) / 100, 2) if price else (0.0 if data.get("is_free") else None),
        "genres": ";".join(str(g.get("description") or "") for g in data.get("genres") or []),
        "developers": ";".join(map(str, data.get("developers") or [])),
    }


# ---------------------------------------------------------------- fetching

JSON_WAITS = (5, 15)  # seconds to wait before retrying an empty answer
JSON_HEADERS = {"User-Agent": "sociomancy/0.1 (local research)", "Accept": "application/json"}


class SteamNotJSON(RuntimeError):
    """Steam answered with something that is not JSON (empty body, HTML page)."""

    def __init__(self, detail: str, html: bool = False):
        super().__init__(detail)
        self.html = html


def json_session() -> requests.Session:
    """A plain session for Steam's JSON endpoints: no store cookies, no browser UA.

    The store session's age-gate and language cookies are for HTML pages. On
    a live run appreviews answered that session with the store's HTML page.
    """
    session = requests.Session()
    session.headers.update(JSON_HEADERS)
    return session


def steam_json(session: requests.Session, url: str, params: dict, pause: float = 0.0) -> Any:
    """GET JSON from Steam.

    An empty body (Steam throttling) is retried after JSON_WAITS. An HTML page
    is not retried, since it comes back the same every time. Either way the
    error names the status, final URL, content type and start of the body.
    """
    detail = ""
    for attempt in range(len(JSON_WAITS) + 1):
        response = None
        for backoff in range(3):
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429 and backoff < 2:
                time.sleep(5 * (backoff + 1))
                continue
            break
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            body = (response.text or "").strip()
            kind = response.headers.get("Content-Type", "?") if hasattr(response, "headers") else "?"
            final_url = getattr(response, "url", url)
            detail = f"HTTP {response.status_code}, {kind}, from {final_url}, body {body[:60].replace(chr(10), ' ')!r}"
            if body.startswith("<"):
                raise SteamNotJSON(detail, html=True)
            if attempt < len(JSON_WAITS):
                time.sleep(JSON_WAITS[attempt])
            continue
        if pause:
            time.sleep(pause)
        return payload
    raise SteamNotJSON(detail)


def fetch_store_page(session: requests.Session, appid: int) -> dict:
    response = session.get(STORE_PAGE.format(appid=appid), params={"l": "english"}, timeout=20)
    response.raise_for_status()
    # A removed app redirects to the store front page.
    if f"/app/{appid}" not in response.url:
        return {"title": "", "has_ai_disclosure": False, "ai_disclosure": "", "live_generated_hint": False}
    return parse_store_page(response.text)


# Shared for the run: the cookie-free session for JSON endpoints, and how many
# HTML answers appreviews has sent in a row. Tests replace "session".
_json_state = {"session": None, "html_answers": 0}
APPREVIEWS_GIVE_UP = 3  # HTML answers in a row before a run stops asking appreviews


def _json() -> requests.Session:
    if _json_state["session"] is None:
        _json_state["session"] = json_session()
    return _json_state["session"]


def fetch_review_summary(session: requests.Session, appid: int) -> dict:
    """Review totals. Falls back to appdetails' recommendation count if appreviews fails.

    appreviews is called on a cookie-free session. After APPREVIEWS_GIVE_UP
    HTML answers in a row it is skipped for the rest of the run.
    """
    payload = None
    if _json_state["html_answers"] < APPREVIEWS_GIVE_UP:
        try:
            payload = steam_json(
                _json(),
                REVIEWS_URL.format(appid=appid),
                # num_per_page=0 can come back empty; ask for one review, first page only.
                params={
                    "json": 1,
                    "filter": "all",
                    "language": "all",
                    "purchase_type": "all",
                    "review_type": "all",
                    "num_per_page": 1,
                    "cursor": "*",
                },
            )
            _json_state["html_answers"] = 0
        except SteamNotJSON as exc:
            if exc.html:
                _json_state["html_answers"] += 1
            print(f"  [warn] appreviews for {appid} was not JSON ({exc}); using appdetails")
            if _json_state["html_answers"] == APPREVIEWS_GIVE_UP:
                print("  [warn] appreviews keeps sending HTML; using appdetails for the rest of this run")
    if isinstance(payload, dict) and payload.get("success") == 1 and payload.get("query_summary"):
        return {**review_summary_row(payload["query_summary"]), "reviews_from": "appreviews"}
    details = steam_json(_json(), DETAILS_URL, params={"appids": appid, "cc": "us", "l": "english"})
    entry = (details or {}).get(str(appid)) or {}
    total = ((entry.get("data") or {}).get("recommendations") or {}).get("total")
    if total is None:
        return {}
    return {"total_reviews": int(total), "reviews_from": "appdetails"}


def fetch_details(session: requests.Session, appid: int) -> dict:
    payload = steam_json(_json(), DETAILS_URL, params={"appids": appid, "cc": "us", "l": "english"})
    return details_row(payload, appid)


def fetch_current_players(session: requests.Session, appid: int) -> int | None:
    payload = steam_json(_json(), PLAYERS_URL, params={"appid": appid})
    response = (payload or {}).get("response") or {}
    if response.get("result") != 1:
        return None
    return int(response.get("player_count") or 0)


def search_store(session: requests.Session, term: str, pages: int, pause: float) -> str:
    """Joined results HTML for up to `pages` pages of 50 games."""
    chunks = []
    for page in range(pages):
        payload = steam_json(
            session,
            SEARCH_URL,
            params={
                "term": term,
                "category1": 998,  # games only
                "json": 1,
                "infinite": 1,
                "start": page * 50,
                "count": 50,
                "cc": "us",
                "l": "english",
            },
            pause=pause,
        )
        html = str((payload or {}).get("results_html") or "")
        if not html.strip():
            break
        chunks.append(html)
        if (page + 1) * 50 >= int((payload or {}).get("total_count") or 0):
            break
    return "\n".join(chunks)


def resolve_appids(study: Study, session: requests.Session) -> dict[str, int]:
    """Roster appids: from the config, else an exact-title match on Steam search."""
    resolved: dict[str, int] = {}
    found_rows = []
    for game in study.games:
        if game.steam_appid:
            resolved[game.id] = game.steam_appid
            continue
        try:
            html = search_store(session, game.name, pages=1, pause=study.steam_pause)
        except (requests.RequestException, SteamNotJSON) as exc:
            print(f"  [skip] Steam search for {game.name}: {exc}")
            continue
        wanted = {normalize_title(term) for term in game.match_terms}
        for appid, title in parse_search_titles(html)[:10]:
            if normalize_title(title) in wanted:
                resolved[game.id] = appid
                found_rows.append({"game_id": game.id, "name": game.name, "steam_title": title, "steam_appid": appid})
                print(f"  [steam] {game.name} -> {appid} ({title}); add \"steam_appid\": {appid} to the config")
                break
    if found_rows:
        study.ensure_dirs()
        out = study.processed_dir / "steam_appids.csv"
        pd.DataFrame(found_rows).to_csv(out, index=False)
        print(f"  [saved] {out}")
    return resolved


# ---------------------------------------------------------------- commands


def discover_steam(
    study: Study,
    refresh: bool = False,
    pages: int | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Search Steam for the discover terms and keep games with an AI disclosure."""
    terms = study.steam_discover_terms
    if not terms:
        print("  [skip] No steam.discover_terms in the study config.")
        return pd.DataFrame()
    pages = study.steam_discover_pages if pages is None else pages
    session = session or make_session()
    study.ensure_dirs()

    pages_cache = study.raw_dir / "steam_store_pages.json"
    cached: dict[str, Any] = {}
    if pages_cache.exists() and not refresh:
        cached = json.loads(pages_cache.read_text(encoding="utf-8"))

    candidates: dict[int, list[str]] = {}
    for term in terms:
        print(f"  [steam] searching {term!r}")
        try:
            html = search_store(session, term, pages, study.steam_pause)
        except (requests.RequestException, SteamNotJSON) as exc:
            print(f"  [skip] search {term!r}: {exc}")
            continue
        for appid in parse_search_appids(html):
            candidates.setdefault(appid, []).append(term)
    print(f"  [steam] {len(candidates)} candidate games; reading store pages")

    rows = []
    for index, (appid, matched) in enumerate(candidates.items(), start=1):
        key = str(appid)
        if key not in cached:
            try:
                cached[key] = fetch_store_page(session, appid)
            except requests.RequestException as exc:
                print(f"  [skip] app {appid}: {exc}")
                continue
            time.sleep(study.steam_pause)
            if index % 25 == 0:
                pages_cache.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                print(f"  [steam] {index}/{len(candidates)} pages read")
        page = cached[key]
        if not page.get("has_ai_disclosure"):
            continue
        row = {"steam_appid": appid, "matched_terms": ";".join(matched), **page}
        try:
            row.update(fetch_review_summary(session, appid))
            time.sleep(study.steam_pause)
        except (requests.RequestException, SteamNotJSON) as exc:
            print(f"  [warn] reviews for {appid}: {exc}")
        rows.append(row)
    pages_cache.write_text(json.dumps(cached, indent=2), encoding="utf-8")

    frame = pd.DataFrame(rows)
    out = study.processed_dir / "steam_ai_games.csv"
    if frame.empty:
        print("  [warn] No AI-disclosed games found for these terms.")
        return frame
    roster = {game.steam_appid: game.id for game in study.games if game.steam_appid}
    frame["game_id"] = frame["steam_appid"].map(lambda appid: roster.get(int(appid), ""))
    frame = frame.sort_values("total_reviews", ascending=False, na_position="last")
    frame.to_csv(out, index=False)
    live = int(frame["live_generated_hint"].sum())
    print(f"  [saved] {out} ({len(frame)} games with a disclosure; {live} look live-generated)")
    return frame


def snapshot_steam(
    study: Study,
    session: requests.Session | None = None,
    appids: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Append players now, review totals and details for each roster game."""
    session = session or make_session()
    appids = resolve_appids(study, session) if appids is None else appids
    if not appids:
        print("  [skip] No roster games with a Steam appid.")
        return pd.DataFrame()
    taken_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    names = {game.id: game.name for game in study.games}
    rows = []
    for game_id, appid in appids.items():
        row: dict[str, Any] = {"taken_at": taken_at, "game_id": game_id, "name": names[game_id], "steam_appid": appid}
        for label, fetch in (
            ("players", fetch_current_players),
            ("reviews", fetch_review_summary),
            ("details", fetch_details),
        ):
            try:
                value = fetch(session, appid)
            except (requests.RequestException, ValueError, SteamNotJSON) as exc:
                print(f"  [warn] {label} for {game_id}: {exc}")
                continue
            if label == "players":
                row["current_players"] = value
            else:
                row.update(value)
            time.sleep(study.steam_pause)
        rows.append(row)
        print(f"  [steam] {names[game_id]}: {row.get('current_players')} playing, {row.get('total_reviews')} reviews")

    frame = pd.DataFrame(rows)
    study.ensure_dirs()
    out = study.processed_dir / "steam_snapshots.csv"
    if out.exists():
        frame = pd.concat([pd.read_csv(out), frame], ignore_index=True)
    frame.to_csv(out, index=False)
    summarize_snapshots(study, frame)
    print(f"  [saved] {out} ({len(rows)} games this run; {len(frame)} rows total)")
    return frame


def summarize_snapshots(study: Study, frame: pd.DataFrame) -> pd.DataFrame:
    """Per game: peak and latest players, latest review totals, snapshot count."""
    if frame.empty:
        return frame
    frame = frame.sort_values("taken_at")
    latest = frame.groupby("game_id").tail(1).set_index("game_id")
    players = pd.to_numeric(frame["current_players"], errors="coerce") if "current_players" in frame else None
    summary = pd.DataFrame(
        {
            "name": latest["name"],
            "steam_appid": latest["steam_appid"],
            "snapshots": frame.groupby("game_id").size(),
            "peak_players": players.groupby(frame["game_id"]).max() if players is not None else None,
            "latest_players": latest.get("current_players"),
            "total_reviews": latest.get("total_reviews"),
            "positive_ratio": latest.get("positive_ratio"),
            "first_snapshot": frame.groupby("game_id")["taken_at"].min(),
            "last_snapshot": latest["taken_at"],
        }
    ).reset_index().rename(columns={"index": "game_id"})
    summary = summary.sort_values(["peak_players", "total_reviews"], ascending=False, na_position="last")
    out = study.processed_dir / "steam_summary.csv"
    summary.to_csv(out, index=False)
    return summary


REVIEW_COLUMNS = [
    "item_id", "source", "kind", "text", "engagement", "created_at", "day", "window", "group",
    "thread_id", "post_title", "permalink", "game_id", "game_ids", "voted_up", "playtime_hours",
]


def review_rows(study: Study, game: Game, appid: int, reviews: list[dict]) -> list[dict]:
    rows = []
    for review in reviews:
        created = review.get("timestamp_created")
        text = clean_text(review.get("review"))
        if not text or not study.in_window(created):
            continue
        rows.append(
            {
                "item_id": f"steam:review_{review.get('recommendationid')}",
                "source": "steam",
                "kind": "review",
                "text": text,
                "engagement": int(review.get("votes_up") or 0),
                "created_at": str(created),
                "day": iso_day(created),
                "window": study.window_for(created),
                "group": game.id,
                "thread_id": str(appid),
                "post_title": game.name,
                "permalink": f"https://steamcommunity.com/profiles/{(review.get('author') or {}).get('steamid', '')}/recommended/{appid}/",
                "game_id": game.id,
                "game_ids": game.id,
                "voted_up": bool(review.get("voted_up")),
                "playtime_hours": round(((review.get("author") or {}).get("playtime_forever") or 0) / 60, 1),
            }
        )
    return rows


def fetch_reviews(session: requests.Session, study: Study, appid: int, limit: int) -> list[dict]:
    """Newest reviews first, paged with Steam's cursor, stopping before the window starts."""
    reviews: list[dict] = []
    cursor = "*"
    window_start, _ = study.epoch_bounds()
    while len(reviews) < limit:
        payload = steam_json(
            _json(),
            REVIEWS_URL.format(appid=appid),
            params={
                "json": 1,
                "filter": "recent",
                "language": study.steam_review_language,
                "purchase_type": "all",
                "num_per_page": min(100, limit - len(reviews)),
                "cursor": cursor,
            },
            pause=study.steam_pause,
        )
        batch = (payload or {}).get("reviews") or []
        if not batch:
            break
        reviews.extend(batch)
        next_cursor = payload.get("cursor")
        oldest = min(int(item.get("timestamp_created") or 0) for item in batch)
        if not next_cursor or next_cursor == cursor or oldest < window_start:
            break
        cursor = next_cursor
    return reviews[:limit]


def collect_steam_reviews(
    study: Study,
    refresh: bool = False,
    session: requests.Session | None = None,
    appids: dict[str, int] | None = None,
) -> pd.DataFrame:
    session = session or make_session()
    study.ensure_dirs()

    def fetch() -> dict:
        resolved = resolve_appids(study, session) if appids is None else appids
        out: dict[str, Any] = {}
        for game in study.games:
            appid = resolved.get(game.id)
            if not appid:
                continue
            try:
                out[game.id] = {"appid": appid, "reviews": fetch_reviews(session, study, appid, study.steam_reviews_per_game)}
                print(f"  [steam] {game.name}: {len(out[game.id]['reviews'])} reviews")
            except (requests.RequestException, SteamNotJSON) as exc:
                print(f"  [skip] reviews for {game.name}: {exc}")
        return out

    print("Collecting Steam reviews...")
    cache = study.raw_dir / "steam_reviews_raw.json"
    raw = None
    if cache.exists() and not refresh:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        if any(entry.get("reviews") for entry in raw.values()):
            print(f"  [cache] Loaded {cache}")
        else:
            # An earlier run cached nothing (for example while appreviews sent HTML). Try again.
            print(f"  [cache] {cache} has no reviews; fetching again")
            raw = None
    if raw is None:
        raw = fetch()
        if any(entry.get("reviews") for entry in raw.values()):
            cache.write_text(json.dumps(raw, indent=2, default=str), encoding="utf-8")
            print(f"  [saved] Cached raw response to {cache}")

    games = {game.id: game for game in study.games}
    rows = []
    for game_id, entry in raw.items():
        if game_id in games:
            rows.extend(review_rows(study, games[game_id], int(entry["appid"]), entry.get("reviews") or []))
    frame = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    frame = frame.drop_duplicates(subset=["item_id"]).reset_index(drop=True)
    out = study.processed_dir / "steam_reviews.csv"
    # Written even when empty, so `score` sees the step ran.
    frame.to_csv(out, index=False)
    if frame.empty:
        fetched = sum(len(entry.get("reviews") or []) for entry in raw.values())
        print(
            f"  [warn] No Steam reviews in the study window. {len(raw)} roster games had a Steam appid, "
            f"{fetched} reviews came back. Add steam_appid to roster games (see steam_appids.csv), "
            "or widen the study window."
        )
    print(f"  [saved] {out} ({len(frame)} reviews)")
    return frame


def collect_steam(study: Study, refresh: bool = False) -> None:
    """`collect --source steam`: a snapshot, then review text."""
    print("Collecting Steam snapshot...")
    session = make_session()
    appids = resolve_appids(study, session)
    snapshot_steam(study, session=session, appids=appids)
    collect_steam_reviews(study, refresh=refresh, session=session, appids=appids)
