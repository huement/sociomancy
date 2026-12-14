"""Suggest games for the roster from the links people share.

Reads the collected tables (`reddit_items.csv`, `hn_items.csv`,
`itch_games.csv`), pulls every outbound link, and groups them by what the
link points to:

- a Steam store link -> `store.steampowered.com/app/<appid>`
- an itch.io game -> `<author>.itch.io/<game>`
- any other site -> its host, e.g. `swing.earthtojake.com`

Social sites, image hosts and video sites are ignored, and so are links that
already belong to a roster game. What remains is ranked by how many
different places shared it and the engagement those shares got, and written
to `discover_candidates.csv` for you to review. Nothing is added to the
config automatically.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pandas as pd

from sociomancy.studies.config import Study

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)
IGNORED_HOSTS = {
    "reddit.com", "redd.it", "i.redd.it", "v.redd.it", "preview.redd.it", "old.reddit.com", "redditmedia.com",
    "youtube.com", "youtu.be", "m.youtube.com", "twitter.com", "x.com", "t.co", "imgur.com", "i.imgur.com",
    "discord.gg", "discord.com", "github.com", "gist.github.com", "news.ycombinator.com", "medium.com",
    "wikipedia.org", "en.wikipedia.org", "google.com", "docs.google.com", "drive.google.com", "tiktok.com",
    "instagram.com", "facebook.com", "linkedin.com", "twitch.tv", "streamable.com", "giphy.com", "gfycat.com",
    "patreon.com", "ko-fi.com", "bsky.app", "threads.net", "substack.com", "openai.com", "chatgpt.com",
    "anthropic.com", "claude.ai", "cursor.com", "store.steampowered.com", "steamcommunity.com", "itch.io",
    "apps.apple.com", "play.google.com", "archive.org", "web.archive.org",
}


def _host(netloc: str) -> str:
    host = netloc.lower().split("@")[-1].split(":")[0]
    return host[4:] if host.startswith("www.") else host


def link_key(url: str) -> str:
    """What a link points to, or '' when it is not a candidate game."""
    try:
        parsed = urlparse(url.strip().rstrip(".,;:!?"))
    except ValueError:
        return ""
    host = _host(parsed.netloc)
    if not host or "." not in host:
        return ""
    parts = [part for part in parsed.path.split("/") if part]
    if host == "store.steampowered.com" and len(parts) >= 2 and parts[0] == "app" and parts[1].isdigit():
        return f"store.steampowered.com/app/{parts[1]}"
    if host.endswith(".itch.io") and host != "itch.io":
        return f"{host}/{parts[0]}" if parts else ""
    return host


def _ignored(key: str, extra: tuple[str, ...]) -> bool:
    if key.startswith("store.steampowered.com/app/") or ".itch.io/" in key:
        return False
    blocked = IGNORED_HOSTS | set(extra)
    return any(key == host or key.endswith(f".{host}") for host in blocked)


def roster_keys(study: Study) -> set[str]:
    keys = set()
    for game in study.games:
        if game.url:
            keys.add(link_key(game.url if "://" in game.url else f"https://{game.url}"))
        if game.steam_appid:
            keys.add(f"store.steampowered.com/app/{game.steam_appid}")
    keys.discard("")
    return keys


def extract_links(row: pd.Series) -> list[str]:
    links = []
    link_url = row.get("link_url")
    if isinstance(link_url, str) and link_url:
        links.append(link_url)
    text = row.get("text")
    if isinstance(text, str):
        links.extend(URL_RE.findall(text))
    return links


def _load(study: Study) -> list[pd.DataFrame]:
    frames = []
    for name in ("reddit_items.csv", "hn_items.csv"):
        path = study.processed_dir / name
        if path.exists():
            frames.append(pd.read_csv(path))
    itch_path = study.processed_dir / "itch_games.csv"
    if itch_path.exists():
        itch = pd.read_csv(itch_path)
        if not itch.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "source": "itch",
                        "group": itch.get("tags", ""),
                        "post_title": itch["title"],
                        "text": itch.get("short_text", ""),
                        "link_url": itch["url"],
                        "engagement": pd.to_numeric(itch.get("rating_count", 0), errors="coerce").fillna(0),
                        "permalink": itch["url"],
                        "game_id": itch["game_id"].fillna("") if "game_id" in itch else "",
                    }
                )
            )
    return frames


def find_candidates(study: Study, frames: list[pd.DataFrame]) -> pd.DataFrame:
    known = roster_keys(study)
    shares = []
    for frame in frames:
        for _, row in frame.iterrows():
            # An itch.io listing that already matched a roster game is that game.
            if row.get("source") == "itch" and str(row.get("game_id") or "") not in {"", "nan"}:
                continue
            keys = {link_key(url) for url in extract_links(row)}
            for key in keys:
                if not key or key in known or _ignored(key, study.discover_ignore_hosts):
                    continue
                shares.append(
                    {
                        "key": key,
                        "source": str(row.get("source") or ""),
                        "group": str(row.get("group") or ""),
                        "engagement": float(row.get("engagement") or 0),
                        "title": str(row.get("post_title") or ""),
                        "permalink": str(row.get("permalink") or ""),
                    }
                )
    if not shares:
        return pd.DataFrame()
    data = pd.DataFrame(shares)
    data["place"] = data["source"] + ":" + data["group"]
    grouped = data.sort_values("engagement", ascending=False).groupby("key")
    result = pd.DataFrame(
        {
            "shares": grouped.size(),
            "places": grouped["place"].nunique(),
            "sources": grouped["source"].agg(lambda s: ";".join(sorted(set(s)))),
            "total_engagement": grouped["engagement"].sum().astype(int),
            "top_title": grouped["title"].first(),
            "top_permalink": grouped["permalink"].first(),
        }
    ).reset_index()
    result["url"] = "https://" + result["key"]
    result = result.sort_values(["places", "total_engagement", "shares"], ascending=False)
    return result[["key", "url", "places", "shares", "sources", "total_engagement", "top_title", "top_permalink"]]


def discover_games(study: Study, top: int = 50) -> pd.DataFrame:
    frames = _load(study)
    if not frames:
        print("  [skip] Nothing collected yet. Run collect for reddit, hn or itch first.")
        return pd.DataFrame()
    result = find_candidates(study, frames)
    if result.empty:
        print("  [warn] No new links found outside the roster.")
        return result
    study.ensure_dirs()
    out = study.processed_dir / "discover_candidates.csv"
    result.to_csv(out, index=False)
    print(f"  [saved] {out} ({len(result)} candidates)")
    for _, row in result.head(top).iterrows():
        print(f"  {row['places']:>3} places  {row['total_engagement']:>7}  {row['key']}  ({row['top_title'][:60]})")
    return result
