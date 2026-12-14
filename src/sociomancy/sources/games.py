"""Tag collected rows with the roster games they mention.

A row matches a game when its text, title or link holds one of the game's
names or aliases as whole words, its URL host, or its Steam store link.
Matching is case-insensitive. A row can match several games; `game_ids`
lists them all, separated by ';', and `game_id` keeps the first (the one
whose match starts earliest in the text). Rows that match nothing keep an
empty `game_id` so later discovery can look at them. A game with `context`
words only matches by name when one of those words is also in the row.
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd

from sociomancy.studies.config import Game, Study

MATCH_COLUMNS = ("post_title", "text", "link_url", "permalink")


def _term_pattern(term: str) -> str:
    escaped = re.escape(term)
    # \b fails next to punctuation such as "Suck Up!", so only anchor the
    # sides of the term that start or end with a word character.
    start = r"(?<!\w)" if term[:1].isalnum() or term[:1] == "_" else ""
    end = r"(?!\w)" if term[-1:].isalnum() or term[-1:] == "_" else ""
    return f"{start}{escaped}{end}"


Matcher = tuple[str, Optional[re.Pattern], Optional[re.Pattern], Optional[re.Pattern]]


def _compile(parts: list[str]) -> re.Pattern | None:
    return re.compile("|".join(parts), re.IGNORECASE) if parts else None


def build_matchers(games: tuple[Game, ...]) -> list[Matcher]:
    """Per game: (id, name pattern, link pattern, context pattern)."""
    matchers = []
    for game in games:
        names = _compile([_term_pattern(term) for term in game.match_terms])
        links = []
        if game.host:
            links.append(re.escape(game.host))
        if game.steam_appid:
            links.append(rf"store\.steampowered\.com/app/{game.steam_appid}(?!\d)")
        context = _compile([_term_pattern(word) for word in game.context])
        if names is None and not links:
            continue
        matchers.append((game.id, names, _compile(links), context))
    return matchers


def match_games(text: str, matchers: list[Matcher]) -> list[str]:
    """Game ids found in `text`, ordered by where they first appear."""
    hits = []
    for game_id, names, links, context in matchers:
        starts = []
        if links is not None and (found := links.search(text)):
            starts.append(found.start())
        if names is not None and (found := names.search(text)):
            if context is None or context.search(text):
                starts.append(found.start())
        if starts:
            hits.append((min(starts), game_id))
    hits.sort()
    return [game_id for _, game_id in hits]


def _row_text(row: pd.Series, columns: list[str]) -> str:
    values = []
    for col in columns:
        value = row.get(col)
        if isinstance(value, str) and value:
            values.append(value)
    return "\n".join(values)


def tag_games(frame: pd.DataFrame, games: tuple[Game, ...]) -> pd.DataFrame:
    """Return a copy of `frame` with `game_id` and `game_ids` columns."""
    frame = frame.copy()
    if frame.empty:
        frame["game_id"] = pd.Series(dtype=str)
        frame["game_ids"] = pd.Series(dtype=str)
        return frame
    matchers = build_matchers(games)
    columns = [col for col in MATCH_COLUMNS if col in frame.columns]
    if not matchers or not columns:
        frame["game_id"] = ""
        frame["game_ids"] = ""
        return frame

    found = frame.apply(lambda row: match_games(_row_text(row, columns), matchers), axis=1)
    frame["game_id"] = found.map(lambda ids: ids[0] if ids else "")
    frame["game_ids"] = found.map(";".join)
    return frame


def write_roster(study: Study) -> None:
    """Save the roster as games.csv in the study's processed folder."""
    if not study.games:
        return
    study.ensure_dirs()
    rows = []
    for game in study.games:
        claims = {claim.metric: claim for claim in game.claims}
        players = claims.get("players")
        rows.append(
            {
                "game_id": game.id,
                "name": game.name,
                "segment": game.segment,
                "url": game.url,
                "steam_appid": game.steam_appid or "",
                "x_handle": game.x_handle,
                "launch_posts": ";".join(game.launch_posts),
                "claimed_players": players.value if players else "",
                "claimed_players_source": players.source if players else "",
            }
        )
    out = study.processed_dir / "games.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  [saved] {out} ({len(rows)} games)")


def summarize_mentions(study: Study, frame: pd.DataFrame, source: str) -> None:
    """Write <source>_game_mentions.csv: rows, posts and total score per game."""
    if frame.empty or "game_ids" not in frame.columns or not study.games:
        return
    exploded = frame.assign(game=frame["game_ids"].fillna("").str.split(";")).explode("game")
    exploded = exploded[exploded["game"] != ""]
    names = {game.id: game.name for game in study.games}
    summary = (
        exploded.groupby("game")
        .agg(
            items=("item_id", "size"),
            posts=("kind", lambda s: int((s == "post").sum())),
            comments=("kind", lambda s: int((s == "comment").sum())),
            total_engagement=("engagement", "sum"),
            groups=("group", lambda s: ";".join(sorted(set(map(str, s))))),
        )
        .reset_index()
        .rename(columns={"game": "game_id"})
    )
    roster = pd.DataFrame({"game_id": list(names), "name": list(names.values())})
    summary = roster.merge(summary, on="game_id", how="left")
    for col in ("items", "posts", "comments", "total_engagement"):
        summary[col] = summary[col].fillna(0).astype(int)
    summary["groups"] = summary["groups"].fillna("")
    summary = summary.sort_values(["total_engagement", "items"], ascending=False)
    out = study.processed_dir / f"{source}_game_mentions.csv"
    summary.to_csv(out, index=False)
    untagged = int((frame["game_id"].fillna("") == "").sum())
    print(f"  [saved] {out} ({len(summary)} games; {untagged} rows matched no game)")
