"""Roster parsing, game tagging, and Reddit search helpers.

    uv run --with pytest pytest tests
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from sociomancy.sources.games import build_matchers, match_games, tag_games
from sociomancy.sources.reddit import (
    _tag_with_thread,
    search_batches,
    search_timeframe,
    subreddit_queries,
)
from sociomancy.studies.config import load_study

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def study():
    return load_study(ROOT / "config/studies/ai_games.json")


def test_ai_games_config_loads(study):
    ids = [game.id for game in study.games]
    assert "swing_city" in ids and "inzoi" in ids
    swing = next(game for game in study.games if game.id == "swing_city")
    assert swing.host == "swing.earthtojake.com"
    assert swing.claims[0].metric == "players"
    assert swing.claims[0].value == 70000
    assert swing.claims[0].source.startswith("https://x.com/earthtojake/")
    assert study.reddit_search_game_names is True


def test_gta6_config_still_loads():
    study = load_study(ROOT / "config/studies/gta6.json")
    assert study.games == ()
    assert study.reddit_search_game_names is False


def test_duplicate_game_ids_rejected(tmp_path):
    data = json.loads((ROOT / "config/studies/ai_games.json").read_text())
    data["games"].append(dict(data["games"][0]))
    path = tmp_path / "dup.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="used twice"):
        load_study(path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Just played swing.earthtojake.com/?play, so good", ["swing_city"]),
        ("Swing City is my favourite vibe coded game", ["swing_city"]),
        ("Suck Up! is hilarious", ["suck_up"]),
        ("suck up to your boss", []),
        ("I tried inZOI and then AI Dungeon", ["inzoi", "ai_dungeon"]),
        ("Oasis are touring again", []),
        ("Oasis by Decart generates Minecraft frames live", ["oasis"]),
        ("Combat Mission: Shock Force 2 patch notes", []),
        ("Combat Mission, a vibe coded browser shooter", ["combat_mission"]),
        ("swinging in the city", []),
    ],
)
def test_match_games(study, text, expected):
    assert match_games(text, build_matchers(study.games)) == expected


def test_tag_games_and_comment_inheritance(study):
    frame = pd.DataFrame(
        [
            {"item_id": "reddit:t3_a", "kind": "post", "thread_id": "a", "post_title": "Swing City hit 70k",
             "text": "Swing City hit 70k", "link_url": "", "permalink": ""},
            {"item_id": "reddit:t1_b", "kind": "comment", "thread_id": "a", "post_title": "Swing City hit 70k",
             "text": "the physics feel great", "link_url": "", "permalink": ""},
            {"item_id": "reddit:t3_c", "kind": "post", "thread_id": "c", "post_title": "Look",
             "text": "Look", "link_url": "https://swing.earthtojake.com/?play", "permalink": ""},
            {"item_id": "reddit:t3_d", "kind": "post", "thread_id": "d", "post_title": "Unrelated",
             "text": "Unrelated", "link_url": "", "permalink": ""},
        ]
    )
    tagged = tag_games(frame, study.games)
    assert list(tagged["game_id"]) == ["swing_city", "swing_city", "swing_city", ""]

    plain = frame.copy()
    plain.loc[1, "post_title"] = ""
    inherited = _tag_with_thread(plain, study)
    assert inherited.loc[1, "game_id"] == "swing_city"
    assert inherited.loc[3, "game_ids"] == ""


def test_search_timeframe():
    today = date(2026, 12, 14)
    assert search_timeframe(date(2026, 12, 14), today) == "day"
    assert search_timeframe(date(2026, 12, 10), today) == "week"
    assert search_timeframe(date(2026, 11, 20), today) == "month"
    assert search_timeframe(date(2026, 9, 15), today) == "year"
    assert search_timeframe(date(2024, 1, 1), today) == "all"


def test_subreddit_queries_add_game_names(study):
    vibecoding = next(sub for sub in study.subreddits if sub.name == "vibecoding")
    terms = subreddit_queries(study, vibecoding)
    assert terms[0] == "game"
    assert "Swing City" in terms and "inZOI" in terms
    whole = next(sub for sub in study.subreddits if sub.name == "aigamedev")
    assert subreddit_queries(study, whole) == ()


def test_search_batches_stay_short(study):
    vibecoding = next(sub for sub in study.subreddits if sub.name == "vibecoding")
    batches = search_batches(subreddit_queries(study, vibecoding), limit=120)
    assert len(batches) > 1
    assert all(len(batch) <= 120 for batch in batches)
    assert '"Swing City"' in " ".join(batches)
