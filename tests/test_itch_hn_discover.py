"""itch.io and Hacker News collectors and link discovery, with fake HTTP.

    uv run --with pytest pytest tests
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from sociomancy.sources import discover, hackernews, itch
from sociomancy.studies.config import load_study

ROOT = Path(__file__).resolve().parents[1]

BROWSE_HTML = """
<div class="game_cell" data-game_id="101">
  <div class="game_cell_data">
    <div class="game_title"><a class="title game_link" href="https://bob.itch.io/neon-drift?ref=x">Neon Drift</a></div>
    <div class="game_text">A racer I vibe coded with Claude</div>
    <div class="game_author"><a href="https://bob.itch.io">bob</a></div>
    <div class="game_genre">Racing</div>
    <div class="game_rating"><span class="rating_count">(1,204 total ratings)</span></div>
  </div>
</div>
<div class="game_cell" data-game_id="102">
  <div class="game_title"><a class="title game_link" href="https://ann.itch.io/codex-mortis">Codex Mortis</a></div>
  <div class="game_text">Bullet heaven made with AI</div>
  <div class="game_author"><a href="https://ann.itch.io">ann</a></div>
</div>
"""

GAME_PAGE = """<html><head><script type="application/ld+json">
{"@type": "Product", "name": "Neon Drift", "aggregateRating": {"ratingValue": "4.6", "ratingCount": 1210}}
</script></head></html>"""


class FakeResponse:
    def __init__(self, url, payload=None, text="", status=200):
        self.url, self._payload, self.text, self.status_code = url, payload, text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise itch.requests.HTTPError(str(self.status_code))

    def json(self):
        return self._payload


class FakeItch:
    def __init__(self):
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        params = params or {}
        self.calls.append((url, params))
        if url.startswith("https://itch.io/games/"):
            if params.get("page", 1) > 1:
                return FakeResponse(url, {"content": "", "num_items": 0})
            return FakeResponse(url, {"content": BROWSE_HTML, "num_items": 2})
        return FakeResponse(url, text=GAME_PAGE if "neon-drift" in url else "<html></html>")


class FakeHN:
    def __init__(self):
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(params)
        query = params["query"]
        hits = []
        if query == "vibe coded game":
            hits = [
                {"objectID": "1", "title": "Show HN: Swing City, a swinging game I vibe coded",
                 "url": "https://swing.earthtojake.com/?play", "points": 412, "num_comments": 120,
                 "created_at_i": 1796000000},
                {"objectID": "2", "title": "Show HN: Pixel Pals, an LLM pet game", "url": "https://pixelpals.app/",
                 "points": 88, "num_comments": 30, "created_at_i": 1796500000},
                {"objectID": "3", "title": "Old story", "url": "https://old.example.com", "points": 5,
                 "created_at_i": 1700000000},
            ]
        return FakeResponse(url, {"hits": hits})


@pytest.fixture()
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(itch, "PAUSE", 0)
    monkeypatch.setattr(hackernews, "PAUSE", 0)
    loaded = load_study(ROOT / "config/studies/ai_games.json")
    return replace(loaded, itch_tags=("vibe-coding",), itch_sorts=("top-rated",), itch_pages=2,
                   hn_queries=("vibe coded game",))


def test_browse_url():
    assert itch.browse_url("top-rated", "vibe-coding") == "https://itch.io/games/top-rated/tag-vibe-coding"
    assert itch.browse_url("popular", "llm") == "https://itch.io/games/tag-llm"
    with pytest.raises(ValueError):
        itch.browse_url("best", "llm")


def test_parse_browse_and_game_page():
    cells = itch.parse_browse_cells(BROWSE_HTML)
    assert [cell["title"] for cell in cells] == ["Neon Drift", "Codex Mortis"]
    assert cells[0]["url"] == "https://bob.itch.io/neon-drift"
    assert cells[0]["browse_rating_count"] == 1204
    assert itch.parse_game_page(GAME_PAGE) == {"rating_avg": 4.6, "rating_count": 1210}
    assert itch.parse_game_page("<html></html>")["rating_count"] == 0


def test_collect_itch(study):
    frame = itch.collect_itch(study, session=FakeItch())
    assert list(frame["title"]) == ["Neon Drift", "Codex Mortis"]
    assert frame.loc[0, "rating_count"] == 1210
    assert frame.loc[1, "game_id"] == "codex_mortis"
    assert (study.processed_dir / "itch_games.csv").exists()


def test_hn_search_plan(study):
    plan = hackernews.search_plan(study)
    assert plan[0] == {"query": "vibe coded game", "url_only": False}
    assert {"query": '"Swing City"', "url_only": False} in plan
    assert {"query": "swing.earthtojake.com", "url_only": True} in plan


def test_collect_hn(study):
    fake = FakeHN()
    frame = hackernews.collect_hackernews(study, session=fake)
    assert list(frame["thread_id"]) == ["1", "2"]  # story 3 is outside the window
    assert frame.loc[0, "game_id"] == "swing_city"
    assert frame.loc[0, "group"] == "show_hn"
    assert "numericFilters" in fake.calls[0]
    mentions = pd.read_csv(study.processed_dir / "hn_game_mentions.csv")
    assert mentions.loc[0, "game_id"] == "swing_city"


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://swing.earthtojake.com/?play", "swing.earthtojake.com"),
        ("https://www.Pixelpals.app/play", "pixelpals.app"),
        ("https://store.steampowered.com/app/12345/Some_Game/", "store.steampowered.com/app/12345"),
        ("https://bob.itch.io/neon-drift/devlog/1", "bob.itch.io/neon-drift"),
        ("https://bob.itch.io", ""),
        ("not a url", ""),
    ],
)
def test_link_key(url, key):
    assert discover.link_key(url) == key


def test_discover_finds_new_links_only(study):
    study.ensure_dirs()
    reddit = pd.DataFrame(
        [
            {"source": "reddit", "group": "WebGames", "post_title": "Try Pixel Pals", "text": "https://pixelpals.app",
             "link_url": "", "engagement": 50, "permalink": "/r/WebGames/a"},
            {"source": "reddit", "group": "vibecoding", "post_title": "Swing!", "text": "",
             "link_url": "https://swing.earthtojake.com", "engagement": 300, "permalink": "/r/vibecoding/b"},
            {"source": "reddit", "group": "vibecoding", "post_title": "clip", "text": "https://youtu.be/xyz",
             "link_url": "https://v.redd.it/abc", "engagement": 900, "permalink": "/r/vibecoding/c"},
        ]
    )
    reddit.to_csv(study.processed_dir / "reddit_items.csv", index=False)
    hackernews.collect_hackernews(study, session=FakeHN())
    itch.collect_itch(study, session=FakeItch())

    result = discover.discover_games(study)
    keys = list(result["key"])
    assert keys[0] == "pixelpals.app"  # shared on Reddit and HN
    assert result.loc[result["key"] == "pixelpals.app", "places"].iloc[0] == 2
    assert "swing.earthtojake.com" not in keys  # already in the roster
    assert "youtu.be" not in keys and "v.redd.it" not in keys
    assert "bob.itch.io/neon-drift" in keys
    assert "ann.itch.io/codex-mortis" not in keys  # matched the roster by title
