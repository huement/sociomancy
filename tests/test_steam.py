"""Steam collector parsing and commands, with Steam replaced by a fake session.

    uv run --with pytest pytest tests
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from sociomancy.sources import steam
from sociomancy.studies.config import load_study

ROOT = Path(__file__).resolve().parents[1]

STORE_PAGE = """
<html><body>
<div id="appHubAppName">Talk To Me</div>
<div class="game_area_description">
  <h2>About This Game</h2><p>A game.</p>
</div>
<div id="game_area_content_descriptors">
  <h2>AI Generated Content Disclosure</h2>
  <p>The developers describe how their game uses AI Generated Content like this:</p>
  <p>NPC dialogue is generated in real time by a large language model.</p>
</div>
</body></html>
"""

PLAIN_PAGE = """
<html><body><div id="appHubAppName">No AI Here</div>
<h2>About This Game</h2><p>Hand made.</p></body></html>
"""

PREGEN_PAGE = """
<html><body><div id="appHubAppName">Painted</div>
<div><h2>AI Generated Content Disclosure</h2>
<p>Some background paintings were made with AI and edited by our artist.</p></div></body></html>
"""

SEARCH_HTML = """
<a href="https://store.steampowered.com/app/111/Talk_To_Me/" data-ds-appid="111"><span class="title">Talk To Me</span></a>
<a href="https://store.steampowered.com/app/222/No_AI/" data-ds-appid="222"><span class="title">No AI Here</span></a>
<a href="https://store.steampowered.com/app/333/" data-ds-appid="333,334"><span class="title">Suck Up!</span></a>
"""


class FakeResponse:
    def __init__(self, url: str, payload=None, text: str = "", status: int = 200):
        self.url = url
        self._payload = payload
        self.text = text
        self.status_code = status
        self.headers = {"Content-Type": "application/json" if payload is not None else "text/html"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise steam.requests.HTTPError(str(self.status_code))

    def json(self):
        if self._payload is None:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._payload


class FakeSteam:
    """Answers the five Steam endpoints from fixed data."""

    pages = {111: STORE_PAGE, 222: PLAIN_PAGE, 333: PREGEN_PAGE}

    def __init__(self, empty_reviews: int = 0, html_reviews: bool = False):
        self.calls: list[str] = []
        self.empty_reviews = empty_reviews  # appreviews answers this many times with an empty body
        self.html_reviews = html_reviews  # appreviews answers with the store's HTML page
        # The collector sends JSON requests on its own cookie-free session; use this fake for both.
        steam._json_state.update({"session": self, "html_answers": 0})

    def get(self, url, params=None, headers=None, timeout=None):
        params = params or {}
        self.calls.append(url)
        if url.startswith("https://store.steampowered.com/app/"):
            appid = int(url.rstrip("/").split("/")[-1])
            return FakeResponse(url, text=self.pages.get(appid, PLAIN_PAGE))
        if url == steam.SEARCH_URL:
            if params.get("start", 0) > 0:
                return FakeResponse(url, {"results_html": "", "total_count": 3})
            return FakeResponse(url, {"results_html": SEARCH_HTML, "total_count": 3})
        if url.startswith("https://store.steampowered.com/appreviews/"):
            if self.html_reviews:
                return FakeResponse(url, None, text='<!DOCTYPE html> <html class=" responsive DesktopUI">')
            if self.empty_reviews > 0:
                self.empty_reviews -= 1
                return FakeResponse(url, None, text="")
            if params.get("filter") == "all":
                return FakeResponse(
                    url,
                    {
                        "success": 1,
                        "query_summary": {
                            "total_reviews": 200,
                            "total_positive": 150,
                            "total_negative": 50,
                            "review_score_desc": "Mostly Positive",
                        },
                    },
                )
            if params.get("cursor") != "*":
                return FakeResponse(url, {"success": 1, "reviews": [], "cursor": params.get("cursor")})
            return FakeResponse(
                url,
                {
                    "success": 1,
                    "cursor": "next",
                    "reviews": [
                        {
                            "recommendationid": "9",
                            "review": "The vampire NPCs are hilarious",
                            "timestamp_created": 1764000000,  # 2025-11-24, outside the window
                            "votes_up": 3,
                            "voted_up": True,
                            "author": {"steamid": "1", "playtime_forever": 120},
                        },
                        {
                            "recommendationid": "10",
                            "review": "AI slop, refunded",
                            "timestamp_created": 1797000000,  # 2026-12-12
                            "votes_up": 12,
                            "voted_up": False,
                            "author": {"steamid": "2", "playtime_forever": 30},
                        },
                    ],
                },
            )
        if url == steam.DETAILS_URL:
            appid = str(params["appids"])
            return FakeResponse(
                url,
                {
                    appid: {
                        "success": True,
                        "data": {
                            "name": "Suck Up!",
                            "is_free": False,
                            "price_overview": {"initial": 1999},
                            "release_date": {"date": "Dec 1, 2024"},
                            "genres": [{"description": "Indie"}, {"description": "Simulation"}],
                            "developers": ["Proxima"],
                            "recommendations": {"total": 187},
                        },
                    }
                },
            )
        if url == steam.PLAYERS_URL:
            return FakeResponse(url, {"response": {"result": 1, "player_count": 4321}})
        raise AssertionError(f"unexpected url {url}")


@pytest.fixture()
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(steam, "JSON_WAITS", (0, 0))
    loaded = load_study(ROOT / "config/studies/ai_games.json")
    return replace(loaded, steam_pause=0.0, steam_discover_terms=("AI",), steam_discover_pages=2)


def test_parse_store_page_live_disclosure():
    page = steam.parse_store_page(STORE_PAGE)
    assert page["title"] == "Talk To Me"
    assert page["has_ai_disclosure"] is True
    assert page["ai_disclosure"] == "NPC dialogue is generated in real time by a large language model."
    assert page["live_generated_hint"] is True


def test_parse_store_page_pregenerated_and_none():
    pregen = steam.parse_store_page(PREGEN_PAGE)
    assert pregen["has_ai_disclosure"] is True
    assert pregen["live_generated_hint"] is False
    assert steam.parse_store_page(PLAIN_PAGE)["has_ai_disclosure"] is False


def test_parse_search_results():
    assert steam.parse_search_appids(SEARCH_HTML) == [111, 222, 333]
    assert steam.parse_search_titles(SEARCH_HTML)[2] == (333, "Suck Up!")


def test_discover_keeps_only_disclosed_games(study):
    frame = steam.discover_steam(study, session=FakeSteam())
    assert list(frame["steam_appid"]) == [111, 333]
    assert set(frame.columns) >= {"ai_disclosure", "live_generated_hint", "total_reviews"}
    assert (study.processed_dir / "steam_ai_games.csv").exists()


def test_snapshot_resolves_appid_and_appends(study):
    fake = FakeSteam()
    first = steam.snapshot_steam(study, session=fake)
    assert list(first["game_id"]) == ["suck_up"]
    row = first.iloc[0]
    assert row["steam_appid"] == 333
    assert row["current_players"] == 4321
    assert row["total_reviews"] == 200
    assert row["price_usd"] == 19.99
    second = steam.snapshot_steam(study, session=fake)
    assert len(second) == 2
    summary = pd.read_csv(study.processed_dir / "steam_summary.csv")
    assert summary.loc[0, "snapshots"] == 2
    assert summary.loc[0, "peak_players"] == 4321
    assert (study.processed_dir / "steam_appids.csv").exists()


def test_reviews_keep_window_and_text_schema(study):
    frame = steam.collect_steam_reviews(study, session=FakeSteam(), appids={"suck_up": 333})
    assert list(frame["item_id"]) == ["steam:review_10"]
    row = frame.iloc[0]
    assert row["source"] == "steam" and row["game_id"] == "suck_up"
    assert row["window"] == "q4_2026"
    from sociomancy.sources.score import REQUIRED

    assert all(col in frame.columns for col in REQUIRED)


def test_review_summary_retries_empty_body(study):
    fake = FakeSteam(empty_reviews=2)  # first answer and the re-check are both empty
    summary = steam.fetch_review_summary(fake, 333)
    assert summary["total_reviews"] == 200
    assert summary["reviews_from"] == "appreviews"


def test_review_summary_falls_back_to_appdetails(study, capsys):
    fake = FakeSteam(empty_reviews=99)
    summary = steam.fetch_review_summary(fake, 333)
    assert summary == {"total_reviews": 187, "reviews_from": "appdetails"}
    assert "was not JSON (HTTP 200, text/html" in capsys.readouterr().out


def test_discover_survives_empty_review_answers(study):
    frame = steam.discover_steam(study, session=FakeSteam(empty_reviews=99))
    assert list(frame["steam_appid"]) == [111, 333]
    assert list(frame["reviews_from"]) == ["appdetails", "appdetails"]


def test_html_reviews_fall_back_without_waiting_and_stop_asking(study, monkeypatch, capsys):
    monkeypatch.setattr(steam, "JSON_WAITS", (60, 60))  # a retry would hang the test
    fake = FakeSteam(html_reviews=True)
    for appid in (111, 222, 333, 111, 222):
        assert steam.fetch_review_summary(fake, appid)["reviews_from"] == "appdetails"
    review_calls = [url for url in fake.calls if "/appreviews/" in url]
    assert len(review_calls) == steam.APPREVIEWS_GIVE_UP
    out = capsys.readouterr().out
    assert "from https://store.steampowered.com/appreviews/111" in out
    assert "using appdetails for the rest of this run" in out


def test_json_session_has_no_store_cookies():
    session = steam.json_session()
    assert not session.cookies
    assert session.headers["Accept"] == "application/json"


def test_reviews_file_written_even_when_empty(study):
    frame = steam.collect_steam_reviews(study, session=FakeSteam(), appids={})
    assert frame.empty
    saved = pd.read_csv(study.processed_dir / "steam_reviews.csv")
    assert saved.empty and "item_id" in saved.columns
    assert not (study.raw_dir / "steam_reviews_raw.json").exists()  # nothing worth caching


def test_empty_review_cache_is_fetched_again(study):
    study.ensure_dirs()
    (study.raw_dir / "steam_reviews_raw.json").write_text('{"suck_up": {"appid": 333, "reviews": []}}')
    frame = steam.collect_steam_reviews(study, session=FakeSteam(), appids={"suck_up": 333})
    assert list(frame["item_id"]) == ["steam:review_10"]
    assert '"recommendationid": "10"' in (study.raw_dir / "steam_reviews_raw.json").read_text()
