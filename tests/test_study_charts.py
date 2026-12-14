"""Chart specs for the AI games study: which charts appear for which data, and
that every spec passes build_charts' own spec check.

    uv run --with pytest pytest tests
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from sociomancy.sources import study_charts
from sociomancy.studies.config import load_study

ROOT = Path(__file__).resolve().parents[1]


def _build_charts_module():
    """Import src/charts/build_charts.py without a browser or video encoder."""
    for name in ("pyppeteer", "moviepy"):
        if importlib.util.find_spec(name) is None:
            stub = types.ModuleType(name)
            stub.launch = None
            stub.ImageSequenceClip = None
            sys.modules[name] = stub
    if importlib.util.find_spec("PIL") is None:
        pytest.skip("Pillow not installed")
    spec = importlib.util.spec_from_file_location("build_charts", ROOT / "src/charts/build_charts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loaded = load_study(ROOT / "config/studies/ai_games.json")
    loaded.ensure_dirs()
    return loaded


def _write(study, name, rows):
    pd.DataFrame(rows).to_csv(study.processed_dir / name, index=False)


def _full_data(study):
    _write(study, "leaderboard.csv", [
        {"rank": 1, "game_id": "swing_city", "name": "Swing City", "segment": "built_with_ai", "reach_score": 100,
         "metrics_used": "claimed_players;reddit", "claimed_players_pct": 1.0, "reddit_pct": 1.0},
        {"rank": 2, "game_id": "vibe_sail", "name": "Vibe Sail", "segment": "built_with_ai", "reach_score": 20,
         "metrics_used": "claimed_players;reddit", "claimed_players_pct": 0.0, "reddit_pct": 0.5},
        {"rank": 1, "game_id": "inzoi", "name": "inZOI", "segment": "runtime_ai", "reach_score": 90,
         "metrics_used": "steam_peak_players", "steam_peak_players_pct": 1.0},
    ])
    _write(study, "reddit_game_mentions.csv", [
        {"game_id": "swing_city", "name": "Swing City", "items": 5, "posts": 2, "comments": 3, "total_engagement": 800},
        {"game_id": "vibe_sail", "name": "Vibe Sail", "items": 0, "posts": 0, "comments": 0, "total_engagement": 0},
    ])
    _write(study, "reddit_items.csv", [
        {"item_id": "a", "kind": "post", "group": "vibecoding", "game_id": "swing_city"},
        {"item_id": "b", "kind": "post", "group": "vibecoding", "game_id": ""},
        {"item_id": "c", "kind": "post", "group": "WebGames", "game_id": ""},
    ])
    _write(study, "hn_game_mentions.csv", [{"game_id": "swing_city", "name": "Swing City", "total_engagement": 412}])
    _write(study, "itch_games.csv", [{"title": "Neon Drift", "rating_count": 1210}, {"title": "Quiet", "rating_count": 0}])
    _write(study, "steam_summary.csv", [
        {"game_id": "inzoi", "name": "inZOI", "latest_players": 9000, "total_reviews": 50000, "positive_ratio": 0.71,
         "last_snapshot": "2026-12-14T18:00:00+00:00"},
    ])
    _write(study, "steam_snapshots.csv", [
        {"taken_at": "2026-12-13T18:00:00+00:00", "name": "inZOI", "current_players": 8000},
        {"taken_at": "2026-12-14T18:00:00+00:00", "name": "inZOI", "current_players": 9000},
    ])
    _write(study, "steam_ai_games.csv", [
        {"title": "Talk To Me", "total_reviews": 300, "ai_runtime": "live", "ai_modality": "text"},
        {"title": "Painted", "total_reviews": 40, "ai_runtime": "pre_generated", "ai_modality": "art"},
    ])
    _write(study, "discover_candidates.csv", [{"key": "pixelpals.app", "places": 3}])
    _write(study, "scored_texts.csv", [
        {"item_id": "a", "game_id": "swing_city", "sentiment": "Positive", "complaint_category": ""},
        {"item_id": "b", "game_id": "swing_city", "sentiment": "Negative", "complaint_category": "Bugs / quality"},
        {"item_id": "c", "game_id": "inzoi", "sentiment": "Neutral", "complaint_category": "AI slop / low effort"},
    ])


def test_full_data_writes_every_chart(study):
    _full_data(study)
    out = study_charts.write_chart_specs(study)
    names = sorted(path.stem for path in out.glob("*.json"))
    assert names == sorted([
        "leaderboard_built_with_ai", "reach_mix_built_with_ai", "leaderboard_runtime_ai",
        "reddit_games", "reddit_subreddits", "hn_games", "itch_top",
        "steam_players", "steam_reviews", "steam_players_over_time",
        "steam_ai_top", "steam_ai_runtime", "steam_ai_modality",
        "discover_candidates", "sentiment_by_game", "complaints_mix",
    ])
    reddit = json.loads((out / "reddit_games.json").read_text())
    assert reddit["option"]["yAxis"]["data"] == ["Swing City"]  # zero-mention games left out


def test_no_data_writes_nothing(study, capsys):
    out = study_charts.write_chart_specs(study)
    assert list(out.glob("*.json")) == []
    assert "No chart data yet" in capsys.readouterr().out


def test_old_specs_are_replaced(study):
    _full_data(study)
    out = study_charts.write_chart_specs(study)
    (study.processed_dir / "discover_candidates.csv").unlink()
    study_charts.write_chart_specs(study)
    assert not (out / "discover_candidates.json").exists()


def test_specs_pass_build_charts_check(study):
    build_charts = _build_charts_module()
    _full_data(study)
    out = study_charts.write_chart_specs(study)
    for path in out.glob("*.json"):
        for spec in build_charts._load_chart_specs(path):
            assert spec["filename"] == path.stem
            assert spec["title"] and spec["option"]["series"]
