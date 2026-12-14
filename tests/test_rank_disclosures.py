"""Leaderboard scoring, disclosure labelling, and the new chart templates.

    uv run --with pytest pytest tests
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from sociomancy.sources import disclosures, rank
from sociomancy.studies.config import load_study

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loaded = load_study(ROOT / "config/studies/ai_games.json")
    loaded.ensure_dirs()
    return loaded


def _write(study, name, rows):
    pd.DataFrame(rows).to_csv(study.processed_dir / name, index=False)


def test_weights_load_from_config(study):
    assert study.weights["steam_peak_players"] == 0.30


def test_rank_scores_within_segment(study):
    _write(study, "steam_summary.csv", [
        {"game_id": "inzoi", "peak_players": 20000, "total_reviews": 50000},
        {"game_id": "suck_up", "peak_players": 3000, "total_reviews": 9000},
    ])
    _write(study, "reddit_game_mentions.csv", [
        {"game_id": "inzoi", "total_engagement": 500},
        {"game_id": "suck_up", "total_engagement": 2000},
        {"game_id": "swing_city", "total_engagement": 1200},
        {"game_id": "vibe_sail", "total_engagement": 0},
    ])
    _write(study, "hn_game_mentions.csv", [{"game_id": "swing_city", "total_engagement": 412}])

    board = rank.rank_games(study)
    runtime = board[board["segment"] == "runtime_ai"].set_index("game_id")
    built = board[board["segment"] == "built_with_ai"].set_index("game_id")

    assert runtime.loc["inzoi", "rank"] == 1
    assert set(runtime.loc["inzoi", "metrics_used"].split(";")) == {"steam_peak_players", "steam_reviews", "reddit"}
    assert runtime.loc["inzoi", "reach_score"] > runtime.loc["suck_up", "reach_score"]
    assert runtime.loc["ai_dungeon", "reach_score"] == 0

    # Swing City leads its segment: the only claim, the only HN points, top Reddit score.
    assert built.loc["swing_city", "rank"] == 1
    assert built.loc["swing_city", "reach_score"] == 100.0
    assert "steam_peak_players" not in built.loc["swing_city", "metrics_used"]
    assert built.loc["vibe_sail", "reach_score"] == 0
    assert (study.processed_dir / "leaderboard.csv").exists()


def test_rank_without_any_data(study):
    board = rank.rank_games(study)
    assert (board["reach_score"] == 0).sum() == len(study.games) - 1  # only Swing City has a claim
    assert board.loc[board["game_id"] == "swing_city", "reach_score"].iloc[0] == 100.0


def test_custom_weights_rescale(study):
    _write(study, "reddit_game_mentions.csv", [
        {"game_id": "inzoi", "total_engagement": 100},
        {"game_id": "suck_up", "total_engagement": 50},
    ])
    board = rank.rank_games(study, weights={"reddit": 1.0})
    inzoi = board.set_index("game_id").loc["inzoi"]
    assert inzoi["reach_score"] == 100.0


def test_label_disclosures_with_fake_classifier():
    frame = pd.DataFrame({"ai_disclosure": [
        "NPC dialogue is generated in real time by an LLM.",
        "Some background paintings were made with AI and edited by our artist.",
    ]})

    def fake(texts, hypotheses):
        picks = []
        for text in texts:
            live = "real time" in text
            if "live while" in hypotheses[0]:
                picks.append(hypotheses[0] if live else hypotheses[1])
            elif any("used for art" in h for h in hypotheses):
                wanted = "used for text" if live else "used for art"
                picks.append(next(h for h in hypotheses if wanted in h))
            else:
                picks.append(hypotheses[0])
        return picks

    labelled = disclosures.label_disclosures(frame, fake)
    assert list(labelled["ai_runtime"]) == ["live", "pre_generated"]
    assert list(labelled["ai_modality"]) == ["text", "art"]
    assert list(labelled["segment_guess"]) == ["runtime_ai", "steam_disclosure"]
    assert set(labelled.columns) >= set(disclosures.AXES)


def test_classify_disclosures_rewrites_file(study):
    _write(study, "steam_ai_games.csv", [{"steam_appid": 1, "ai_disclosure": "Voices are AI generated."}])
    out = disclosures.classify_disclosures(study, classify=lambda texts, hyps: [hyps[0]] * len(texts))
    saved = pd.read_csv(study.processed_dir / "steam_ai_games.csv")
    assert saved.loc[0, "ai_runtime"] == "live"
    assert list(out["ai_scope"]) == ["most"]


@pytest.mark.parametrize("template", ["study_leaderboard.html", "study_players_line.html"])
def test_templates_render(template):
    jinja2 = pytest.importorskip("jinja2")
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "src/charts/templates"))
    html = env.get_template(template).render(
        title="T", subtitle="S", badge="B", names=["Swing City"], scores=[100.0],
        days=["Dec 14"], series=[{"name": "inZOI", "type": "line", "data": [1]}], theme_json="{}",
    )
    assert "myChart.setOption" in html
    assert json.dumps(["Swing City"]) in html or json.dumps("inZOI") in html
