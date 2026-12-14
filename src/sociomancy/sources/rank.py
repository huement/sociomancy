"""Join every source per roster game and score reach inside each segment.

Inputs, all optional, from the study's processed folder:

| metric             | file                       | value                                 |
| ------------------ | -------------------------- | ------------------------------------- |
| steam_peak_players | steam_summary.csv          | highest player count seen in snapshots |
| steam_reviews      | steam_summary.csv          | latest total review count             |
| claimed_players    | the roster (`claims`)      | creator-reported players              |
| reddit             | reddit_game_mentions.csv   | total Reddit score of rows naming it  |
| hn_points          | hn_game_mentions.csv       | total Hacker News points              |
| itch_ratings       | itch_games.csv             | rating count on its itch.io page      |
| trends             | google_trends.csv          | mean interest for a keyword that is one of its names |

Within a segment, each metric that at least one game has becomes a
percentile rank (0 to 1; a game without the metric gets 0). The reach score
is the weighted mean of those percentiles times 100, with the weights
rescaled to the metrics that segment actually has. Weights come from the
study's `weights` block, falling back to DEFAULT_WEIGHTS.

Writes `leaderboard.csv`, one row per game, ranked within segment.
"""

from __future__ import annotations

import pandas as pd

from sociomancy.studies.config import Study

DEFAULT_WEIGHTS = {
    "steam_peak_players": 0.30,
    "steam_reviews": 0.25,
    "claimed_players": 0.20,
    "x_engagement": 0.20,
    "reddit": 0.15,
    "trends": 0.10,
    "hn_points": 0.10,
    "itch_ratings": 0.10,
}
METRICS = tuple(DEFAULT_WEIGHTS)


def _read(study: Study, name: str) -> pd.DataFrame:
    path = study.processed_dir / name
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _by_game(frame: pd.DataFrame, column: str, how: str = "first") -> dict[str, float]:
    if frame.empty or column not in frame.columns or "game_id" not in frame.columns:
        return {}
    values = pd.to_numeric(frame[column], errors="coerce")
    grouped = values.groupby(frame["game_id"].fillna("").astype(str))
    series = getattr(grouped, how)()
    return {key: float(value) for key, value in series.items() if key and pd.notna(value)}


def _trends(study: Study) -> dict[str, float]:
    frame = _read(study, "google_trends.csv")
    if frame.empty:
        return {}
    columns = {col.lower(): col for col in frame.columns}
    out = {}
    for game in study.games:
        for term in game.match_terms:
            col = columns.get(term.lower())
            if col is not None:
                mean = pd.to_numeric(frame[col], errors="coerce").mean()
                if pd.notna(mean):
                    out[game.id] = float(mean)
                    break
    return out


def collect_metrics(study: Study) -> pd.DataFrame:
    steam = _read(study, "steam_summary.csv")
    itch = _read(study, "itch_games.csv")
    sources = {
        "steam_peak_players": _by_game(steam, "peak_players"),
        "steam_reviews": _by_game(steam, "total_reviews"),
        "reddit": _by_game(_read(study, "reddit_game_mentions.csv"), "total_engagement"),
        "hn_points": _by_game(_read(study, "hn_game_mentions.csv"), "total_engagement"),
        "itch_ratings": _by_game(itch, "rating_count", how="max"),
        "trends": _trends(study),
        "x_engagement": _by_game(_read(study, "x_game_mentions.csv"), "total_engagement"),
    }
    rows = []
    for game in study.games:
        claims = {claim.metric: claim for claim in game.claims}
        row = {
            "game_id": game.id,
            "name": game.name,
            "segment": game.segment or "unassigned",
            "claimed_players": claims["players"].value if "players" in claims else None,
            "claimed_players_source": claims["players"].source if "players" in claims else "",
        }
        for metric, values in sources.items():
            row[metric] = values.get(game.id)
        rows.append(row)
    return pd.DataFrame(rows)


def score_segment(part: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    part = part.copy()
    used = [
        metric
        for metric in METRICS
        if metric in part.columns
        and weights.get(metric, 0) > 0
        and (pd.to_numeric(part[metric], errors="coerce").fillna(0) > 0).any()
    ]
    if not used:
        part["reach_score"] = 0.0
        part["metrics_used"] = ""
        return part
    total = sum(weights[metric] for metric in used)
    score = pd.Series(0.0, index=part.index)
    for metric in used:
        values = pd.to_numeric(part[metric], errors="coerce").fillna(0)
        pct = values.rank(pct=True, method="max")
        pct[values <= 0] = 0.0
        part[f"{metric}_pct"] = pct.round(3)
        score += pct * (weights[metric] / total)
    part["reach_score"] = (score * 100).round(1)
    part["metrics_used"] = ";".join(used)
    return part


def rank_games(study: Study, weights: dict[str, float] | None = None) -> pd.DataFrame:
    if not study.games:
        print("  [skip] The study has no games roster to rank.")
        return pd.DataFrame()
    merged = {**DEFAULT_WEIGHTS, **(weights or study.weights)}
    metrics = collect_metrics(study)
    parts = [score_segment(part, merged) for _, part in metrics.groupby("segment", sort=True)]
    board = pd.concat(parts, ignore_index=True)
    board = board.sort_values(["segment", "reach_score"], ascending=[True, False])
    board.insert(0, "rank", board.groupby("segment").cumcount() + 1)
    study.ensure_dirs()
    out = study.processed_dir / "leaderboard.csv"
    board.to_csv(out, index=False)
    print(f"  [saved] {out}")
    for segment, part in board.groupby("segment", sort=True):
        print(f"  {segment} (metrics: {part['metrics_used'].iloc[0] or 'none yet'})")
        for row in part.head(10).itertuples():
            print(f"    {row.rank:>2}. {row.name:<36} {row.reach_score:>5}")
    return board
