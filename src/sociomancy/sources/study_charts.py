"""Chart specs for a multi-game study, one JSON file per chart.

`write_chart_specs` reads whatever the study has collected and writes ECharts
specs to `data/processed/{id}/charts/`. `build_charts.py --from <that folder>`
renders them (MP4 by default, PNG with --png), the same spec format as
chart_builder.sh. A chart is only written when its data exists, so a partial
run still gets every chart it can.

Charts, by file name:

- leaderboard_<segment>        reach score, top games in each segment
- reach_mix_<segment>          what each metric adds to those scores
- reddit_games                 Reddit score and posts per game
- reddit_subreddits            posts per subreddit, tagged vs untagged
- hn_games                     Hacker News points per game
- itch_top                     most-rated itch.io games under the study tags
- steam_players                players right now, roster games on Steam
- steam_reviews                review totals and % positive
- steam_players_over_time      daily player peak (needs snapshots on 2+ days)
- steam_ai_top                 most-reviewed Steam games with an AI disclosure
- steam_ai_runtime             live vs pre-generated AI content (after classify)
- steam_ai_modality            art, audio, text, code, 3D (after classify)
- discover_candidates          most-shared links not in the roster yet
- sentiment_by_game            positive/neutral/negative share (after score)
- complaints_mix               complaint categories in negative text (after score)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sociomancy.sources.rank import DEFAULT_WEIGHTS
from sociomancy.studies.config import Study

GREEN, RED, BLUE, AMBER, PURPLE, TEAL, GRAY = (
    "#3DDC84", "#f9445a", "#60a5fa", "#fbbf24", "#c084fc", "#2dd4bf", "#a1a1aa",
)
PALETTE = [GREEN, RED, BLUE, AMBER, PURPLE, TEAL, "#fb923c", "#f472b6"]
SEGMENT_NAMES = {
    "built_with_ai": "Built With AI",
    "runtime_ai": "AI at Runtime",
    "steam_disclosure": "AI Content on Steam",
}
METRIC_NAMES = {
    "steam_peak_players": "Steam peak players",
    "steam_reviews": "Steam reviews",
    "claimed_players": "Claimed players",
    "x_engagement": "X engagement",
    "reddit": "Reddit score",
    "trends": "Google Trends",
    "hn_points": "HN points",
    "itch_ratings": "itch.io ratings",
}
TOP = 12


def _read(study: Study, name: str) -> pd.DataFrame:
    path = study.processed_dir / name
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)


def _short(text, limit: int = 34) -> str:
    text = str(text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def hbar(title, subtitle, badge, labels, values, name, color=GREEN, value_suffix="", filename=""):
    """Horizontal bar, biggest at the top."""
    return {
        "type": "bar",
        "filename": filename,
        "title": title,
        "subtitle": subtitle,
        "badge": badge,
        "option": {
            "grid": {"left": 300, "right": 110, "top": 40, "bottom": 40},
            "xAxis": {"type": "value", "name": name, "splitLine": {"lineStyle": {"color": "#27272a"}}},
            "yAxis": {
                "type": "category",
                "inverse": True,
                "data": [_short(label) for label in labels],
                "axisLabel": {"color": "#ffffff", "fontSize": 15, "fontWeight": 600},
            },
            "series": [
                {
                    "name": name,
                    "type": "bar",
                    "barMaxWidth": 30,
                    "itemStyle": {"color": color, "borderRadius": [0, 6, 6, 0]},
                    "label": {
                        "show": True,
                        "position": "right",
                        "color": "#d4d4d8",
                        "fontSize": 14,
                        "formatter": "{c}" + value_suffix,
                    },
                    "data": [round(float(v), 1) if float(v) % 1 else int(v) for v in values],
                }
            ],
        },
    }


def donut(title, subtitle, badge, items, filename):
    return {
        "type": "pie",
        "filename": filename,
        "title": title,
        "subtitle": subtitle,
        "badge": badge,
        "option": {
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 10, "textStyle": {"color": "#d4d4d8", "fontSize": 14}},
            "series": [
                {
                    "name": title,
                    "type": "pie",
                    "radius": ["42%", "70%"],
                    "itemStyle": {"borderColor": "#09090b", "borderWidth": 3},
                    "label": {"color": "#ffffff", "fontSize": 15, "formatter": "{b}\n{d}%"},
                    "data": [
                        {"name": name, "value": int(value), "itemStyle": {"color": PALETTE[i % len(PALETTE)]}}
                        for i, (name, value) in enumerate(items)
                    ],
                }
            ],
        },
    }


def stacked_hbar(title, subtitle, badge, labels, series, axis_name, filename, percent=False):
    return {
        "type": "bar",
        "filename": filename,
        "title": title,
        "subtitle": subtitle,
        "badge": badge,
        "option": {
            "grid": {"left": 300, "right": 120, "top": 70, "bottom": 50},
            "xAxis": {
                "type": "value",
                "name": axis_name,
                **({"max": 100} if percent else {}),
                "splitLine": {"lineStyle": {"color": "#27272a"}},
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
                "data": [_short(label) for label in labels],
                "axisLabel": {"color": "#ffffff", "fontSize": 15, "fontWeight": 600},
            },
            "series": [
                {
                    "name": name,
                    "type": "bar",
                    "stack": "total",
                    "barMaxWidth": 30,
                    "itemStyle": {"color": color},
                    "data": [round(float(v), 1) for v in values],
                }
                for name, color, values in series
            ],
        },
    }


# ---------------------------------------------------------------- chart builders


def leaderboard_charts(study: Study) -> list[dict]:
    board = _read(study, "leaderboard.csv")
    if board.empty:
        return []
    weights = {**DEFAULT_WEIGHTS, **study.weights}
    specs = []
    for segment, part in board.groupby("segment", sort=True):
        part = part.sort_values("reach_score", ascending=False).head(TOP)
        label = SEGMENT_NAMES.get(segment, str(segment).replace("_", " ").title())
        used = [m for m in str(part["metrics_used"].iloc[0] or "").split(";") if m]
        used_text = ", ".join(METRIC_NAMES.get(m, m) for m in used) or "no metrics yet"
        specs.append(
            hbar(
                f"Most Popular AI Games: {label}",
                f"Reach score 0-100 within the segment, from {used_text}",
                "LEADERBOARD",
                part["name"],
                _num(part["reach_score"]),
                "Reach score",
                filename=f"leaderboard_{segment}",
            )
        )
        if len(used) > 1:
            total = sum(weights.get(m, 0) for m in used) or 1
            series = []
            for index, metric in enumerate(used):
                col = f"{metric}_pct"
                if col not in part.columns:
                    continue
                share = _num(part[col]) * (weights.get(metric, 0) / total) * 100
                series.append((METRIC_NAMES.get(metric, metric), PALETTE[index % len(PALETTE)], share))
            specs.append(
                stacked_hbar(
                    f"Where the Score Comes From: {label}",
                    "Each metric's weighted share of the reach score",
                    "LEADERBOARD",
                    part["name"],
                    series,
                    "Reach score",
                    f"reach_mix_{segment}",
                )
            )
    return specs


def reddit_charts(study: Study) -> list[dict]:
    specs = []
    mentions = _read(study, "reddit_game_mentions.csv")
    if not mentions.empty and _num(mentions["items"]).sum() > 0:
        top = mentions.assign(score=_num(mentions["total_engagement"])).sort_values("score", ascending=False)
        top = top[_num(top["items"]) > 0].head(TOP)
        specs.append(
            hbar(
                "Reddit: Which AI Games Get Talked About",
                f"Total Reddit score of posts and comments naming each game · {study.span_start} to {study.span_end}",
                "REDDIT",
                top["name"],
                top["score"],
                "Reddit score",
                color=RED,
                filename="reddit_games",
            )
        )
    items = _read(study, "reddit_items.csv")
    if not items.empty and "group" in items.columns:
        posts = items[items["kind"] == "post"].copy()
        if not posts.empty:
            tagged = posts["game_id"].fillna("").astype(str) != "" if "game_id" in posts.columns else False
            posts["tagged"] = tagged
            grouped = posts.groupby("group").agg(total=("item_id", "size"), tagged=("tagged", "sum"))
            grouped = grouped.sort_values("total", ascending=False).head(TOP)
            specs.append(
                stacked_hbar(
                    "Reddit: Posts per Subreddit",
                    "Posts collected in the study window, and how many name a roster game",
                    "REDDIT",
                    [f"r/{name}" for name in grouped.index],
                    [
                        ("Names a roster game", GREEN, grouped["tagged"]),
                        ("Other posts", GRAY, grouped["total"] - grouped["tagged"]),
                    ],
                    "Posts",
                    "reddit_subreddits",
                )
            )
    return specs


def hn_charts(study: Study) -> list[dict]:
    mentions = _read(study, "hn_game_mentions.csv")
    if not mentions.empty and _num(mentions["total_engagement"]).sum() > 0:
        top = mentions.assign(score=_num(mentions["total_engagement"])).sort_values("score", ascending=False)
        top = top[top["score"] > 0].head(TOP)
        return [
            hbar(
                "Hacker News: Points per Game",
                "Total points of stories naming or linking each game",
                "HACKER NEWS",
                top["name"],
                top["score"],
                "Points",
                color=AMBER,
                filename="hn_games",
            )
        ]
    stories = _read(study, "hn_items.csv")
    if stories.empty:
        return []
    top = stories.assign(score=_num(stories["engagement"])).sort_values("score", ascending=False).head(TOP)
    return [
        hbar(
            "Hacker News: Top AI Game Stories",
            "Highest-scoring stories for the study's searches",
            "HACKER NEWS",
            top["post_title"],
            top["score"],
            "Points",
            color=AMBER,
            filename="hn_games",
        )
    ]


def itch_charts(study: Study) -> list[dict]:
    itch = _read(study, "itch_games.csv")
    if itch.empty:
        return []
    top = itch.assign(ratings=_num(itch["rating_count"])).sort_values("ratings", ascending=False)
    top = top[top["ratings"] > 0].head(TOP)
    if top.empty:
        return []
    tags = ", ".join(study.itch_tags) or "study tags"
    return [
        hbar(
            "itch.io: Most-Rated AI Games",
            f"Rating count on itch.io, tags: {tags}",
            "ITCH.IO",
            top["title"],
            top["ratings"],
            "Ratings",
            color=PURPLE,
            filename="itch_top",
        )
    ]


def steam_charts(study: Study) -> list[dict]:
    specs = []
    summary = _read(study, "steam_summary.csv")
    if not summary.empty:
        players = summary.assign(p=_num(summary["latest_players"])).sort_values("p", ascending=False)
        players = players[players["p"] > 0].head(TOP)
        if not players.empty:
            specs.append(
                hbar(
                    "Steam: Playing Right Now",
                    f"Players at the last snapshot ({str(summary['last_snapshot'].max())[:10]})",
                    "STEAM",
                    players["name"],
                    players["p"],
                    "Players",
                    color=BLUE,
                    filename="steam_players",
                )
            )
        reviews = summary.assign(r=_num(summary["total_reviews"])).sort_values("r", ascending=False)
        reviews = reviews[reviews["r"] > 0].head(TOP)
        if not reviews.empty:
            labels = [
                f"{name} ({round(float(ratio) * 100)}% +)" if pd.notna(ratio) else str(name)
                for name, ratio in zip(reviews["name"], pd.to_numeric(reviews["positive_ratio"], errors="coerce"))
            ]
            specs.append(
                hbar(
                    "Steam: Total Reviews",
                    "All-time review count, with the share that are positive",
                    "STEAM",
                    labels,
                    reviews["r"],
                    "Reviews",
                    color=TEAL,
                    filename="steam_reviews",
                )
            )

    snaps = _read(study, "steam_snapshots.csv")
    if not snaps.empty:
        snaps["day"] = snaps["taken_at"].astype(str).str[:10]
        snaps["current_players"] = pd.to_numeric(snaps["current_players"], errors="coerce")
        daily = snaps.groupby(["day", "name"])["current_players"].max().unstack("name").sort_index()
        if len(daily) >= 2:
            leaders = daily.max().sort_values(ascending=False).head(6).index
            specs.append(
                {
                    "type": "line",
                    "filename": "steam_players_over_time",
                    "title": "Steam: Players Over Time",
                    "subtitle": "Highest snapshot each day, top games by peak",
                    "badge": "STEAM",
                    "option": {
                        "xAxis": {"type": "category", "data": list(daily.index)},
                        "yAxis": {"type": "value", "name": "Players"},
                        "series": [
                            {
                                "name": str(name),
                                "type": "line",
                                "smooth": True,
                                "showSymbol": False,
                                "lineStyle": {"width": 3},
                                "itemStyle": {"color": PALETTE[i % len(PALETTE)]},
                                "data": [None if pd.isna(v) else int(v) for v in daily[name]],
                            }
                            for i, name in enumerate(leaders)
                        ],
                    },
                }
            )

    ai = _read(study, "steam_ai_games.csv")
    if not ai.empty:
        top = ai.assign(r=_num(ai.get("total_reviews", 0))).sort_values("r", ascending=False)
        top = top[top["r"] > 0].head(TOP)
        if not top.empty:
            specs.append(
                hbar(
                    "Steam: Most-Reviewed Games With an AI Disclosure",
                    f"{len(ai)} games found with an AI Generated Content Disclosure",
                    "STEAM · AI DISCLOSURE",
                    top["title"],
                    top["r"],
                    "Reviews",
                    color=TEAL,
                    filename="steam_ai_top",
                )
            )
        if "ai_runtime" in ai.columns:
            counts = ai["ai_runtime"].fillna("").replace({"live": "Live (while playing)", "pre_generated": "Made ahead of time"})
            counts = counts[counts != ""].value_counts()
            if not counts.empty:
                specs.append(
                    donut(
                        "Steam AI Disclosures: Live or Pre-Made?",
                        f"{int(counts.sum())} disclosures labelled by the local zero-shot model",
                        "STEAM · AI DISCLOSURE",
                        list(counts.items()),
                        "steam_ai_runtime",
                    )
                )
        if "ai_modality" in ai.columns:
            names = {"art": "Art / images", "audio": "Voice / audio", "text": "Text / dialogue", "code": "Code", "3d": "3D / animation"}
            counts = ai["ai_modality"].fillna("").map(lambda v: names.get(v, v))
            counts = counts[counts != ""].value_counts()
            if not counts.empty:
                specs.append(
                    hbar(
                        "Steam AI Disclosures: What AI Made",
                        "Main use of AI in each disclosure",
                        "STEAM · AI DISCLOSURE",
                        list(counts.index),
                        list(counts.values),
                        "Games",
                        color=PURPLE,
                        filename="steam_ai_modality",
                    )
                )
    return specs


def discover_charts(study: Study) -> list[dict]:
    found = _read(study, "discover_candidates.csv")
    if found.empty:
        return []
    top = found.head(TOP)
    return [
        hbar(
            "Not in the Roster Yet: Most-Shared Links",
            "Different places (subreddits, HN, itch tags) that shared each link",
            "DISCOVER",
            top["key"],
            _num(top["places"]),
            "Places",
            color=AMBER,
            filename="discover_candidates",
        )
    ]


def scored_charts(study: Study) -> list[dict]:
    scored = _read(study, "scored_texts.csv")
    if scored.empty or "sentiment" not in scored.columns:
        return []
    specs = []
    names = {game.id: game.name for game in study.games}
    if "game_id" in scored.columns:
        tagged = scored[scored["game_id"].fillna("").astype(str) != ""]
        volume = tagged["game_id"].value_counts().head(10)
        if not volume.empty:
            shares = (
                tagged[tagged["game_id"].isin(volume.index)]
                .groupby("game_id")["sentiment"]
                .value_counts(normalize=True)
                .mul(100)
                .unstack(fill_value=0)
                .reindex(volume.index)
            )
            series = [
                (label, color, shares[label] if label in shares.columns else [0] * len(shares))
                for label, color in (("Positive", GREEN), ("Neutral", GRAY), ("Negative", RED))
            ]
            specs.append(
                stacked_hbar(
                    "How People Feel About Each Game",
                    "Share of posts, comments and reviews by sentiment (local models)",
                    "SENTIMENT",
                    [f"{names.get(g, g)} ({volume[g]})" for g in volume.index],
                    series,
                    "% of texts",
                    "sentiment_by_game",
                    percent=True,
                )
            )
    if "complaint_category" in scored.columns:
        complaints = scored["complaint_category"].fillna("").astype(str)
        complaints = complaints[(complaints != "") & (complaints != "Unclassified")].value_counts()
        if not complaints.empty:
            specs.append(
                donut(
                    "What the Negative Comments Are About",
                    f"{int(complaints.sum())} negative texts labelled by the local zero-shot model",
                    "COMPLAINTS",
                    list(complaints.items()),
                    "complaints_mix",
                )
            )
    return specs


BUILDERS = (leaderboard_charts, reddit_charts, hn_charts, itch_charts, steam_charts, discover_charts, scored_charts)


def build_specs(study: Study) -> list[dict]:
    specs = []
    for builder in BUILDERS:
        specs.extend(builder(study))
    return specs


def write_chart_specs(study: Study) -> Path:
    """Write one spec per chart to data/processed/{id}/charts/, replacing old ones."""
    out_dir = study.processed_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    specs = build_specs(study)
    for spec in specs:
        (out_dir / f"{spec['filename']}.json").write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")
    names = ", ".join(spec["filename"] for spec in specs) or "none"
    print(f"  [saved] {len(specs)} chart specs in {out_dir}: {names}")
    if not specs:
        print("  [warn] No chart data yet. Run collect, rank and score first.")
    return out_dir
