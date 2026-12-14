"""GTA 5 vs GTA 6: attention drop-off and positive/negative discourse.

Run from the repo root:

    uv run sociomancy prepare gta5_vs_gta6                 # everything
    uv run sociomancy prepare gta5_vs_gta6 --stage trends  # one stage
    uv run sociomancy render gta5_vs_gta6

Stages (in order): trends, youtube, reddit, score, analyze.
Every API response is cached under data/raw/, so re-running is free and a
failed call (Google Trends 429s, quota) can simply be retried. --refresh
ignores the cache.

What it measures
----------------
1. Google Trends, three views:
   - all-time monthly, both games on ONE shared 0-100 scale (absolute comparison)
   - launch-aligned daily, each game scaled to its own launch peak (shape comparison)
   - weekly "hype runway", 3 years before launch, each scaled to its own peak
   From the daily view: peak day, days until interest stays under 50% / 25%
   of peak, and retention at day 7/14/21/30/60/90. From the monthly view:
   the steepest 3-month falls after launch ("cliffs").
2. YouTube discourse: titles + description openers of videos published in
   matching windows around each launch, plus a "now" window. Each video is
   scored by (a) a 3-class sentiment model for tone and (b) zero-shot stance
   *toward the game*, which is the headline number. Videos that name both
   games are kept apart as "versus" videos and scored for which game they favour.
3. YouTube comments on the most-viewed videos per window (tone only).
4. Reddit posts from the same windows via the Arctic Shift archive, which
   reaches back to 2013, so GTA 5's launch can be sampled like GTA 6's.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
RAW_DIR = STUDY_DIR / "data" / "raw"
DATA_DIR = STUDY_DIR / "data"

# ---------------------------------------------------------------------------
# Settings. Edit these to change the study.
# ---------------------------------------------------------------------------

GTA5_RE = re.compile(r"\b(gta|grand\s*theft\s*auto)\s*[-:]?\s*(5|v)\b", re.I)
GTA6_RE = re.compile(r"\b(gta|grand\s*theft\s*auto)\s*[-:]?\s*(6|vi)\b", re.I)


@dataclass(frozen=True)
class Game:
    name: str
    key: str
    launch: date
    trend_terms: tuple[str, ...]
    youtube_query: str
    title_re: re.Pattern
    # (subreddit, search query or None for the whole sub)
    subreddits: tuple[tuple[str, str | None], ...]


GAMES = (
    Game(
        name="GTA 5",
        key="gta5",
        launch=date(2013, 9, 17),
        trend_terms=("GTA 5", "GTA V"),
        youtube_query='GTA 5|"GTA V"|"Grand Theft Auto V"',
        title_re=GTA5_RE,
        subreddits=(("GrandTheftAutoV", None), ("GTA", "GTA V"), ("gaming", "GTA V")),
    ),
    Game(
        name="GTA 6",
        key="gta6",
        launch=date(2026, 11, 19),
        trend_terms=("GTA 6", "GTA VI"),
        youtube_query='GTA 6|"GTA VI"|"Grand Theft Auto VI"',
        title_re=GTA6_RE,
        subreddits=(("GTA6", None), ("GTA", "GTA 6"), ("gaming", "GTA 6")),
    ),
)

# Windows relative to each game's launch day (inclusive day offsets), so both
# games are sampled at the same point in their life. GTA 6 launched on
# 2026-11-19, so day 21 is the furthest point both games share right now.
RELATIVE_WINDOWS = (
    ("hype", "Final 60 days", -60, -1),
    ("launch_week", "Launch week", 0, 6),
    ("weeks_2_3", "Weeks 2-3", 7, 21),
)
# Plus the same calendar window for both: what people say about each game today.
NOW_LABEL = ("now", "Last 30 days")
NOW_DAYS = 30

VIDEOS_PER_ORDER = 100        # per window, per search order (relevance + viewCount)
COMMENT_VIDEOS = 25           # most-viewed on-topic videos per window that get comments
COMMENTS_PER_VIDEO = 100      # one API call per video; later filtered to contemporaneous
COMMENT_LAG_DAYS = 30         # a comment counts as "of its time" if posted <= this after the window
REDDIT_CHUNK_DAYS = 7         # Arctic Shift returns the newest 100; chunking spreads the sample
REDDIT_POSTS_PER_CHUNK = 60

# Which measure the charts and summary lead with. "tone" = twitter-roberta sentiment.
# "stance" (zero-shot toward the game) is still computed but over-labels guides and
# gameplay videos as positive, so it is reported as a secondary column only.
HEADLINE_MEASURE = "tone"
MIN_N = 40                    # windows with fewer items are left out of the charts (still in the long table)
REDDIT_PAUSE_SEC = 2.0        # Arctic Shift refuses fast bursts; pause after each uncached request

TREND_PAUSE_SEC = 20          # Google Trends rate-limits hard; pause before each uncached call
TREND_BACKOFF_SEC = (60, 180) # waits before retrying a 429'd call
TREND_MAX_FAILS = 2           # after this many calls fail outright, skip the rest of this run
MANUAL_DIR = DATA_DIR / "manual"  # browser-downloaded Trends CSVs (see README)

# Zero-shot hypotheses name the game, so the label is the stance *toward that game*,
# not just the mood of the text ("GTA 6 will DESTROY every other game" is praise).
def stance_labels(game: str) -> dict[str, str]:
    return {
        "Positive": f"This is excited about, impressed by, or praising {game}.",
        "Negative": f"This is criticizing, complaining about, or disappointed in {game}.",
        "Neutral": f"This is neutral news, a guide, or plain gameplay of {game}.",
    }


VERSUS_LABELS = {
    "Favors GTA 5": "This says GTA 5 is better than GTA 6.",
    "Favors GTA 6": "This says GTA 6 is better than GTA 5.",
    "Neutral comparison": "This is a neutral comparison of GTA 5 and GTA 6.",
}

SOURCE_LABELS = {
    "yt_title": "YouTube videos",
    "yt_comment": "YouTube comments",
    "reddit_post": "Reddit posts",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def today() -> date:
    return date.today()


@dataclass(frozen=True)
class Window:
    game: Game
    key: str
    label: str
    start: date
    end: date  # inclusive
    order: int

    @property
    def iso_after(self) -> str:
        return f"{self.start.isoformat()}T00:00:00Z"

    @property
    def iso_before(self) -> str:  # YouTube's publishedBefore is exclusive
        return f"{(self.end + timedelta(days=1)).isoformat()}T00:00:00Z"


def windows_for(game: Game, as_of: date) -> list[Window]:
    last = as_of - timedelta(days=1)
    out = []
    for i, (key, label, lo, hi) in enumerate(RELATIVE_WINDOWS):
        start = game.launch + timedelta(days=lo)
        end = min(game.launch + timedelta(days=hi), last)
        if start <= end:
            out.append(Window(game, key, label, start, end, i))
    key, label = NOW_LABEL
    out.append(Window(game, key, label, last - timedelta(days=NOW_DAYS - 1), last, len(RELATIVE_WINDOWS)))
    return out


URL_RE = re.compile(r"https?://\S+|www\.\S+")
JUNK_LINE_RE = re.compile(
    r"(subscribe|follow me|patreon|discord|twitter|instagram|tiktok|merch|sponsor|use code|"
    r"affiliate|business inquir|email|#\w+\s*#\w+|►|▶|➤|^#)",
    re.I,
)


def description_opener(text: str, max_chars: int = 250) -> str:
    """First meaningful lines of a description: no links, hashtags walls, or plugs."""
    keep = []
    for line in str(text or "").splitlines():
        line = URL_RE.sub("", line).strip()
        if len(line) < 12 or JUNK_LINE_RE.search(line):
            continue
        keep.append(line)
        if sum(len(x) for x in keep) >= max_chars:
            break
    return " ".join(keep)[:max_chars]


def relevance(title: str, game: Game) -> str:
    """'solo' = names only this game, 'versus' = names both, 'off' = names neither."""
    is5 = bool(GTA5_RE.search(title or ""))
    is6 = bool(GTA6_RE.search(title or ""))
    mine = is5 if game.key == "gta5" else is6
    if is5 and is6:
        return "versus"
    return "solo" if mine else "off"


_TREND_FAILS = 0


def trends_url(terms, tf: str, gprop: str = "") -> str:
    from urllib.parse import quote

    url = f"https://trends.google.com/trends/explore?date={quote(tf)}&q={quote(','.join(terms))}"
    return url + (f"&gprop={gprop}" if gprop else "")


def read_manual_trends(path: Path, terms) -> pd.DataFrame:
    """Parse a CSV downloaded from trends.google.com (old or new export layout)."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = 0
    for i, line in enumerate(lines):
        first = line.split(",")[0].strip().strip('"').lower()
        if first in {"month", "week", "day", "time", "date"}:
            start = i
            break
    from io import StringIO

    header = lines[start].split(",")[0].strip().strip('"').lower() if lines else ""
    if header in {"country", "region", "subregion", "city", "metro"} or not any(
        lines[i].split(",")[0].strip().strip('"').lower() in {"month", "week", "day", "time", "date"}
        for i in range(min(len(lines), 6))
    ):
        raise ValueError(
            f"{path.name} is not an 'Interest over time' export (first column: {header!r}). "
            "On trends.google.com use the download button on the 'Interest over time' chart. "
            "A country export belongs in data/manual/region_share.csv."
        )
    df = pd.read_csv(StringIO("\n".join(lines[start:])))
    df = df.rename(columns={df.columns[0]: "date"})
    rename = {}
    for col in df.columns[1:]:
        base = re.sub(r"\s*:\s*\(.*\)\s*$", "", str(col)).strip()
        match = next((t for t in terms if t.lower() == base.lower()), base)
        rename[col] = match
    df = df.rename(columns=rename)
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace("<1", "0.5", regex=False), errors="coerce")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def region_share(path: Path, terms) -> pd.DataFrame:
    """Per-country split of searches between the games, from a Trends region export.

    Google gives each country's searches across the compared terms as percentages
    that add to 100, so each game's share is the sum of its two terms.
    """
    from io import StringIO

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, l in enumerate(lines) if l.split(",")[0].strip().strip('"').lower() in {"country", "region"})
    df = pd.read_csv(StringIO("\n".join(lines[start:])))
    df = df.rename(columns={df.columns[0]: "country"})
    df.columns = ["country", *[re.sub(r"\s*:\s*\(.*\)\s*$", "", str(c)).strip() for c in df.columns[1:]]]
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace("%", "", regex=False).str.replace("<1", "0.5", regex=False),
            errors="coerce",
        )
    df = df.dropna(subset=list(df.columns[1:]), how="all").reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)  # Google lists the countries with the most interest first
    for g in GAMES:
        cols = [t for t in g.trend_terms if t in df.columns]
        df[g.key + "_share"] = df[cols].sum(axis=1).round(1)
    out = DATA_DIR / "trends_region_share.csv"
    df.to_csv(out, index=False)
    print(f"  [saved] {out.name} ({len(df)} countries)")
    return df


def trend_call(source, cache_key: str, fn, *, manual: str, terms, tf: str, gprop: str = ""):
    """One Trends request: manual CSV if present, else cache, else the API with backoff."""
    global _TREND_FAILS
    manual_path = MANUAL_DIR / f"{manual}.csv"
    if manual_path.exists():
        print(f"  [manual] {manual_path.name}")
        return read_manual_trends(manual_path, terms)
    path = source._cache_path("iot", cache_key)
    cached = path is not None and path.exists()
    if not cached and _TREND_FAILS >= TREND_MAX_FAILS:
        print(f"  [skip] {manual}: Trends is rate-limiting this run. Retry later, or download it:")
        print(f"         {trends_url(terms, tf, gprop)}  ->  {manual_path}")
        return pd.DataFrame()
    waits = [TREND_PAUSE_SEC, *TREND_BACKOFF_SEC] if not cached else [0]
    for attempt, wait in enumerate(waits):
        if wait:
            print(f"  [wait] {wait}s before a Google Trends request ({manual}, try {attempt + 1}/{len(waits)})")
            time.sleep(wait)
        try:
            return fn()
        except Exception as exc:
            if "429" not in str(exc) or attempt == len(waits) - 1:
                _TREND_FAILS += 1
                print(f"  [warn] {manual} failed ({str(exc)[:80]}). Cached calls are kept; re-run later, or download:")
                print(f"         {trends_url(terms, tf, gprop)}  ->  {manual_path}")
                return pd.DataFrame()
            print("  [429] rate-limited; backing off")
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Stage 1: Google Trends
# ---------------------------------------------------------------------------


def stage_trends(as_of: date, refresh: bool) -> None:
    from sociomancy.analysis.dropoff import align_to_event, biggest_drops, decay_metrics, pct_of_peak
    from sociomancy.sources import GoogleTrendsSource

    print("== Google Trends ==")
    trends = GoogleTrendsSource(cache_dir=RAW_DIR, request_delay=10.0)
    end = as_of - timedelta(days=1)

    # A0. Optional: the 'Interest by region' export for all four terms (manual download).
    region_path = MANUAL_DIR / "region_share.csv"
    if region_path.exists():
        region_share(region_path, terms=[t for g in GAMES for t in g.trend_terms])

    # A. All-time monthly, all four terms in one request = one shared scale.
    terms = [t for g in GAMES for t in g.trend_terms]
    tf = f"2010-01-01 {end.isoformat()}"
    monthly = trend_call(
        trends, f"{'|'.join(terms)}_{tf}__",
        lambda: trends.interest_over_time(terms, timeframe=tf, refresh=refresh),
        manual="alltime", terms=terms, tf=tf,
    )
    if not monthly.empty:
        for g in GAMES:
            cols = [t for t in g.trend_terms if t in monthly.columns]
            monthly[g.name] = monthly[cols].sum(axis=1)
        monthly["month"] = pd.to_datetime(monthly["date"]).dt.strftime("%Y-%m")
        monthly.to_csv(DATA_DIR / "trends_alltime.csv", index=False)
        print(f"  [saved] trends_alltime.csv ({len(monthly)} months)")

    # B. Launch-aligned daily (<= 9 months per request keeps Google on daily data).
    daily_frames = []
    for g in GAMES:
        start = g.launch - timedelta(days=90)
        stop = min(g.launch + timedelta(days=90), end)
        tf = f"{start.isoformat()} {stop.isoformat()}"
        for gprop, label in (("", "web"), ("youtube", "youtube")):
            key = f"{'|'.join(g.trend_terms)}_{tf}_{gprop}_"
            df = trend_call(
                trends, key,
                lambda g=g, tf=tf, gprop=gprop: trends.interest_over_time(
                    list(g.trend_terms), timeframe=tf, gprop=gprop, refresh=refresh
                ),
                manual=f"{g.key}_daily_{label}", terms=g.trend_terms, tf=tf, gprop=gprop,
            )
            if df.empty:
                continue
            cols = [t for t in g.trend_terms if t in df.columns]
            df = df.assign(value=df[cols].sum(axis=1), game=g.name, key=g.key, property=label)
            df = align_to_event(df, "date", g.launch, out_col="days_from_launch")
            # Scale every day against the launch-period peak, not a pre-launch trailer spike.
            peak = df.loc[df["days_from_launch"] >= -7, "value"].max() or df["value"].max()
            df["pct_of_peak"] = (df["value"] / peak * 100).round(1)
            daily_frames.append(df[["date", "days_from_launch", "game", "key", "property", "value", "pct_of_peak"]])

    summary_rows = []
    if daily_frames:
        daily = pd.concat(daily_frames, ignore_index=True)
        daily.to_csv(DATA_DIR / "trends_launch_daily_long.csv", index=False)
        wide = daily.pivot_table(
            index="days_from_launch", columns=["key", "property"], values="pct_of_peak"
        )
        wide.columns = [f"{k}_{p}" for k, p in wide.columns]
        wide = wide.reset_index().sort_values("days_from_launch")
        wide = wide[(wide["days_from_launch"] >= -30) & (wide["days_from_launch"] <= 90)]
        wide.to_csv(DATA_DIR / "trends_launch_daily.csv", index=False)
        print(f"  [saved] trends_launch_daily.csv ({len(wide)} days)")

        for (gname, prop), part in daily.groupby(["game", "property"]):
            game = next(g for g in GAMES if g.name == gname)
            stats = decay_metrics(part, "date", "value", game.launch)
            if stats:
                summary_rows.append({"game": gname, "property": prop, **stats})

    # C. Weekly hype runway: 3 years before launch to 1 year after (weekly under 5 years).
    weekly_frames = []
    for g in GAMES:
        start = g.launch - timedelta(weeks=156)
        stop = min(g.launch + timedelta(weeks=52), end)
        tf = f"{start.isoformat()} {stop.isoformat()}"
        key = f"{'|'.join(g.trend_terms)}_{tf}__"
        df = trend_call(
            trends, key,
            lambda g=g, tf=tf: trends.interest_over_time(list(g.trend_terms), timeframe=tf, refresh=refresh),
            manual=f"{g.key}_weekly", terms=g.trend_terms, tf=tf,
        )
        if df.empty:
            continue
        cols = [t for t in g.trend_terms if t in df.columns]
        df = df.assign(value=df[cols].sum(axis=1))
        df = align_to_event(df, "date", g.launch, unit="W", out_col="weeks_from_launch")
        df = df.groupby("weeks_from_launch", as_index=False)["value"].max()
        df[g.key] = pct_of_peak(df["value"])
        weekly_frames.append(df[["weeks_from_launch", g.key]])
    if weekly_frames:
        weekly = weekly_frames[0]
        for extra in weekly_frames[1:]:
            weekly = weekly.merge(extra, on="weeks_from_launch", how="outer")
        weekly = weekly.sort_values("weeks_from_launch")
        weekly.to_csv(DATA_DIR / "trends_runway_weekly.csv", index=False)
        print(f"  [saved] trends_runway_weekly.csv ({len(weekly)} weeks)")

    # Drop-off summary + retention table + monthly cliffs.
    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(DATA_DIR / "dropoff_summary.csv", index=False)
        print(f"  [saved] dropoff_summary.csv")
        web = summary[summary["property"] == "web"].set_index("game")
        horizons = [c for c in summary.columns if c.startswith("retention_d")]
        rows = []
        for col in horizons:
            row = {"horizon": f"Day {col.removeprefix('retention_d')}"}
            for g in GAMES:
                row[g.key] = web.at[g.name, col] if g.name in web.index else None
            rows.append(row)
        pd.DataFrame(rows).to_csv(DATA_DIR / "retention.csv", index=False)

    if not monthly.empty:
        cliffs = []
        for g in GAMES:
            # Under ~6 months of post-launch data there is no post-launch quarter to compare,
            # so look at the pre-launch hype cycle (dips between trailers and delays) instead.
            if (end - g.launch).days > 180:
                after, phase = g.launch, "after launch"
            else:
                after, phase = g.launch - timedelta(days=3 * 365), "before launch"
            drops = biggest_drops(monthly, "date", g.name, window=3, top_n=3, after=after)
            for _, row in drops.iterrows():
                cliffs.append({"game": g.name, "phase": phase, **row.to_dict()})
        pd.DataFrame(
            cliffs, columns=["game", "phase", "drop_starts", "before_mean", "after_mean", "change_pct"]
        ).to_csv(DATA_DIR / "monthly_cliffs.csv", index=False)
        print("  [saved] monthly_cliffs.csv")


# ---------------------------------------------------------------------------
# Stage 2: YouTube videos + comments
# ---------------------------------------------------------------------------


def stage_youtube(as_of: date, refresh: bool, skip_comments: bool) -> None:
    from sociomancy.sources import YouTubeSource

    print("== YouTube ==")
    yt = YouTubeSource(cache_dir=RAW_DIR)
    frames = []
    for g in GAMES:
        for w in windows_for(g, as_of):
            for order in ("relevance", "viewCount"):
                print(f"  [youtube] {g.name} · {w.label} · {order}")
                try:
                    df = yt.search_videos(
                        g.youtube_query,
                        published_after=w.iso_after,
                        published_before=w.iso_before,
                        order=order,
                        max_results=VIDEOS_PER_ORDER,
                        refresh=refresh,
                    )
                except Exception as exc:
                    print(f"  [warn] YouTube search failed ({exc}); continuing.")
                    continue
                if df.empty:
                    continue
                frames.append(
                    df.assign(game=g.name, window=w.key, window_label=w.label, window_order=w.order, found_by=order)
                )
    if not frames:
        print("  [warn] No YouTube videos collected.")
        return
    videos = pd.concat(frames, ignore_index=True)
    videos["found_by"] = videos.groupby(["game", "window", "video_id"])["found_by"].transform(
        lambda s: "+".join(sorted(set(s)))
    )
    videos = videos.drop_duplicates(subset=["game", "window", "video_id"]).copy()
    if "description" not in videos.columns:
        videos["description"] = ""
    games = {g.name: g for g in GAMES}
    videos["relevance"] = [relevance(t, games[n]) for t, n in zip(videos["title"], videos["game"])]
    videos["description_opener"] = videos["description"].fillna("").map(description_opener)
    videos["text"] = (videos["title"].fillna("") + ". " + videos["description_opener"]).str.strip(". ")
    videos["item_id"] = "yt_video:" + videos["video_id"]
    videos.to_csv(DATA_DIR / "youtube_videos.csv", index=False)
    counts = videos.groupby(["game", "window", "relevance"]).size().unstack(fill_value=0)
    print(f"  [saved] youtube_videos.csv ({len(videos)} rows)\n{counts}")

    if skip_comments:
        return
    comment_frames = []
    for g in GAMES:
        for w in windows_for(g, as_of):
            pool = videos[(videos["game"] == g.name) & (videos["window"] == w.key) & (videos["relevance"] == "solo")]
            ids = pool.sort_values("view_count", ascending=False)["video_id"].head(COMMENT_VIDEOS).tolist()
            if not ids:
                continue
            print(f"  [youtube] comments · {g.name} · {w.label} · {len(ids)} videos")
            try:
                cdf = yt.fetch_comments(ids, comments_per_video=COMMENTS_PER_VIDEO, refresh=refresh)
            except Exception as exc:
                print(f"  [warn] comment fetch failed ({exc}); continuing.")
                continue
            if cdf.empty:
                continue
            lag = (pd.to_datetime(cdf["day"], errors="coerce") - pd.Timestamp(w.end)).dt.days
            comment_frames.append(
                cdf.assign(
                    game=g.name, window=w.key, window_label=w.label, window_order=w.order,
                    lag_days=lag, contemporaneous=lag <= COMMENT_LAG_DAYS,
                )
            )
    if comment_frames:
        comments = pd.concat(comment_frames, ignore_index=True).drop_duplicates(subset=["item_id", "game", "window"])
        comments.to_csv(DATA_DIR / "youtube_comments.csv", index=False)
        share = comments.groupby(["game", "window"])["contemporaneous"].mean().round(2)
        print(f"  [saved] youtube_comments.csv ({len(comments)} comments). Share posted at the time:\n{share}")


# ---------------------------------------------------------------------------
# Stage 3: Reddit (Arctic Shift archive, dated windows)
# ---------------------------------------------------------------------------


def stage_reddit(as_of: date, refresh: bool) -> None:
    from sociomancy.sources import RedditSource

    print("== Reddit ==")
    reddit = RedditSource(cache_dir=RAW_DIR)
    frames = []
    failed = 0
    for g in GAMES:
        for w in windows_for(g, as_of):
            for sub, query in g.subreddits:
                chunk_start = w.start
                got = 0
                while chunk_start <= w.end:
                    chunk_end = min(chunk_start + timedelta(days=REDDIT_CHUNK_DAYS - 1), w.end)
                    key = (
                        f"{sub}_{query or 'all'}_top_month_{REDDIT_POSTS_PER_CHUNK}_"
                        f"{chunk_start.isoformat()}_{(chunk_end + timedelta(days=1)).isoformat()}"
                    )
                    cache_path = reddit._cache_path("posts", key)
                    was_cached = cache_path is not None and cache_path.exists()
                    try:
                        df = reddit.fetch_posts(
                            sub, query=query, limit=REDDIT_POSTS_PER_CHUNK,
                            after=chunk_start.isoformat(),
                            before=(chunk_end + timedelta(days=1)).isoformat(),
                            refresh=refresh,
                        )
                    except Exception as exc:
                        failed += 1
                        print(f"  [warn] r/{sub} {chunk_start}: {str(exc)[:100]}")
                        df = pd.DataFrame()
                    if not was_cached:
                        time.sleep(REDDIT_PAUSE_SEC)
                    if not df.empty:
                        got += len(df)
                        frames.append(df.assign(
                            game=g.name, window=w.key, window_label=w.label, window_order=w.order,
                            dedicated_sub=query is None,
                        ))
                    chunk_start = chunk_end + timedelta(days=1)
                print(f"  [reddit] {g.name} · {w.label} · r/{sub}: {got} posts")
    if failed:
        print(f"  [warn] {failed} Reddit requests failed. Run --stage reddit again; saved chunks are skipped.")
    if not frames:
        print("  [warn] No Reddit posts collected.")
        return
    posts = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["item_id", "game", "window"])
    games = {g.name: g for g in GAMES}
    rel = [relevance(t, games[n]) for t, n in zip(posts["title"], posts["game"])]
    # In a game's own subreddit every post is about that game unless it names the other one.
    posts["relevance"] = [
        "versus" if r == "versus" else ("solo" if (r == "solo" or ded) else "off")
        for r, ded in zip(rel, posts["dedicated_sub"])
    ]
    posts["text"] = posts["text"].fillna("").str.slice(0, 600)
    posts.to_csv(DATA_DIR / "reddit_posts.csv", index=False)
    counts = posts.groupby(["game", "window", "relevance"]).size().unstack(fill_value=0)
    print(f"  [saved] reddit_posts.csv ({len(posts)} posts)\n{counts}")


# ---------------------------------------------------------------------------
# Stage 4: local model scoring (cached per item_id)
# ---------------------------------------------------------------------------


def _score(nlp, df: pd.DataFrame, cache: Path, *, stance: bool, versus: bool = False) -> pd.DataFrame:
    if df.empty:
        return df
    work = df.copy()
    work["item_id"] = work["item_id"].astype(str)
    done = pd.DataFrame()
    if cache.exists():
        done = pd.read_csv(cache)
        done["item_id"] = done["item_id"].astype(str)
        score_cols = [c for c in done.columns if c.startswith(("polarity", "stance"))]
        done = done[["item_id", *score_cols]].drop_duplicates("item_id", keep="last")
        work = work.merge(done, on="item_id", how="left")

    if "polarity" not in work.columns:
        work["polarity"] = None
    todo = work["polarity"].isna()
    if todo.any():
        print(f"  [score] tone: {int(todo.sum())} texts")
        rows = nlp.polarity(work.loc[todo, "text"].fillna("").tolist())
        for col in rows[0]:
            work.loc[todo, col] = [r[col] for r in rows]

    if stance:
        if "stance" not in work.columns:
            work["stance"] = None
        for game, part in work[work["stance"].isna()].groupby("game"):
            labels = VERSUS_LABELS if versus else stance_labels(game)
            print(f"  [score] stance toward {game if not versus else 'GTA 5 vs 6'}: {len(part)} texts")
            rows = nlp.stance(part["text"].fillna("").tolist(), labels)
            for col in rows[0]:
                work.loc[part.index, col] = [r[col] for r in rows]

    work.to_csv(cache, index=False)
    return work


def stage_score(skip_stance: bool) -> None:
    from sociomancy.nlp import NLP

    print("== Local model scoring ==")
    nlp = NLP(cache_dir=REPO_ROOT / "models" / "onnx_cache")

    vids_path = DATA_DIR / "youtube_videos.csv"
    if vids_path.exists():
        vids = pd.read_csv(vids_path)
        solo = vids[vids["relevance"] == "solo"]
        _score(nlp, solo, DATA_DIR / "scored_youtube_videos.csv", stance=not skip_stance)
        vs = vids[vids["relevance"] == "versus"].drop_duplicates("video_id")
        _score(nlp, vs, DATA_DIR / "scored_versus_videos.csv", stance=not skip_stance, versus=True)

    com_path = DATA_DIR / "youtube_comments.csv"
    if com_path.exists():
        com = pd.read_csv(com_path)
        _score(nlp, com, DATA_DIR / "scored_youtube_comments.csv", stance=False)

    red_path = DATA_DIR / "reddit_posts.csv"
    if red_path.exists():
        red = pd.read_csv(red_path)
        _score(nlp, red[red["relevance"] == "solo"], DATA_DIR / "scored_reddit_posts.csv", stance=not skip_stance)


# ---------------------------------------------------------------------------
# Stage 5: aggregate into chart tables + a written summary
# ---------------------------------------------------------------------------


def _margin(pos: float, neg: float, n: int) -> float:
    """90% margin of error (percentage points) on net = %pos - %neg."""
    if n <= 0:
        return float("nan")
    p, q = pos / 100, neg / 100
    var = (p + q - (p - q) ** 2) / n
    return round(1.645 * math.sqrt(max(var, 0)) * 100, 1)


def _shares(part: pd.DataFrame, label_col: str, weight: pd.Series | None = None) -> dict:
    labels = part[label_col].fillna("Unclassified")
    w = weight if weight is not None else pd.Series(1.0, index=part.index)
    total = float(w.sum()) or 1.0
    out = {}
    for name in ("Positive", "Neutral", "Negative"):
        out[name.lower()] = round(float(w[labels == name].sum()) / total * 100, 1)
    out["net"] = round(out["positive"] - out["negative"], 1)
    return out


def stage_analyze() -> None:
    print("== Analysis ==")
    rows = []
    sources = (
        ("yt_title", DATA_DIR / "scored_youtube_videos.csv"),
        ("yt_comment", DATA_DIR / "scored_youtube_comments.csv"),
        ("reddit_post", DATA_DIR / "scored_reddit_posts.csv"),
    )
    for source, path in sources:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if source == "yt_comment" and "contemporaneous" in df.columns:
            df = df[df["contemporaneous"].astype(str).str.lower() == "true"]
        for (game, window), part in df.groupby(["game", "window"]):
            base = {
                "source": source,
                "source_label": SOURCE_LABELS[source],
                "game": game,
                "window": window,
                "window_label": part["window_label"].iloc[0],
                "window_order": int(part["window_order"].iloc[0]),
                "n": len(part),
            }
            measures = [("tone", "polarity")]
            if "stance" in part.columns and part["stance"].notna().any():
                measures.insert(0, ("stance", "stance"))
            for measure, col in measures:
                s = _shares(part, col)
                row = {**base, "measure": measure, **{f"{k}_pct": v for k, v in s.items()}}
                row["net_margin"] = _margin(s["positive"], s["negative"], len(part))
                if source == "yt_title":
                    vw = _shares(part, col, weight=part["view_count"].clip(lower=0).astype(float))
                    row.update({f"{k}_pct_views": v for k, v in vw.items()})
                if measure == "stance" and "polarity" in part.columns:
                    agree = part["stance"] == part["polarity"]
                    row["tone_stance_agreement_pct"] = round(float(agree.mean()) * 100, 1)
                rows.append(row)
    if not rows:
        print("  [warn] Nothing scored yet. Run --stage score first.")
        return

    long = pd.DataFrame(rows).sort_values(["source", "measure", "game", "window_order"])
    long["label"] = long["game"] + " · " + long["window_label"]
    long.to_csv(DATA_DIR / "sentiment_by_window.csv", index=False)
    print(f"  [saved] sentiment_by_window.csv ({len(long)} rows)")

    # Headline measure per source (HEADLINE_MEASURE where present, the other otherwise),
    # leaving out windows too small to say anything.
    rank = {HEADLINE_MEASURE: 0}
    head = long.sort_values("measure", key=lambda s: s.map(lambda m: rank.get(m, 1)))
    head = head.drop_duplicates(["source", "game", "window"]).copy()
    small = head[head["n"] < MIN_N]
    for _, r in small.iterrows():
        print(f"  [skip] {r['source_label']} · {r['game']} · {r['window_label']}: n={r['n']} < {MIN_N}")
    head = head[head["n"] >= MIN_N]
    head.to_csv(DATA_DIR / "sentiment_headline.csv", index=False)

    # Wide net-sentiment table for line charts: one row per window, one column per game x source.
    wide = head.pivot_table(index=["window_order", "window_label"], columns=["source", "game"], values="net_pct")
    wide.columns = [f"{src}_{g.replace(' ', '').lower()}" for src, g in wide.columns]
    wide = wide.reset_index().sort_values("window_order")
    wide.to_csv(DATA_DIR / "net_by_window.csv", index=False)

    vs_path = DATA_DIR / "scored_versus_videos.csv"
    if vs_path.exists():
        vs = pd.read_csv(vs_path)
        if "stance" in vs.columns:
            order = list(VERSUS_LABELS)  # fixed order so chart colours stay put
            counts = vs["stance"].value_counts().reindex(order, fill_value=0)
            counts = counts.rename_axis("stance").reset_index(name="count")
            counts.to_csv(DATA_DIR / "versus_stance.csv", index=False)

    write_summary(long, head)


def write_summary(long: pd.DataFrame, head: pd.DataFrame) -> None:
    lines = ["# GTA 5 vs GTA 6: summary", ""]
    path = DATA_DIR / "dropoff_summary.csv"
    if path.exists():
        drop = pd.read_csv(path)
        lines += ["## Search interest drop-off (Google Trends, each game vs. its own launch peak)", ""]
        for _, r in drop[drop["property"] == "web"].iterrows():
            def fmt(key):
                v = r.get(key)
                if pd.isna(v):
                    return f"not yet (data runs to day {int(r['days_observed_after_event'])})"
                flag = " (provisional)" if bool(r.get(f"{key}_provisional")) else ""
                return f"day {int(v)}{flag}"
            lines.append(
                f"- **{r['game']}**: peaked {r['peak_date']} (day {int(r['peak_days_from_event'])}); "
                f"under 50% of peak from {fmt('days_to_50pct')}, under 25% from {fmt('days_to_25pct')}. "
                f"Day-7 retention {r.get('retention_d7')}%, day-21 {r.get('retention_d21')}%."
            )
        lines.append("")
    path = DATA_DIR / "trends_region_share.csv"
    if path.exists():
        reg = pd.read_csv(path)
        if not reg.empty:
            gta5_wins = int((reg["gta5_share"] > reg["gta6_share"]).sum())
            top = reg.loc[reg["gta6_share"].idxmax()]
            lines += [
                "## Share of searches by country (2010 to now, all four terms)",
                "",
                f"- GTA 5 terms take a median {reg['gta5_share'].median():.0f}% of searches, GTA 6 terms "
                f"{reg['gta6_share'].median():.0f}%, across {len(reg)} countries.",
                f"- GTA 5 leads in {gta5_wins} of {len(reg)} countries. GTA 6's highest share: "
                f"{top['country']} ({top['gta6_share']:.0f}%).",
                "",
            ]
    path = DATA_DIR / "monthly_cliffs.csv"
    if path.exists():
        cliffs = pd.read_csv(path)
        lines += ["## Steepest 3-month falls (all-time monthly series)", ""]
        for _, r in cliffs.iterrows():
            lines.append(
                f"- {r['game']} ({r['phase']}): the 3 months from {r['drop_starts']} averaged "
                f"{r['change_pct']}% vs. the 3 months before"
            )
        lines.append("")

    lines += [
        f"## Discourse ({HEADLINE_MEASURE}; share of items; net = positive minus negative; n < {MIN_N} left out)",
        "",
    ]
    for _, r in head.sort_values(["source", "window_order", "game"]).iterrows():
        extra = ""
        if pd.notna(r.get("net_pct_views")):
            extra = f"; view-weighted net {r['net_pct_views']:+.1f}"
        lines.append(
            f"- {r['source_label']} · {r['game']} · {r['window_label']} ({r['measure']}, n={r['n']}): "
            f"{r['positive_pct']}% pos / {r['neutral_pct']}% neu / {r['negative_pct']}% neg, "
            f"net {r['net_pct']:+.1f} ± {r['net_margin']}{extra}"
        )
    path = DATA_DIR / "versus_stance.csv"
    if path.exists():
        vs = pd.read_csv(path)
        total = int(vs["count"].sum()) or 1
        parts = ", ".join(f"{r['stance']} {round(r['count'] / total * 100)}%" for _, r in vs.iterrows())
        lines += ["", f"## Videos naming both games (n={total})", "", f"- {parts}"]
    lines += [
        "",
        "Caveats: YouTube search returns surviving videos only (deleted 2013 videos are missing), "
        "and its ranking is not a random sample. Treat differences inside the ± margin as noise. "
        "GTA 5 launch-era YouTube comments are thin: top comments on 2013 videos are mostly recent, "
        "and only comments posted at the time count. Trends daily values are each game's own 0-100 scale.",
    ]
    out = DATA_DIR / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [saved] {out}")
    print("\n".join(lines))


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["all", "trends", "youtube", "reddit", "score", "analyze"], default="all")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached API responses")
    parser.add_argument("--skip-comments", action="store_true", help="Videos only, no YouTube comments")
    parser.add_argument("--skip-stance", action="store_true", help="Tone model only (much faster)")
    parser.add_argument("--as-of", default=None, help="Pretend today is YYYY-MM-DD (default: today)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    as_of = date.fromisoformat(args.as_of) if args.as_of else today()
    stages = ["trends", "youtube", "reddit", "score", "analyze"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "trends":
            stage_trends(as_of, args.refresh)
        elif stage == "youtube":
            stage_youtube(as_of, args.refresh, args.skip_comments)
        elif stage == "reddit":
            stage_reddit(as_of, args.refresh)
        elif stage == "score":
            stage_score(args.skip_stance)
        elif stage == "analyze":
            stage_analyze()


if __name__ == "__main__":
    main()
