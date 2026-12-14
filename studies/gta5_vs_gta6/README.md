# GTA 5 vs GTA 6

How fast did search interest fall after each launch, and is the talk around each game mostly positive or negative?

```bash
uv run sociomancy prepare gta5_vs_gta6        # all stages (trends, youtube, reddit, score, analyze)
uv run sociomancy render gta5_vs_gta6         # PNG + MP4 + OGV into output/
cat studies/gta5_vs_gta6/data/summary.md      # the answers in words
```

One stage at a time: `--stage trends|youtube|reddit|score|analyze`. Other flags: `--skip-comments`, `--skip-stance` (much faster; tone model only), `--refresh` (ignore the cache), `--as-of YYYY-MM-DD`.

Every API response is cached in `data/raw/`. If Google Trends returns 429, wait a while and run `--stage trends` again; finished calls are not repeated.

## When Google Trends rate-limits you (429)

Each Trends call waits 20s, then retries after 60s and 180s on a 429. After two calls fail outright, the rest are skipped for that run. Every success is cached, so running `--stage trends` again later only fetches what is missing.

If it keeps failing, download the CSVs in a browser instead. For each missing piece, the run prints a trends.google.com link and a file name. Open the link, click **Download (CSV)**, and save the file as that name in `data/manual/`:

| File | What it is |
| --- | --- |
| `alltime.csv` | all four terms, 2010 to now (monthly) |
| `gta5_daily_web.csv`, `gta6_daily_web.csv` | 90 days either side of launch |
| `gta5_daily_youtube.csv`, `gta6_daily_youtube.csv` | the same, YouTube search |
| `gta5_weekly.csv`, `gta6_weekly.csv` | 3 years before launch to 1 year after |

A file in `data/manual/` always wins over the API and the cache. Both the old and new Trends export layouts are read.

## Launch dates and windows

GTA 5 launched 2013-09-17. GTA 6 launched 2026-11-19 (PS5 / Xbox Series X|S). Discourse is sampled at the **same point in each launch**:

| Window | Days from launch |
| --- | --- |
| Final 60 days | -60 to -1 |
| Launch week | 0 to 6 |
| Weeks 2-3 | 7 to 21 |
| Last 30 days | the same calendar month for both games |

Day 21 is as far as GTA 6 has got, so later windows would have nothing to compare. Add more to `RELATIVE_WINDOWS` in `prepare.py` as GTA 6 ages.

## Method

**Attention (Google Trends).** Each game is the sum of its two search terms (`GTA 5` + `GTA V`, `GTA 6` + `GTA VI`).
- *All-time monthly*: all four terms in one request, so both games share one 0-100 scale.
- *Launch-aligned daily*: day -90 to +90, each game as % of its own launch peak (web and YouTube search).
- *Hype runway*: weekly, 3 years before launch.

"Drop-off" = the first day the 3-day smoothed curve stays under 50% (and 25%) of the launch peak for 7 days in a row. Retention = the share of the peak still there on day 7, 14, 21, 30, 60 and 90. Monthly "cliffs" are the steepest 3-month falls. For GTA 6 these are pre-launch dips (between trailers and delays) until it has 6 months of post-launch data.

**Discourse.**
- *YouTube videos*: about 100 videos by relevance and 100 by view count per window. Text = title plus the first real lines of the description (links, hashtags and plugs are removed). A video counts for a game only if its title names that game. Titles that name both games are "versus" videos and are scored separately for which game they favour.
- *Stance* (headline): `facebook/bart-large-mnli` zero-shot, with hypotheses that name the game ("This is criticizing ... GTA 6"). This measures the view of the game, not the mood of the text.
- *Tone* (cross-check): `cardiffnlp/twitter-roberta-base-sentiment-latest`. `tone_stance_agreement_pct` shows how often the two models agree.
- *View-weighted* shares show what viewers actually saw.
- *YouTube comments*: top comments on the 25 most-viewed videos per window. Only comments posted within 30 days of the window count, so people commenting on a 2013 GTA 5 trailer in 2026 don't skew the launch numbers.
- *Reddit*: posts from the game's own subreddit plus r/GTA and r/gaming, through the Arctic Shift archive (it goes back to 2013). Sampled in 7-day chunks.

Each share has a ± 90% margin on net sentiment (positive minus negative). Differences inside the margin are noise.

## Caveats

- YouTube only returns videos that still exist. Deleted 2013 videos are missing, and search ranking is not a random sample.
- Trends daily values are relative to each game's own peak. Use the monthly chart to compare absolute sizes.
- 2013 and 2026 audiences and platforms differ (Shorts didn't exist; Reddit was smaller). Compare the shape and direction, not exact levels.
- The models are local and free, but stance on ~2,000 texts takes roughly 10-30 minutes on a CPU. `--skip-stance` takes seconds.

## API cost

About 3,500 of YouTube's 10,000 free daily quota units (16 searches × 2 pages, plus about 200 comment calls). Reddit (Arctic Shift) and Google Trends need no key.
