# Sociomancy Study Guide

Sociomancy is split into two modular halves:

1. **Data Prep (`sociomancy.sources` + `sociomancy.nlp`)** — Python classes you import in a study's `prepare.py` (or skip completely if you already have a CSV, Excel, or JSON file).
2. **Chart Builder (`sociomancy.charts`)** — Reads a declarative `study.yaml` or `study.json` file and renders dark-framed **PNG**, **MP4**, and Godot-ready **OGV** (`VideoStreamTheora`) files.

---

## CLI Commands

```bash
# Scaffold a new study under studies/<id>/ (add --json for study.json)
uv run sociomancy new reddit_ai --title "Reddit AI Sentiment"

# Run a study's custom data prep script (studies/<id>/prepare.py)
uv run sociomancy prepare reddit_ai

# Render all charts in a study (accepts study id or path to .yaml/.json)
uv run sociomancy render gta6

# Render just one chart, or override output formats
uv run sociomancy render gta6 --chart complaint_words --formats png,ogv
uv run sociomancy render studies/gta6/study.yaml --formats png
```

Legacy 5-pillar YouTube channel scorecard CLI is still available as:
```bash
uv run sociomancy-channel @donflurgundy
```

---

## Study File Format (`study.yaml` or `study.json`)

```yaml
id: my_study
title: "My Study Title"
output_dir: output
formats: [png, mp4, ogv] # Any combination of png, mp4, ogv
duration: 3.0 # Video length in seconds

datasets:
  trends: data/google_trends.csv
  reddit: data/reddit_scored.csv
  nested_json:
    path: data/stats.json
    key: metrics.by_tier # Dot-path into a JSON object
  spreadsheet:
    path: data/sheet.xlsx
    sheet: "Sheet1"

charts:
  - id: my_line_chart
    type: line # bar, horizontal_bar, stacked_bar, line, area, dual_axis, pie, donut, scatter, radar, wordcloud, echarts
    dataset: trends
    title: "Search Interest"
    subtitle: "Optional subtitle"
    badge: "GOOGLE TRENDS"
    x: date
    y: ["Keyword A", "Keyword B"]
    colors: ["#5cd7c1", "#f9445a"]
```

### Lightweight Built-In Transforms
Any chart entry can optionally include:
- `filter`: pandas query string (e.g. `"sentiment == 'Negative'"`)
- `group_by` + `agg`: `"count"`, `"mean"`, `"sum"`, `"median"`, or `{col: func}`
- `sort_by` + `ascending`: sort rows before plotting
- `top_n` / `limit`: keep top N rows

### Reference Lines (`mark_lines`, line charts)
Dashed vertical or horizontal markers, e.g. a launch day and a 50% line:
```yaml
mark_lines:
  - { x: "0", label: "Launch" }          # x must match an x-axis category, as text
  - { y: 50, label: "Half of peak", color: "#a1a1aa" }
```

### Escape Hatch (`type: echarts` or `echarts_overrides`)
- Use `echarts_overrides: { ... }` on any chart to deep-merge custom Apache ECharts options.
- Use `type: echarts` with an `option: { ... }` dict for completely custom ECharts specs.

### Look and size (`style`)
By default every chart is the report card: a 1600×1200 page, cropped to the dark card with its title, subtitle and badge. A `style:` block changes that for the whole study, or for one chart (a chart's `style` keys win over the study's). Every key is optional:

```yaml
style:
  width: 1920              # page size in px (default 1600 x 1200)
  height: 1080
  frame: false             # false: no card; the chart fills the page, ECharts draws the title
                           #   (and subtitle) centred, no badge, no cropping (exact width x height)
  theme: ../theme/tv.json  # an ECharts theme JSON (relative to the study file); replaces chart-theme.json
  font:
    family: Orbitron       # used everywhere on the page
    file: fonts/Orbitron-Bold.ttf   # loaded before the chart is drawn
  uppercase_title: true    # default: true when frame is false
```

With `frame: false` and a `theme`, the builders' own text sizes, colours, legend position and grid are dropped so the theme decides the look (bar `barMaxWidth` too). Pie and donut charts keep their legend under the ring. The bare-bones-studio TV charts use this: `width: 1920, height: 1080, frame: false`, its cyberpunk theme and Orbitron.

### How videos are captured
For `mp4` / `ogv`, the page runs on a paused clock (`Date`, `performance.now` and `requestAnimationFrame`): the renderer moves it forward exactly 1/fps before each screenshot. The animation is recorded at its real speed however slow the screenshots are, so a 1.4 s bar grow takes 1.4 s of video. `duration` is the clip length; leave it longer than the chart's `animationDuration` so the end holds still. PNG-only renders don't use the clock.

---

## Reusable Data & Local AI Toolkit

```python
from sociomancy.sources import YouTubeSource, RedditSource, GoogleTrendsSource, MetacriticSource
from sociomancy.nlp import NLP

# Sources cache raw responses automatically when cache_dir is set
trends = GoogleTrendsSource(cache_dir="data/raw")
df_trends = trends.interest_over_time(["GTA 6", "GTA VI"], timeframe="today 3-m")

reddit = RedditSource(cache_dir="data/raw")
df_posts = reddit.fetch_posts("gaming", query="GTA 6", limit=50)

yt = YouTubeSource(cache_dir="data/raw")
df_vids = yt.search_videos("GTA 6", max_results=20)
df_comments = yt.fetch_comments(df_vids["video_id"].tolist(), comments_per_video=30)

# Local ONNX models (lazy-loaded, incremental CSV caching by id_col)
nlp = NLP()
df_scored = nlp.enrich(
    df_posts,
    text_col="text",
    id_col="item_id",
    tasks=["toxicity", "emotions", "sentiment"],
    classify_labels={"Bugs": "bugs or crashes", "Price": "pricing or value"},
    classify_col="topic",
    cache_path="data/reddit_scored.csv",
)

# Tone from a model trained on short social posts (better for titles than GoEmotions)
nlp.polarity(["GTA 6 looks incredible"])   # [{polarity: "Positive", polarity_net: 0.93, ...}]

# Stance toward a named target, with every label's probability
nlp.stance(titles, {
    "Positive": "This is excited about or praising GTA 6.",
    "Negative": "This is criticizing or disappointed in GTA 6.",
    "Neutral": "This is neutral news or gameplay of GTA 6.",
})

# Attention drop-off around an event (peak, days to 50% / 25%, retention)
from sociomancy.analysis.dropoff import decay_metrics, biggest_drops, align_to_event
decay_metrics(df_trends, "date", "interest", "2026-11-19")
```

`RedditSource.fetch_posts(..., after="2013-09-17", before="2013-09-24")` goes straight to the Arctic Shift archive, so old date windows work. `YouTubeSource.search_videos` rows now include `description`.
