"""Unified CLI for Sociomancy studies.

Commands:
    sociomancy new <study_id>              Scaffold a new study folder (study.yaml + prepare.py)
    sociomancy prepare <study>             Run a study's prepare.py script
    sociomancy render <study>              Render charts from a study YAML/JSON file
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from sociomancy.charts.engine import render_study

STUDIES_ROOT = Path("studies")

STARTER_STUDY_YAML = """id: {study_id}
title: "{title}"
output_dir: output
formats: [png, mp4, ogv] # Godot uses .ogv (VideoStreamTheora)

datasets:
  trends: data/trends.csv
  reddit: data/reddit_scored.csv
  # summary:
  #   path: data/summary.json
  #   key: metrics

charts:
  - id: trends_over_time
    type: line
    dataset: trends
    title: "{title} — Search Interest"
    subtitle: "Google Web Search (0-100 scale)"
    badge: "GOOGLE TRENDS"
    x: date
    y: ["{title}"]
    colors: ["#5cd7c1"]

  - id: reddit_wordcloud
    type: wordcloud
    dataset: reddit
    title: "Most Frequent Words on Reddit"
    subtitle: "Word size reflects how many posts mention the term"
    badge: "REDDIT · WORDS"
    text_column: text
    color_by: sentiment
    top_n: 60
"""

STARTER_PREPARE_PY = '''"""Data preparation script for the {study_id} study.

Run with:
    uv run sociomancy prepare {study_id}
"""

from __future__ import annotations

from pathlib import Path

from sociomancy.nlp import NLP
from sociomancy.sources import GoogleTrendsSource, RedditSource, YouTubeSource

STUDY_DIR = Path(__file__).resolve().parent
RAW_DIR = STUDY_DIR / "data" / "raw"
DATA_DIR = STUDY_DIR / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Google Trends example
    trends = GoogleTrendsSource(cache_dir=RAW_DIR)
    df_trends = trends.interest_over_time(["{title}"], timeframe="today 3-m")
    if not df_trends.empty:
        df_trends.to_csv(DATA_DIR / "trends.csv", index=False)
        print(f"[saved] {{DATA_DIR / 'trends.csv'}} ({{len(df_trends)}} rows)")

    # 2. Reddit + Local ONNX NLP example
    reddit = RedditSource(cache_dir=RAW_DIR)
    df_reddit = reddit.fetch_posts("all", query="{title}", limit=30)
    if not df_reddit.empty:
        nlp = NLP()
        df_reddit = nlp.enrich(
            df_reddit,
            text_col="text",
            id_col="item_id",
            tasks=["toxicity", "emotions", "sentiment"],
            cache_path=DATA_DIR / "reddit_scored.csv",
        )
        print(f"[saved] {{DATA_DIR / 'reddit_scored.csv'}} ({{len(df_reddit)}} rows)")


if __name__ == "__main__":
    main()
'''


def _resolve_study_path(target: str) -> Path:
    path = Path(target)
    if path.exists():
        return path
    candidate = STUDIES_ROOT / target
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Could not find study '{target}' (checked {path} and {candidate})"
    )


def cmd_new(args: argparse.Namespace) -> None:
    study_id = args.study_id.strip()
    title = args.title or study_id.replace("_", " ").replace("-", " ").title()
    study_dir = STUDIES_ROOT / study_id
    if study_dir.exists() and not args.force:
        print(f"[!] Study folder already exists: {study_dir} (use --force to overwrite)")
        sys.exit(1)

    (study_dir / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (study_dir / "output").mkdir(parents=True, exist_ok=True)

    if args.json:
        study_file = study_dir / "study.json"
        payload = {
            "id": study_id,
            "title": title,
            "output_dir": "output",
            "formats": ["png", "mp4", "ogv"],
            "datasets": {
                "trends": "data/trends.csv",
                "reddit": "data/reddit_scored.csv",
            },
            "charts": [
                {
                    "id": "trends_over_time",
                    "type": "line",
                    "dataset": "trends",
                    "title": f"{title} — Search Interest",
                    "subtitle": "Google Web Search (0-100 scale)",
                    "badge": "GOOGLE TRENDS",
                    "x": "date",
                    "y": [title],
                    "colors": ["#5cd7c1"],
                }
            ],
        }
        study_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        study_file = study_dir / "study.yaml"
        study_file.write_text(
            STARTER_STUDY_YAML.format(study_id=study_id, title=title),
            encoding="utf-8",
        )

    prep_file = study_dir / "prepare.py"
    prep_file.write_text(
        STARTER_PREPARE_PY.format(study_id=study_id, title=title),
        encoding="utf-8",
    )

    print(f"[+] Created study '{study_id}' in {study_dir}/")
    print(f"    Study file : {study_file}")
    print(f"    Prep script: {prep_file}")
    print(f"\nNext steps:")
    print(f"    uv run sociomancy prepare {study_id}")
    print(f"    uv run sociomancy render {study_id}")


def cmd_prepare(args: argparse.Namespace) -> None:
    target = _resolve_study_path(args.study)
    study_dir = target.parent if target.is_file() else target
    prep_script = study_dir / "prepare.py"
    if not prep_script.exists():
        print(f"[!] No prepare.py found in {study_dir}")
        sys.exit(1)

    cmd = [sys.executable, str(prep_script), *args.extra]
    print(f"[*] Running {prep_script}...")
    subprocess.run(cmd, check=True)


def cmd_render(args: argparse.Namespace) -> None:
    target = _resolve_study_path(args.study)
    formats = None
    if args.formats:
        formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    chart_ids = None
    if args.chart:
        chart_ids = []
        for item in args.chart:
            chart_ids.extend(c.strip() for c in item.split(",") if c.strip())

    written = render_study(
        target,
        chart_ids=chart_ids,
        formats=formats,
        output_dir=args.output_dir,
    )
    print(f"\n[+] Done! Wrote {len(written)} file(s).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sociomancy",
        description="Modular social data analysis and chart/video builder for Godot & web.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_new = sub.add_parser("new", help="Scaffold a new study folder")
    p_new.add_argument("study_id", help="Short folder/id name (e.g. reddit_ai)")
    p_new.add_argument("--title", help="Human-readable study title")
    p_new.add_argument("--json", action="store_true", help="Create study.json instead of study.yaml")
    p_new.add_argument("--force", action="store_true", help="Overwrite existing files")
    p_new.set_defaults(func=cmd_new)

    p_prep = sub.add_parser("prepare", help="Run a study's prepare.py script")
    p_prep.add_argument("study", help="Study id (under studies/) or path to study folder")
    p_prep.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed to prepare.py")
    p_prep.set_defaults(func=cmd_prepare)

    p_render = sub.add_parser("render", help="Render charts from a study YAML/JSON file")
    p_render.add_argument("study", help="Study id (under studies/) or path to study.yaml/json")
    p_render.add_argument(
        "--chart",
        action="append",
        help="Render only specific chart id(s) (comma-separated or repeatable)",
    )
    p_render.add_argument(
        "--formats",
        help="Override output formats, e.g. png,mp4,ogv",
    )
    p_render.add_argument(
        "-o",
        "--output-dir",
        help="Override output directory",
    )
    p_render.set_defaults(func=cmd_render)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
