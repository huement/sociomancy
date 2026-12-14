#!/usr/bin/env bash
# Render chart specs through the Sociomancy ECharts pipeline.
#
#   ./chart_builder.sh src/charts/samples/tier_small.json --png
#   ./chart_builder.sh src/charts/samples --png -o output_charts/tiers
#
# A spec is a JSON object (or a JSON list of them). A folder is every *.json
# file in that folder, not nested folders.
#
#   {
#     "type": "bar",
#     "title": "SMALL CHANNELS",
#     "subtitle": "All comments versus the most-liked comments",
#     "badge": "TOXICITY",
#     "option": { "xAxis": {}, "yAxis": {}, "series": [] }
#   }
#
# "type" is bar, line, pie, donut, scatter, or radar (bar_chart and the other
# *_chart names are accepted too). The frame reads title, subtitle, and badge.
# "colors" is a list of CSS colors: one per category for a single series, or
# one per series when there are several. The shared theme in chart-theme.json
# still styles the frame, type, and axes.
# "option" is a normal Apache ECharts option. A bare ECharts option still works:
# title.text becomes the frame title, and series.type is the chart type.
# A folder may also hold other JSON. Files without series are skipped.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 ]]; then
  echo "usage: ./chart_builder.sh <json-file-or-folder> [--png] [-o output_dir]" >&2
  exit 1
fi
exec uv run python src/charts/build_charts.py --from "$@"
