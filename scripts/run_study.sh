#!/usr/bin/env bash
# Run a sociomancy study end to end, or just the steps you name.
#
#   scripts/run_study.sh                      # every step for config/studies/ai_games.json
#   scripts/run_study.sh reddit steam rank    # only those steps, in that order
#   STUDY=config/studies/gta6.json scripts/run_study.sh reddit score
#   scripts/run_study.sh --list               # show the steps
#
# A step that fails is reported and the rest still run. Exit code is 1 if any failed.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

STUDY="${STUDY:-config/studies/ai_games.json}"
STUDY_ID="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$STUDY")" || exit 1

ALL_STEPS=(reddit itch hn steam discover-steam classify discover score rank charts)

describe() {
  case "$1" in
    reddit)         echo "Reddit posts and comments, tagged by game" ;;
    itch)           echo "itch.io games for the study's tags" ;;
    hn)             echo "Hacker News stories" ;;
    steam)          echo "Steam snapshot (players, reviews) plus review text" ;;
    snapshot)       echo "Steam snapshot only (the daily cron step)" ;;
    discover-steam) echo "Search Steam for AI-disclosed games (slow: reads every store page once)" ;;
    classify)       echo "Label Steam AI disclosures with the local model" ;;
    discover)       echo "Suggest new roster games from shared links" ;;
    score)          echo "Toxicity, sentiment and complaint labels (local models)" ;;
    rank)           echo "Per-segment reach leaderboard" ;;
    charts)         echo "Every chart the data supports, as MP4 videos and PNG stills" ;;
    charts-png)     echo "Every chart as PNG stills only (faster)" ;;
    *)              return 1 ;;
  esac
}

run_step() {
  local study_cmd=(uv run python src/sociomancy/study.py "$STUDY")
  case "$1" in
    reddit|itch|hn|steam) "${study_cmd[@]}" collect --source "$1" ;;
    snapshot)             "${study_cmd[@]}" snapshot ;;
    discover-steam)       "${study_cmd[@]}" discover-steam ;;
    classify)             "${study_cmd[@]}" classify-disclosures ;;
    discover)             "${study_cmd[@]}" discover ;;
    score)                "${study_cmd[@]}" score ;;
    rank)                 "${study_cmd[@]}" rank ;;
    charts|charts-png)
      "${study_cmd[@]}" chart-specs || return 1
      local specs="data/processed/$STUDY_ID/charts"
      local out="output_charts/$STUDY_ID"
      if ! ls "$specs"/*.json >/dev/null 2>&1; then
        echo "No chart data yet. Run the collect steps, rank and score first." >&2
        return 1
      fi
      if [[ "$1" == "charts" ]]; then
        uv run python src/charts/build_charts.py --from "$specs" -o "$out" || return 1
      fi
      uv run python src/charts/build_charts.py --from "$specs" -o "$out" --png
      ;;
  esac
}

if [[ "${1:-}" == "--list" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Steps (default order):"
  for step in "${ALL_STEPS[@]}" charts-png snapshot; do
    printf "  %-15s %s\n" "$step" "$(describe "$step")"
  done
  exit 0
fi

steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=("${ALL_STEPS[@]}")

for step in "${steps[@]}"; do
  if ! describe "$step" >/dev/null; then
    echo "Unknown step: $step (run with --list)" >&2
    exit 2
  fi
done

failed=()
started=$SECONDS
for step in "${steps[@]}"; do
  echo
  echo "==> $step: $(describe "$step")"
  step_start=$SECONDS
  if run_step "$step"; then
    echo "==> $step done in $((SECONDS - step_start))s"
  else
    echo "==> $step FAILED (continuing)" >&2
    failed+=("$step")
  fi
done

echo
echo "Finished in $((SECONDS - started))s. Outputs: data/processed/$STUDY_ID/ and output_charts/$STUDY_ID/"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed steps: ${failed[*]}" >&2
  exit 1
fi
