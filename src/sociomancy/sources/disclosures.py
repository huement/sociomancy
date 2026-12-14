"""Label Steam AI disclosures on four axes with the local zero-shot model.

Reads `steam_ai_games.csv` (from `discover-steam`), and for each disclosure
picks the best hypothesis on each axis with facebook/bart-large-mnli, the
same cached ONNX model `score` uses for complaints. Nothing leaves the
machine and no API key is needed.

Axes and the column each writes:

- `ai_runtime`: live (generated while playing) or pre_generated
- `ai_modality`: art, audio, text, code, or 3d
- `ai_human_edit`: edited or raw
- `ai_scope`: most or part

`segment_guess` is `runtime_ai` when `ai_runtime` is live, else
`steam_disclosure`. The file is rewritten in place with these columns.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from sociomancy.studies.config import Study

AXES: dict[str, dict[str, str]] = {
    "ai_runtime": {
        "AI content is generated live while the game is being played": "live",
        "AI content was created ahead of time during development": "pre_generated",
    },
    "ai_modality": {
        "AI was used for art, images or textures": "art",
        "AI was used for voices, sound or music": "audio",
        "AI was used for text, dialogue, story or translation": "text",
        "AI was used to write code": "code",
        "AI was used for 3D models or animation": "3d",
    },
    "ai_human_edit": {
        "the AI output was edited or reviewed by people": "edited",
        "the AI output was used as is without changes": "raw",
    },
    "ai_scope": {
        "most of the game's content is AI generated": "most",
        "only a small part of the game's content is AI generated": "part",
    },
}

# texts, hypotheses -> best hypothesis per text
Classifier = Callable[[list[str], list[str]], list[str]]


def onnx_classifier() -> Classifier:
    """Load bart-large-mnli once and reuse it for every axis."""
    from optimum.pipelines import pipeline

    zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", accelerator="ort")

    def classify(texts: list[str], hypotheses: list[str]) -> list[str]:
        out = []
        for index, text in enumerate(texts, start=1):
            clean = str(text or "").strip()[:500]
            out.append(zs(clean, candidate_labels=hypotheses)["labels"][0] if clean else "")
            if index % 25 == 0:
                print(f"  [onnx] {index}/{len(texts)}")
        return out

    return classify


def label_disclosures(frame: pd.DataFrame, classify: Classifier) -> pd.DataFrame:
    frame = frame.copy()
    texts = frame["ai_disclosure"].fillna("").astype(str).tolist()
    for column, hypotheses in AXES.items():
        picked = classify(texts, list(hypotheses))
        frame[column] = [hypotheses.get(choice, "") for choice in picked]
    frame["segment_guess"] = frame["ai_runtime"].map(
        lambda value: "runtime_ai" if value == "live" else ("steam_disclosure" if value else "")
    )
    return frame


def classify_disclosures(study: Study, classify: Classifier | None = None) -> pd.DataFrame:
    path = study.processed_dir / "steam_ai_games.csv"
    if not path.exists():
        print(f"  [skip] {path} not found. Run discover-steam first.")
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if frame.empty or "ai_disclosure" not in frame.columns:
        print("  [skip] No disclosures to label.")
        return frame
    print(f"Labelling {len(frame)} AI disclosures with bart-large-mnli...")
    frame = label_disclosures(frame, classify or onnx_classifier())
    frame.to_csv(path, index=False)
    counts = frame["ai_runtime"].value_counts().to_dict()
    print(f"  [saved] {path} (runtime: {counts})")
    return frame
