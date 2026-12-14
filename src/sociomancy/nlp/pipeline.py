"""API-like wrapper around Sociomancy's local ONNX models.

Models are lazy-loaded on first use and reused across calls, so prep scripts
can call ``nlp.toxicity(...)``, ``nlp.emotions(...)``, ``nlp.sentiment(...)``,
``nlp.classify(...)``, or ``nlp.enrich(df, ...)`` without worrying about model
lifecycle or duplicate inference.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

NEGATIVE_EMOTIONS = frozenset({"anger", "annoyance", "disapproval", "disgust", "fear", "sadness"})
POSITIVE_EMOTIONS = frozenset({"admiration", "excitement", "joy", "optimism", "curiosity", "approval"})


def sentiment_bucket(emotion: str, is_toxic: bool = False) -> str:
    """Collapse a GoEmotions label + toxicity flag into Positive / Neutral / Negative."""
    if is_toxic or emotion in NEGATIVE_EMOTIONS:
        return "Negative"
    if emotion in POSITIVE_EMOTIONS:
        return "Positive"
    return "Neutral"


def _quiet_hf() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", module="torch.onnx")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


class NLP:
    """Lazy-loaded local ONNX NLP API.

    Example::

        nlp = NLP()
        df = nlp.enrich(df, text_col="text", id_col="item_id", tasks=["toxicity", "sentiment"])
        df["topic"] = nlp.classify(df["text"], labels={"Bugs": "bugs or crashes", "Price": "pricing"})
    """

    TOXIC_MODEL_ID = "unitary/unbiased-toxic-roberta"
    EMOTION_MODEL_ID = "SamLowe/roberta-base-go_emotions"
    ZEROSHOT_MODEL_ID = "facebook/bart-large-mnli"
    POLARITY_MODEL_ID = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self, cache_dir: str | Path = "models/onnx_cache"):
        self.cache_dir = Path(cache_dir)
        self._toxic_pipe = None
        self._emotion_pipe = None
        self._zeroshot_pipe = None
        self._polarity_pipe = None

    def _get_toxic_pipe(self):
        if self._toxic_pipe is None:
            _quiet_hf()
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            print("[nlp] Loading ONNX toxicity model...")
            tok = AutoTokenizer.from_pretrained(self.TOXIC_MODEL_ID)
            model = ORTModelForSequenceClassification.from_pretrained(
                self.TOXIC_MODEL_ID, export=True, cache_dir=self.cache_dir
            )
            self._toxic_pipe = pipeline(
                "text-classification", model=model, tokenizer=tok, top_k=None
            )
        return self._toxic_pipe

    def _get_emotion_pipe(self):
        if self._emotion_pipe is None:
            _quiet_hf()
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            print("[nlp] Loading ONNX GoEmotions model...")
            tok = AutoTokenizer.from_pretrained(self.EMOTION_MODEL_ID)
            model = ORTModelForSequenceClassification.from_pretrained(
                self.EMOTION_MODEL_ID, export=True, cache_dir=self.cache_dir
            )
            self._emotion_pipe = pipeline(
                "text-classification", model=model, tokenizer=tok, top_k=3
            )
        return self._emotion_pipe

    def _get_zeroshot_pipe(self):
        if self._zeroshot_pipe is None:
            _quiet_hf()
            from optimum.pipelines import pipeline

            print("[nlp] Loading ONNX zero-shot model (bart-large-mnli)...")
            self._zeroshot_pipe = pipeline(
                "zero-shot-classification",
                model=self.ZEROSHOT_MODEL_ID,
                accelerator="ort",
            )
        return self._zeroshot_pipe

    def _get_polarity_pipe(self):
        if self._polarity_pipe is None:
            _quiet_hf()
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            print("[nlp] Loading ONNX polarity model (twitter-roberta-sentiment)...")
            tok = AutoTokenizer.from_pretrained(self.POLARITY_MODEL_ID)
            model = ORTModelForSequenceClassification.from_pretrained(
                self.POLARITY_MODEL_ID, export=True, cache_dir=self.cache_dir
            )
            self._polarity_pipe = pipeline(
                "text-classification", model=model, tokenizer=tok, top_k=None
            )
        return self._polarity_pipe

    @staticmethod
    def _clean(texts: Sequence[str]) -> list[str]:
        return [str(t or "").strip() or "neutral" for t in texts]

    def toxicity(self, texts: Sequence[str], threshold: float = 0.5) -> list[dict]:
        """Score toxicity for each text. Returns list of {toxicity_score, is_toxic}."""
        if not texts:
            return []
        pipe = self._get_toxic_pipe()
        cleaned = self._clean(texts)
        outputs = pipe(cleaned, truncation=True, max_length=512)
        results = []
        for scores in outputs:
            score_map = {item["label"]: float(item["score"]) for item in scores}
            tox = round(score_map.get("toxicity", 0.0), 4)
            results.append({"toxicity_score": tox, "is_toxic": tox > threshold})
        return results

    def emotions(self, texts: Sequence[str]) -> list[dict]:
        """Predict top GoEmotions labels for each text."""
        if not texts:
            return []
        pipe = self._get_emotion_pipe()
        cleaned = self._clean(texts)
        outputs = pipe(cleaned, truncation=True, max_length=512)
        results = []
        for scores in outputs:
            top = [
                {"label": item["label"], "score": round(float(item["score"]), 4)}
                for item in scores
            ]
            results.append(
                {
                    "top_emotion": top[0]["label"] if top else "neutral",
                    "top_emotions": top,
                }
            )
        return results

    def sentiment(self, texts: Sequence[str], threshold: float = 0.5) -> list[dict]:
        """Run toxicity + emotions and derive Positive / Neutral / Negative sentiment."""
        if not texts:
            return []
        tox_rows = self.toxicity(texts, threshold=threshold)
        emo_rows = self.emotions(texts)
        results = []
        for tox, emo in zip(tox_rows, emo_rows):
            results.append(
                {
                    "toxicity_score": tox["toxicity_score"],
                    "is_toxic": tox["is_toxic"],
                    "top_emotion": emo["top_emotion"],
                    "sentiment": sentiment_bucket(emo["top_emotion"], tox["is_toxic"]),
                }
            )
        return results

    def polarity(self, texts: Sequence[str], *, batch_size: int = 32) -> list[dict]:
        """Positive / Neutral / Negative tone from a model trained on short social posts.

        Unlike ``sentiment()`` (GoEmotions + toxicity collapsed into three buckets),
        this is a dedicated 3-class sentiment model, which suits titles and comments.
        Returns ``{polarity, polarity_pos, polarity_neu, polarity_neg, polarity_net}``
        where ``polarity_net`` = P(positive) - P(negative), in [-1, 1].
        """
        if not texts:
            return []
        pipe = self._get_polarity_pipe()
        cleaned = self._clean(texts)
        outputs = []
        chunk = 500
        for start in range(0, len(cleaned), chunk):
            outputs.extend(
                pipe(cleaned[start : start + chunk], truncation=True, max_length=256, batch_size=batch_size)
            )
            if len(cleaned) > chunk:
                print(f"  [nlp] tone {min(start + chunk, len(cleaned))}/{len(cleaned)}")
        results = []
        for scores in outputs:
            score_map = {str(item["label"]).lower(): float(item["score"]) for item in scores}
            pos = score_map.get("positive", 0.0)
            neu = score_map.get("neutral", 0.0)
            neg = score_map.get("negative", 0.0)
            label = max(
                (("Positive", pos), ("Neutral", neu), ("Negative", neg)), key=lambda kv: kv[1]
            )[0]
            results.append(
                {
                    "polarity": label,
                    "polarity_pos": round(pos, 4),
                    "polarity_neu": round(neu, 4),
                    "polarity_neg": round(neg, 4),
                    "polarity_net": round(pos - neg, 4),
                }
            )
        return results

    def stance(
        self,
        texts: Sequence[str],
        labels: dict[str, str],
        *,
        max_chars: int = 400,
        log_every: int = 25,
    ) -> list[dict]:
        """Zero-shot stance with the probability of every label.

        ``labels`` maps a short name to a full hypothesis sentence, e.g.
        ``{"Positive": "This video is excited about or praises GTA 6."}``.
        The hypotheses are used verbatim (template ``"{}"``), so they can name the
        target. Returns ``{"stance": best_name, "stance_<name>": prob, ...}`` with
        names lower-cased and spaces replaced by underscores in the keys.
        """
        if not texts:
            return []
        pipe = self._get_zeroshot_pipe()
        hyp_to_name = {hyp: name for name, hyp in labels.items()}
        candidates = list(hyp_to_name)
        results: list[dict] = []
        total = len(texts)
        for idx, raw in enumerate(texts, start=1):
            clean = str(raw or "").strip()[:max_chars]
            row: dict = {}
            if not clean:
                row["stance"] = "Unclassified"
                for name in labels:
                    row[f"stance_{name.lower().replace(' ', '_')}"] = None
            else:
                out = pipe(clean, candidate_labels=candidates, hypothesis_template="{}")
                probs = dict(zip(out["labels"], out["scores"]))
                row["stance"] = hyp_to_name.get(out["labels"][0], out["labels"][0])
                for hyp, name in hyp_to_name.items():
                    row[f"stance_{name.lower().replace(' ', '_')}"] = round(float(probs.get(hyp, 0.0)), 4)
            results.append(row)
            if log_every and idx % log_every == 0:
                print(f"  [nlp] stance {idx}/{total}")
        return results

    def classify(
        self,
        texts: Sequence[str],
        labels: Sequence[str] | dict[str, str],
        *,
        log_every: int = 25,
    ) -> list[str]:
        """Zero-shot classify texts into candidate labels.

        ``labels`` can be either:
        - A list of label strings: ``["Technical", "Gameplay", "Pricing"]``
        - A dict mapping short display name -> hypothesis phrase:
          ``{"Technical": "about bugs, crashes, or framerate"}``
        """
        if not texts:
            return []
        if isinstance(labels, dict):
            # Map hypothesis -> short name
            hyp_to_name = {hyp: name for name, hyp in labels.items()}
            candidates = list(hyp_to_name.keys())
        else:
            candidates = list(labels)
            hyp_to_name = {c: c for c in candidates}

        pipe = self._get_zeroshot_pipe()
        results: list[str] = []
        total = len(texts)
        for idx, raw in enumerate(texts, start=1):
            clean = str(raw or "").strip()[:350]
            if not clean:
                results.append("Unclassified")
            else:
                out = pipe(clean, candidate_labels=candidates)
                best = out["labels"][0]
                results.append(hyp_to_name.get(best, best))
            if log_every and idx % log_every == 0:
                print(f"  [nlp] zero-shot {idx}/{total}")
        return results

    def enrich(
        self,
        df: pd.DataFrame,
        *,
        text_col: str = "text",
        id_col: str | None = None,
        tasks: Sequence[str] = ("toxicity", "emotions", "sentiment"),
        classify_labels: Sequence[str] | dict[str, str] | None = None,
        classify_col: str = "category",
        classify_mask: Callable[[pd.DataFrame], pd.Series] | None = None,
        cache_path: str | Path | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Enrich a DataFrame with local ONNX scores, with optional incremental CSV caching.

        Supported ``tasks``: ``"toxicity"``, ``"emotions"``, ``"sentiment"``.
        If ``classify_labels`` is provided, zero-shot classification runs on all rows
        (or only rows where ``classify_mask(df)`` is True).
        """
        if df.empty:
            return df.copy()

        work = df.copy()
        task_set = {t.lower() for t in tasks}
        if "sentiment" in task_set:
            task_set.update({"toxicity", "emotions"})

        score_cols: list[str] = []
        if "toxicity" in task_set:
            score_cols.extend(["toxicity_score", "is_toxic"])
        if "emotions" in task_set:
            score_cols.append("top_emotion")
        if "sentiment" in task_set:
            score_cols.append("sentiment")
        if classify_labels is not None:
            score_cols.append(classify_col)

        cache_file = Path(cache_path) if cache_path else None
        cached_map: pd.DataFrame | None = None
        if cache_file and cache_file.exists() and id_col and not refresh:
            prev = pd.read_csv(cache_file)
            if id_col in prev.columns:
                prev[id_col] = prev[id_col].astype(str)
                work[id_col] = work[id_col].astype(str)
                keep = [id_col] + [c for c in score_cols if c in prev.columns]
                cached_map = prev[keep].drop_duplicates(subset=[id_col], keep="last")
                # Drop any stale score columns before merging cached ones
                work = work.drop(columns=[c for c in score_cols if c in work.columns])
                work = work.merge(cached_map, on=id_col, how="left")

        # Determine which rows still need toxicity/emotion/sentiment
        need_base_mask = pd.Series(False, index=work.index)
        for col in ("toxicity_score", "top_emotion", "sentiment"):
            if col in score_cols:
                if col not in work.columns:
                    work[col] = None
                    need_base_mask |= True
                else:
                    need_base_mask |= work[col].isna()

        pending_idx = work.index[need_base_mask].tolist()
        if pending_idx:
            texts = work.loc[pending_idx, text_col].fillna("").astype(str).tolist()
            if "sentiment" in task_set:
                rows = self.sentiment(texts)
                work.loc[pending_idx, "toxicity_score"] = [r["toxicity_score"] for r in rows]
                work.loc[pending_idx, "is_toxic"] = [r["is_toxic"] for r in rows]
                work.loc[pending_idx, "top_emotion"] = [r["top_emotion"] for r in rows]
                work.loc[pending_idx, "sentiment"] = [r["sentiment"] for r in rows]
            else:
                if "toxicity" in task_set:
                    rows = self.toxicity(texts)
                    work.loc[pending_idx, "toxicity_score"] = [r["toxicity_score"] for r in rows]
                    work.loc[pending_idx, "is_toxic"] = [r["is_toxic"] for r in rows]
                if "emotions" in task_set:
                    rows = self.emotions(texts)
                    work.loc[pending_idx, "top_emotion"] = [r["top_emotion"] for r in rows]

        if classify_labels is not None:
            if classify_col not in work.columns:
                work[classify_col] = ""
            work[classify_col] = work[classify_col].fillna("").astype(str)
            mask = work[classify_col] == ""
            if classify_mask is not None:
                mask = mask & classify_mask(work).fillna(False)
            cls_idx = work.index[mask].tolist()
            if cls_idx:
                cls_texts = work.loc[cls_idx, text_col].fillna("").astype(str).tolist()
                work.loc[cls_idx, classify_col] = self.classify(cls_texts, classify_labels)

        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            work.to_csv(cache_file, index=False)

        return work
