"""Text cleaning and word-frequency helpers for word clouds and corpus summaries."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9'-]{1,}")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "after", "again", "against", "all", "also", "always",
        "am", "an", "and", "another", "any", "are", "aren", "around", "as", "at",
        "back", "be", "because", "been", "before", "being", "below", "between",
        "both", "but", "by", "can", "can't", "cant", "could", "couldn", "couldn't", "did", "didn", "didn't",
        "do", "does", "doesn", "doesn't", "doing", "don", "don't", "done", "dont", "down", "during",
        "each", "even", "ever", "every", "few", "first", "for", "from", "further",
        "get", "gets", "getting", "give", "go", "going", "good", "got", "great",
        "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven", "haven't", "having", "he", "he's", "her",
        "here", "hers", "herself", "him", "himself", "his", "how", "http",
        "https", "i", "i'm", "i've", "i'd", "i'll", "if", "im", "in", "into", "is", "isn", "isn't", "it", "it's", "its",
        "itself", "ive", "just", "know", "like", "ll", "look", "lot", "make",
        "many", "may", "me", "more", "most", "much", "must", "my", "myself",
        "need", "never", "new", "no", "nor", "not", "now", "of", "off", "on",
        "once", "one", "only", "or", "other", "our", "ours", "out", "over",
        "own", "people", "really", "re", "right", "said", "same", "say", "see",
        "she", "she's", "should", "shouldn", "shouldn't", "since", "so", "some", "something", "still",
        "such", "take", "than", "that", "that's", "thats", "the", "their", "theirs",
        "them", "themselves", "then", "there", "there's", "these", "they", "they're", "they've", "thing", "things",
        "think", "this", "those", "though", "through", "time", "to", "too",
        "two", "under", "until", "up", "us", "use", "ve", "very", "want", "was",
        "wasn", "wasn't", "way", "we", "we're", "we've", "well", "were", "weren", "weren't", "what", "what's", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "without", "won",
        "won't", "wont", "would", "wouldn", "wouldn't", "www", "yeah", "yes", "yet", "you", "you're", "you've", "your",
        "yours", "yourself", "youtube", "com", "reddit", "video", "watch",
    }
)


def tokenize(
    text: str,
    *,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
    min_length: int = 3,
) -> list[str]:
    """Extract lowercase words from text, stripping URLs, punctuation, and stopwords."""
    if not text:
        return []
    cleaned = re.sub(r"https?://\S+", " ", str(text))
    tokens = []
    for raw in WORD_RE.findall(cleaned.lower()):
        word = raw.strip("'-")
        if len(word) < min_length:
            continue
        if word in stopwords:
            continue
        if word.isdigit():
            continue
        tokens.append(word)
    return tokens


def extract_word_counts(
    texts: Sequence[str],
    *,
    groups: Sequence[str] | None = None,
    stopwords: Iterable[str] | None = None,
    extra_stopwords: Iterable[str] | None = None,
    min_length: int = 3,
    top_n: int = 70,
    mode: str = "document",
) -> list[dict]:
    """Compute top word frequencies from a corpus of texts.

    Parameters
    ----------
    texts:
        Input documents (comments, posts, reviews, etc.).
    groups:
        Optional parallel sequence of category labels (e.g. sentiment or topic).
        When provided, each returned item includes ``group`` = the category where
        that word appeared most often.
    stopwords:
        Custom full stopword set. Defaults to ``DEFAULT_STOPWORDS``.
    extra_stopwords:
        Additional words to ignore on top of ``stopwords``.
    min_length:
        Minimum character length for a token.
    top_n:
        Maximum number of words to return, sorted descending by count.
    mode:
        ``"document"`` counts a word at most once per text (prevents spammy
        repetition); ``"token"`` counts every occurrence.
    """
    stop = frozenset(w.lower() for w in (stopwords if stopwords is not None else DEFAULT_STOPWORDS))
    if extra_stopwords:
        stop = stop | frozenset(w.lower() for w in extra_stopwords)

    totals: Counter[str] = Counter()
    by_group: dict[str, Counter[str]] = defaultdict(Counter)

    group_iter = groups if groups is not None else [None] * len(texts)
    for text, group in zip(texts, group_iter):
        tokens = tokenize(str(text or ""), stopwords=stop, min_length=min_length)
        if mode == "document":
            tokens = list(dict.fromkeys(tokens))
        for tok in tokens:
            totals[tok] += 1
            if group is not None and str(group).strip():
                by_group[tok][str(group).strip()] += 1

    results: list[dict] = []
    for word, count in totals.most_common(top_n):
        entry: dict = {"word": word, "count": int(count)}
        if groups is not None and word in by_group:
            entry["group"] = by_group[word].most_common(1)[0][0]
        results.append(entry)
    return results
