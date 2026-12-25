"""TF-IDF retrieval from scratch: tokenizer, IDF, cosine similarity.

No numpy, no sklearn — sparse vectors are plain ``dict[str, float]``
and every step can be printed and checked by hand.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the "
    "this to was what when where which who why with you your".split()
)


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Lowercase alphanumeric tokens, optionally minus stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@dataclass(frozen=True)
class Document:
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity of two sparse vectors; 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    # Dot product over the smaller vector's keys.
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class TfidfIndex:
    """A tiny TF-IDF index over a fixed list of documents."""

    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("need at least one document")
        self.documents = documents
        tokenised = [tokenize(f"{d.title} {d.text}") for d in documents]

        # Document frequency -> smoothed inverse document frequency:
        #   idf(t) = ln((1 + N) / (1 + df(t))) + 1
        # The +1s keep every idf positive and defined.
        df: Counter[str] = Counter()
        for tokens in tokenised:
            df.update(set(tokens))
        n = len(documents)
        self.idf: dict[str, float] = {
            term: math.log((1 + n) / (1 + count)) + 1.0
            for term, count in df.items()
        }
        self._vectors = [self._vectorise(tokens) for tokens in tokenised]

    def _vectorise(self, tokens: list[str]) -> dict[str, float]:
        # Sublinear term frequency: tf = 1 + ln(count). Repeating a
        # word ten times should not count ten times as much.
        counts = Counter(tokens)
        return {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        """Rank documents by cosine similarity to ``query``.

        Only positive scores are returned, best first; ties break by
        document order so results are deterministic.
        """
        query_vector = self._vectorise(tokenize(query))
        scored = [
            (cosine(query_vector, vector), i)
            for i, vector in enumerate(self._vectors)
        ]
        scored = [(score, i) for score, i in scored if score > 0.0]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            Hit(document=self.documents[i], score=score)
            for score, i in scored[:top_k]
        ]
