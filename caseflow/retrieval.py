"""Hybrid knowledge retrieval: BM25 (exact terms) + TF-IDF cosine (wider wording),
fused with Reciprocal Rank Fusion. Every answer cites the article it came from, and the
retriever abstains when the best match is too weak.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "to", "of", "and", "or", "i", "my", "is", "in", "for", "on", "how", "do", "can",
         "it", "me", "please", "with", "be", "you", "your", "this", "that", "there", "way", "so", "what"}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(len(d) for d in docs) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for q in query:
                if q in tf:
                    f = tf[q]
                    s += self.idf[q] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


@dataclass
class Hit:
    article_id: str
    title: str
    body: str
    score: float
    bm25: float
    cosine: float


class HybridRetriever:
    def __init__(self, articles: list[tuple[str, str, str]], rrf_k: int = 60, min_cosine: float = 0.12):
        self.articles = articles
        corpus = [f"{t} {t} {b}" for _, t, b in articles]  # title weighted x2
        self.bm25 = BM25([tokens(c) for c in corpus])
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(corpus)
        self.rrf_k, self.min_cosine = rrf_k, min_cosine

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        b = self.bm25.scores(tokens(query))
        c = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        rank_b = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: -b[i]))}
        rank_c = {i: r for r, i in enumerate(sorted(range(len(c)), key=lambda i: -c[i]))}
        fused = {i: 1 / (self.rrf_k + rank_b[i] + 1) + 1 / (self.rrf_k + rank_c[i] + 1) for i in range(len(b))}
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [Hit(self.articles[i][0], self.articles[i][1], self.articles[i][2], fused[i], b[i], float(c[i]))
                for i in order]

    def answer(self, query: str) -> Hit | None:
        """Best article, or None (abstain) when evidence is too weak."""
        hits = self.search(query, top_k=1)
        if not hits or hits[0].cosine < self.min_cosine or hits[0].bm25 <= 0:
            return None
        return hits[0]
