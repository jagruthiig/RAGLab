"""Keyword retrieval using the BM25 ranking function."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from raglab.chunking import Chunk
from raglab.vector_store import SearchResult


_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into word-like tokens."""
    return _TOKEN_PATTERN.findall(text.casefold())


class BM25Retriever:
    """Rank chunks by how well their terms match a query."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be a finite number greater than 0")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []
        self._frequencies: list[Counter[str]] = []
        self._document_frequency: Counter[str] = Counter()
        self._total_length = 0
        self._chunk_ids: set[str] = set()

    @property
    def size(self) -> int:
        """Number of chunks currently stored."""
        return len(self._chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Tokenize and add chunks to the keyword index."""
        prepared = []
        seen_ids: set[str] = set()

        for chunk in chunks:
            if chunk.id in self._chunk_ids or chunk.id in seen_ids:
                raise ValueError(f"Duplicate chunk id: {chunk.id}")

            tokens = tokenize(chunk.text)
            prepared.append((chunk, tokens, Counter(tokens)))
            seen_ids.add(chunk.id)

        for chunk, tokens, frequencies in prepared:
            self._chunks.append(chunk)
            self._tokens.append(tokens)
            self._frequencies.append(frequencies)
            self._document_frequency.update(frequencies.keys())
            self._total_length += len(tokens)
            self._chunk_ids.add(chunk.id)

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Return chunks ranked by their BM25 score for the query."""
        results, _ = self.retrieve_with_trace(query, top_k=top_k)
        return results

    def retrieve_with_trace(
        self, query: str, *, top_k: int = 5
    ) -> tuple[list[SearchResult], dict[str, object]]:
        """Return BM25 results and query/index diagnostics."""
        from time import perf_counter

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        token_started = perf_counter()
        query_terms = set(tokenize(query))
        tokenization_ms = (perf_counter() - token_started) * 1000
        if not self._chunks or not query_terms:
            return [], {
                "query_tokenization_ms": tokenization_ms,
                "scoring_ms": 0.0,
                "index_size": len(self._chunks),
                "query_term_count": len(query_terms),
                "matched_count": 0,
                "k1": self.k1,
                "b": self.b,
            }
        scoring_started = perf_counter()

        total_chunks = len(self._chunks)
        average_length = self._total_length / total_chunks
        scored: list[tuple[int, SearchResult]] = []

        for position, (chunk, frequencies, tokens) in enumerate(
            zip(self._chunks, self._frequencies, self._tokens, strict=True)
        ):
            document_length = len(tokens)
            score = 0.0

            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if term_frequency == 0:
                    continue

                document_frequency = self._document_frequency[term]
                inverse_document_frequency = math.log(
                    1 + (total_chunks - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_normalizer = 1 - self.b + self.b * document_length / average_length
                term_score = (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + self.k1 * length_normalizer)
                )
                score += term_score

            if score > 0:
                scored.append((position, SearchResult(chunk=chunk, score=score)))

        scored.sort(key=lambda item: (-item[1].score, item[0]))
        results = [result for _, result in scored[:top_k]]
        return results, {
            "query_tokenization_ms": tokenization_ms,
            "scoring_ms": (perf_counter() - scoring_started) * 1000,
            "index_size": total_chunks,
            "query_term_count": len(query_terms),
            "matched_count": len(scored),
            "k1": self.k1,
            "b": self.b,
        }
