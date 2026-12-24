"""Bounded n-gram index for explicit source spans.

The runtime tree budget is small, so retaining every repeated occurrence is
both unnecessary and dangerous for latency.  This index counts every exact
occurrence while storing only a deterministic prefix of at most
``max_occurrences_per_query`` locations for candidate materialization.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import perf_counter

from .types import (SegmentedSourceSpan, SegmentedTokenView, SourceSpan,
                    normalize_token_ids)


def _normalize_ngram_sizes(values: Iterable[int]) -> tuple[int, ...]:
    result = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("ngram_sizes must contain positive integers")
        result.add(value)
    if not result:
        raise ValueError("ngram_sizes must be nonempty")
    return tuple(sorted(result, reverse=True))


def _validate_spans(source_spans: Sequence[SourceSpan]) -> tuple[SourceSpan, ...]:
    spans = tuple(source_spans)
    if any(not isinstance(span, SourceSpan) for span in spans):
        raise TypeError("source_spans must contain SourceSpan values")
    source_ids = [span.source_id for span in spans]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("source_spans must have unique source_id values")
    return spans


@dataclass(frozen=True, slots=True)
class IndexedOccurrence:
    """One retained source location, addressed inside ``source_spans``."""

    span_index: int
    match_start: int

    def __post_init__(self):
        for name, value in (("span_index", self.span_index),
                            ("match_start", self.match_start)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class SourceIndexLookup:
    """Bounded locations plus the untruncated exact occurrence count."""

    query: tuple[int, ...]
    occurrences: tuple[IndexedOccurrence, ...]
    total_occurrence_count: int

    def __post_init__(self):
        query = normalize_token_ids(self.query, name="SourceIndexLookup.query")
        if not query:
            raise ValueError("SourceIndexLookup.query must be nonempty")
        if any(not isinstance(item, IndexedOccurrence) for item in self.occurrences):
            raise TypeError("occurrences must contain IndexedOccurrence values")
        if (isinstance(self.total_occurrence_count, bool) or
                not isinstance(self.total_occurrence_count, int) or
                self.total_occurrence_count < len(self.occurrences)):
            raise ValueError("total_occurrence_count must cover retained occurrences")
        object.__setattr__(self, "query", query)

    @property
    def truncated(self) -> bool:
        return self.total_occurrence_count > len(self.occurrences)


class SourceBridgeIndex:
    """Bounded exact n-gram index with optional append to its final span.

    Appending to the final span preserves the same first-occurrence ordering as
    a full rebuild.  In the S2 experiment that span is the *entire* prompt and
    all previously committed output, so queries can cross that boundary.
    """

    __slots__ = (
        "source_spans",
        "ngram_sizes",
        "max_occurrences_per_query",
        "_ngram_size_set",
        "_occurrences",
        "_total_counts",
    )

    def __init__(
            self,
            source_spans: Sequence[SourceSpan],
            *,
            ngram_sizes: Iterable[int],
            max_occurrences_per_query: int,
    ):
        if (isinstance(max_occurrences_per_query, bool) or
                not isinstance(max_occurrences_per_query, int) or
                max_occurrences_per_query < 1):
            raise ValueError("max_occurrences_per_query must be a positive integer")
        spans = _validate_spans(source_spans)
        sizes = _normalize_ngram_sizes(ngram_sizes)
        retained: dict[tuple[int, ...], list[IndexedOccurrence]] = {}
        totals: dict[tuple[int, ...], int] = {}

        # Stable order is caller span order followed by increasing source offset.
        # Continue counting after a bucket fills, but never retain extra locations.
        for span_index, span in enumerate(spans):
            for width in sizes:
                for match_start in range(len(span.token_ids) - width + 1):
                    query = span.token_ids[match_start:match_start + width]
                    totals[query] = totals.get(query, 0) + 1
                    bucket = retained.setdefault(query, [])
                    if len(bucket) < max_occurrences_per_query:
                        bucket.append(IndexedOccurrence(span_index, match_start))

        self.source_spans = spans
        self.ngram_sizes = sizes
        self.max_occurrences_per_query = max_occurrences_per_query
        self._ngram_size_set = frozenset(sizes)
        self._occurrences = {
            query: tuple(occurrences) for query, occurrences in retained.items()
        }
        self._total_counts = totals

    def lookup(
            self,
            query: Sequence[int],
            *,
            max_occurrences: int | None = None,
    ) -> SourceIndexLookup:
        """Return a bounded deterministic prefix and the exact total count."""
        normalized = normalize_token_ids(query, name="query")
        if not normalized:
            raise ValueError("query must be nonempty")
        if len(normalized) not in self._ngram_size_set:
            raise ValueError(
                f"query length {len(normalized)} was not configured in this index")
        if max_occurrences is None:
            limit = self.max_occurrences_per_query
        else:
            if (isinstance(max_occurrences, bool) or
                    not isinstance(max_occurrences, int) or max_occurrences < 1):
                raise ValueError("max_occurrences must be a positive integer")
            if max_occurrences > self.max_occurrences_per_query:
                raise ValueError(
                    "max_occurrences exceeds the index retention capacity")
            limit = max_occurrences
        occurrences = self._occurrences.get(normalized, ())[:limit]
        return SourceIndexLookup(
            query=normalized,
            occurrences=occurrences,
            total_occurrence_count=self._total_counts.get(normalized, 0),
        )

    def append_to_last_span(self, committed_token_ids: Sequence[int]) -> dict[str, float]:
        """Add verified output to the final span, never a pending/draft token.

        The caller must invoke this only after target verification and KV
        commit.  The returned timings separate immutable source snapshot
        copying from n-gram updates; both must enter end-to-end latency.
        """
        committed = normalize_token_ids(
            committed_token_ids, name="committed_token_ids")
        if not self.source_spans:
            raise ValueError("an initial source span is required before append")
        if not committed:
            return {"source_snapshot_copy_seconds": 0.0,
                    "source_index_update_seconds": 0.0}

        snapshot_started = perf_counter()
        old_span = self.source_spans[-1]
        old_length = len(old_span.token_ids)
        new_span = SourceSpan(old_span.source_id, old_span.token_ids + committed)
        self.source_spans = self.source_spans[:-1] + (new_span,)
        snapshot_seconds = perf_counter() - snapshot_started

        index_started = perf_counter()
        span_index = len(self.source_spans) - 1
        for width in self.ngram_sizes:
            # Every new match must contain at least one appended token.
            # This includes starts in the old prompt/output suffix, and is
            # exactly the offset range newly visible to a full rebuild.
            first_new = max(0, old_length - width + 1)
            last_new = len(new_span.token_ids) - width
            for match_start in range(first_new, last_new + 1):
                query = new_span.token_ids[match_start:match_start + width]
                self._total_counts[query] = self._total_counts.get(query, 0) + 1
                bucket = self._occurrences.get(query, ())
                if len(bucket) < self.max_occurrences_per_query:
                    self._occurrences[query] = bucket + (
                        IndexedOccurrence(span_index, match_start),)
        return {"source_snapshot_copy_seconds": snapshot_seconds,
                "source_index_update_seconds": perf_counter() - index_started}


class StaticPromptRecentIndex(SourceBridgeIndex):
    """Exact S2 lookup using a static prompt index and one output posting/key.

    The static index covers the complete initial prompt.  Committed output is
    kept in an append-only list, while a three-token posting map identifies
    possible generated-start matches for every configured query (all have
    length at least three).  At lookup, prompt-only, boundary-crossing, and
    generated-start occurrences are merged by absolute position before the
    global first-eight cap is applied.  Counts still include every occurrence.
    """

    __slots__ = ("_prompt_ids", "_committed_output", "_boundary_occurrences",
                 "_output_3grams")

    def __init__(self, source_spans: Sequence[SourceSpan], *,
                 ngram_sizes: Iterable[int], max_occurrences_per_query: int):
        spans = _validate_spans(source_spans)
        if len(spans) != 1:
            raise ValueError("StaticPromptRecentIndex requires one full-prompt span")
        sizes = _normalize_ngram_sizes(ngram_sizes)
        if sizes[-1] < 3:
            raise ValueError("StaticPromptRecentIndex requires n-grams of length >= 3")
        if not isinstance(spans[0].token_ids, tuple):
            raise TypeError("initial full-prompt source must be immutable")
        super().__init__(spans, ngram_sizes=sizes,
                         max_occurrences_per_query=max_occurrences_per_query)
        self._prompt_ids = spans[0].token_ids
        self._committed_output: list[int] = []
        self._boundary_occurrences: dict[tuple[int, ...], list[int]] = {}
        self._output_3grams: dict[tuple[int, int, int], list[int]] = {}
        self.source_spans = (self._snapshot_span(),)

    def _snapshot_span(self) -> SegmentedSourceSpan:
        return SegmentedSourceSpan(
            self.source_spans[0].source_id,
            SegmentedTokenView(self._prompt_ids, self._committed_output,
                               len(self._committed_output)))

    def lookup(self, query: Sequence[int], *,
               max_occurrences: int | None = None) -> SourceIndexLookup:
        normalized = normalize_token_ids(query, name="query")
        if not normalized:
            raise ValueError("query must be nonempty")
        if len(normalized) not in self._ngram_size_set:
            raise ValueError(
                f"query length {len(normalized)} was not configured in this index")
        if max_occurrences is None:
            limit = self.max_occurrences_per_query
        else:
            if (isinstance(max_occurrences, bool) or
                    not isinstance(max_occurrences, int) or max_occurrences < 1):
                raise ValueError("max_occurrences must be a positive integer")
            if max_occurrences > self.max_occurrences_per_query:
                raise ValueError("max_occurrences exceeds the index retention capacity")
            limit = max_occurrences
        width = len(normalized)
        retained = list(self._occurrences.get(normalized, ())[:limit])
        total = self._total_counts.get(normalized, 0)

        # Prompt/output boundary positions are indexed only once, when their
        # n-gram first becomes complete; they precede all generated starts.
        boundary = self._boundary_occurrences.get(normalized, ())
        total += len(boundary)
        for start in boundary[:max(0, limit - len(retained))]:
            retained.append(IndexedOccurrence(0, start))

        output_starts = self._output_3grams.get(normalized[:3], ())
        if width == 3:
            total += len(output_starts)
            for start in output_starts[:max(0, limit - len(retained))]:
                retained.append(IndexedOccurrence(0, start))
        elif output_starts:
            token_ids = self.source_spans[0].token_ids
            full_length = len(token_ids)
            for start in output_starts:
                if (start + width <= full_length and
                        token_ids[start:start + width] == normalized):
                    total += 1
                    if len(retained) < limit:
                        retained.append(IndexedOccurrence(0, start))

        return SourceIndexLookup(normalized, tuple(retained), total)

    def append_to_last_span(self, committed_token_ids: Sequence[int]) -> dict[str, float]:
        """Expose only verified tokens; retain previous immutable-length views."""
        committed = normalize_token_ids(
            committed_token_ids, name="committed_token_ids")
        if not committed:
            return {"source_snapshot_copy_seconds": 0.0,
                    "source_index_update_seconds": 0.0}

        snapshot_started = perf_counter()
        old_length = len(self._prompt_ids) + len(self._committed_output)
        self._committed_output.extend(committed)
        self.source_spans = (self._snapshot_span(),)
        snapshot_seconds = perf_counter() - snapshot_started

        index_started = perf_counter()
        prompt_length = len(self._prompt_ids)
        full_length = prompt_length + len(self._committed_output)
        token_ids = self.source_spans[0].token_ids
        for width in self.ngram_sizes:
            first = max(0, prompt_length - width + 1,
                        old_length - width + 1)
            last = min(prompt_length - 1, full_length - width)
            for start in range(first, last + 1):
                key = token_ids[start:start + width]
                self._boundary_occurrences.setdefault(key, []).append(start)
        # A newly complete three-token key may begin at most two tokens
        # before this append.  Prompt-start keys are handled by the boundary
        # scan in lookup, so only generated starts enter this small index.
        for start in range(max(prompt_length, old_length - 2), full_length - 2):
            key = token_ids[start:start + 3]
            self._output_3grams.setdefault(key, []).append(start)
        return {"source_snapshot_copy_seconds": snapshot_seconds,
                "source_index_update_seconds": perf_counter() - index_started}
