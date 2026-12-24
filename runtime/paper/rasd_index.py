"""Exact request-local retrieval index for the RASD-DFlash adaptation.

The owner registers the immutable initial spans and notifies this object only
of target-verified appends to the final span. Construction and posting updates
are deferred to ``prepare`` inside the measured proposal/lookup interval.
There is no process-global cache, model call, or candidate-selection policy.
"""
from __future__ import annotations

from time import perf_counter

from model.ngram_dflash_ablation.source_index import SourceBridgeIndex, IndexedOccurrence
from model.ngram_dflash_ablation.types import (
    SourceSpan, SegmentedSourceSpan, SegmentedTokenView, normalize_token_ids)


class _RasdAppendIndex(SourceBridgeIndex):
    """Full-key bounded postings with append-only segmented source storage.

    Unlike the S2 three-token output filter, every configured RASD query has a
    direct posting bucket. Repeated generated n-grams therefore do not force
    rescanning the output during each beam lookup.
    """
    __slots__ = ("_fixed_last_tokens", "_accepted_output")

    def __init__(self, spans, *, ngram_sizes, max_occurrences_per_query):
        super().__init__(spans, ngram_sizes=ngram_sizes,
                         max_occurrences_per_query=max_occurrences_per_query)
        self._fixed_last_tokens = spans[-1].token_ids
        self._accepted_output = []
        self._snapshot()

    def _snapshot(self):
        last = SegmentedSourceSpan(self.source_spans[-1].source_id,
            SegmentedTokenView(self._fixed_last_tokens, self._accepted_output, len(self._accepted_output)))
        self.source_spans = (*self.source_spans[:-1], last)

    def append_to_last_span(self, committed_token_ids):
        tokens = normalize_token_ids(committed_token_ids, name="RASD committed tokens")
        old_length = len(self.source_spans[-1].token_ids)
        self._accepted_output.extend(tokens)
        self._snapshot()
        source = self.source_spans[-1].token_ids
        span_index = len(self.source_spans)-1
        for width in self.ngram_sizes:
            for start in range(max(0, old_length-width+1), len(source)-width+1):
                key = source[start:start+width]
                self._total_counts[key] = self._total_counts.get(key, 0)+1
                existing = self._occurrences.get(key, ())
                if len(existing) < self.max_occurrences_per_query:
                    self._occurrences[key] = (*existing, IndexedOccurrence(span_index, start))


class RasdRetrievalIndex:
    def __init__(self, source_spans, *, ngram_sizes, retrieval_topk):
        self.initial_spans = tuple(source_spans)
        if (not self.initial_spans or
                any(not isinstance(span, SourceSpan) for span in self.initial_spans) or
                len({span.source_id for span in self.initial_spans}) != len(self.initial_spans)):
            raise ValueError("RASD index requires nonempty spans with unique source IDs")
        sizes = tuple(sorted(set(ngram_sizes), reverse=True))
        if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("RASD n-gram sizes must be positive integers")
        if isinstance(retrieval_topk, bool) or not isinstance(retrieval_topk, int) or retrieval_topk < 1:
            raise ValueError("RASD retrieval width must be positive")
        self.ngram_sizes, self.retrieval_topk = sizes, retrieval_topk
        # At most one match per span ends exactly at that span's boundary and
        # has no continuation. Retain enough postings to filter all such matches
        # before applying the original global first-k usable-occurrence rule.
        self.retention_capacity = retrieval_topk + len(self.initial_spans)
        self.accepted = []
        self.indexed_accepted = 0
        self.index = None
        self.initial_tokens = None

    def append_accepted(self, token_ids):
        """Queue verified tokens; indexing their new n-grams happens in lookup."""
        self.accepted.extend(normalize_token_ids(token_ids, name="RASD accepted tokens"))

    def prepare(self, visible_spans):
        """Validate visible source and materialize only newly available postings."""
        started = perf_counter()
        spans = tuple(visible_spans)
        if (len(spans) != len(self.initial_spans) or
                tuple(span.source_id for span in spans) != tuple(span.source_id for span in self.initial_spans)):
            raise ValueError("RASD source span identity/order changed within a request")
        if self.initial_tokens is None:
            self.initial_tokens = tuple(tuple(span.token_ids) for span in self.initial_spans)
        # SegmentedTokenView returns the immutable prompt tuple directly for
        # this slice. Only the confirmed-output suffix is materialized; a full
        # growing prompt/output copy is not needed on the production path.
        for position, (span, initial) in enumerate(zip(spans, self.initial_tokens)):
            appended = tuple(self.accepted) if position == len(spans)-1 else ()
            if (len(span.token_ids) != len(initial)+len(appended) or
                    span.token_ids[:len(initial)] != initial or
                    span.token_ids[len(initial):] != appended):
                raise ValueError("RASD visible source differs from initial spans and verified appends")
        validation_seconds = perf_counter()-started
        initial_seconds = 0.0
        if self.index is None:
            phase = perf_counter()
            initial = tuple(SourceSpan(span.source_id, tokens)
                            for span, tokens in zip(self.initial_spans, self.initial_tokens))
            self.index = _RasdAppendIndex(initial, ngram_sizes=self.ngram_sizes,
                                         max_occurrences_per_query=self.retention_capacity)
            initial_seconds = perf_counter()-phase
        phase = perf_counter()
        new_tokens = tuple(self.accepted[self.indexed_accepted:])
        if new_tokens:
            self.index.append_to_last_span(new_tokens)
            self.indexed_accepted = len(self.accepted)
        update_seconds = perf_counter()-phase
        return {"source_index_initialization_seconds": initial_seconds,
                "source_index_update_seconds": validation_seconds+update_seconds,
                "source_index_new_accepted_tokens": len(new_tokens),
                "source_index_kind": type(self.index).__name__}

    def continuations(self, query, *, tail_tokens):
        if self.index is None:
            raise RuntimeError("RASD index must be prepared inside lookup before use")
        if tail_tokens < 1:
            raise ValueError("RASD continuation cap must be positive")
        found = self.index.lookup(query, max_occurrences=self.retention_capacity)
        hits = []
        for occurrence in found.occurrences:
            source = self.index.source_spans[occurrence.span_index].token_ids
            end = occurrence.match_start+len(query)
            if end < len(source):
                hits.append(tuple(source[end:end+tail_tokens]))
                if len(hits) == self.retrieval_topk:
                    break
        return hits


def brute_force_continuations(spans, query, *, retrieval_topk, tail_tokens):
    """Unchanged original span/start traversal, retained as the CPU oracle."""
    hits = []
    width = len(query)
    for span in spans:
        source = span.token_ids
        for start in range(len(source)-width+1):
            end = start+width
            if source[start:end] == query and end < len(source):
                hits.append(tuple(source[end:end+tail_tokens]))
                if len(hits) >= retrieval_topk:
                    break
        if len(hits) >= retrieval_topk:
            break
    return hits
