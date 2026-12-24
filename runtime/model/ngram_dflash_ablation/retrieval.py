"""Confirmed-prefix-only n-gram retrieval for future DFlash anchors."""

from collections.abc import Iterable, Sequence

from .types import AnchorHypothesis, OccurrenceId, SourceSpan, normalize_token_ids


def _unique_integer_values(values: Iterable[int], *, name: str,
                           minimum: int) -> tuple[int, ...]:
    result = []
    seen = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must contain integers >= {minimum}")
        if value not in seen:
            result.append(value)
            seen.add(value)
    if not result:
        raise ValueError(f"{name} must be nonempty")
    return tuple(result)


def _validate_spans(source_spans: Sequence[SourceSpan]) -> tuple[SourceSpan, ...]:
    spans = tuple(source_spans)
    if any(not isinstance(span, SourceSpan) for span in spans):
        raise TypeError("source_spans must contain SourceSpan values")
    ids = [span.source_id for span in spans]
    if len(set(ids)) != len(ids):
        raise ValueError("source_spans must have unique source_id values")
    return spans


def retrieve_confirmed_prefix_anchors(
        confirmed_prefix: Sequence[int],
        source_spans: Sequence[SourceSpan],
        *,
        ngram_size: int = 4,
        source_offsets: Iterable[int] = (0,),
        block_positions: Iterable[int] = (1,),
        anchor_width: int = 1,
        unique_only: bool = False,
) -> tuple[AnchorHypothesis, ...]:
    """Find source continuations matching only the confirmed prefix suffix.

    ``source_offsets`` are relative to the end of the matching n-gram. Every
    combination of occurrence, source offset and block position becomes an
    independent hypothesis. Confidence is the reciprocal of the total number
    of exact source occurrences. No draft token or unconfirmed output is an
    input to this function.
    """
    prefix = normalize_token_ids(confirmed_prefix, name="confirmed_prefix")
    spans = _validate_spans(source_spans)
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    if isinstance(anchor_width, bool) or not isinstance(anchor_width, int) or anchor_width < 1:
        raise ValueError("anchor_width must be a positive integer")
    if not isinstance(unique_only, bool):
        raise TypeError("unique_only must be a boolean")
    relative_offsets = _unique_integer_values(
        source_offsets, name="source_offsets", minimum=0)
    positions = _unique_integer_values(
        block_positions, name="block_positions", minimum=1)
    if len(prefix) < ngram_size:
        return ()

    query = prefix[-ngram_size:]
    occurrences = []
    for span in spans:
        last_start = len(span.token_ids) - ngram_size
        for match_start in range(last_start + 1):
            if span.token_ids[match_start:match_start + ngram_size] == query:
                occurrences.append((span, match_start))
    if not occurrences or (unique_only and len(occurrences) != 1):
        return ()

    confidence = 1.0 / len(occurrences)
    hypotheses = []
    for span, match_start in occurrences:
        occurrence_id = OccurrenceId(span.source_id, match_start, query)
        continuation = match_start + ngram_size
        for relative_offset in relative_offsets:
            source_offset = continuation + relative_offset
            anchor = span.token_ids[source_offset:source_offset + anchor_width]
            if len(anchor) != anchor_width:
                continue
            for block_position in positions:
                hypotheses.append(AnchorHypothesis(
                    source_offset=source_offset,
                    block_position=block_position,
                    token_ids=anchor,
                    confidence=confidence,
                    occurrence_id=occurrence_id,
                ))
    return tuple(hypotheses)
