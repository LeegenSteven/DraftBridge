"""Immutable CPU-side data contracts for source-anchored DFlash drafts."""

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Hashable, Iterable


def normalize_token_ids(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    """Return validated token IDs without importing a tensor framework."""
    result = tuple(values)
    if any(isinstance(token, bool) or not isinstance(token, int) or token < 0
           for token in result):
        raise ValueError(f"{name} must contain nonnegative integer token IDs")
    return result


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """A caller-approved source region; no generated future belongs here."""

    source_id: Hashable
    token_ids: tuple[int, ...]

    def __post_init__(self):
        try:
            hash(self.source_id)
        except TypeError as error:
            raise TypeError("source_id must be hashable") from error
        tokens = normalize_token_ids(self.token_ids, name="SourceSpan.token_ids")
        if not tokens:
            raise ValueError("SourceSpan.token_ids must be nonempty")
        object.__setattr__(self, "token_ids", tokens)


class SegmentedTokenView(Sequence[int]):
    """One fixed-length view of a prompt and append-only confirmed output.

    The output list may grow later, but a view never exposes tokens committed
    after its creation.  Slices return tuples, as they do for ``SourceSpan``.
    """

    __slots__ = ("_prompt", "_output", "_visible_output_length")

    def __init__(self, prompt: tuple[int, ...], output: list[int],
                 visible_output_length: int):
        if (not isinstance(prompt, tuple) or
                not isinstance(output, list) or
                isinstance(visible_output_length, bool) or
                not isinstance(visible_output_length, int) or
                not 0 <= visible_output_length <= len(output)):
            raise ValueError("invalid segmented source snapshot")
        self._prompt = prompt
        self._output = output
        self._visible_output_length = visible_output_length

    def __len__(self) -> int:
        return len(self._prompt) + self._visible_output_length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                prompt_length = len(self._prompt)
                if stop <= prompt_length:
                    return self._prompt[start:stop]
                if start >= prompt_length:
                    return tuple(self._output[
                        start - prompt_length:stop - prompt_length])
                return (self._prompt[start:] +
                        tuple(self._output[:stop - prompt_length]))
            return tuple(self[position] for position in range(start, stop, step))
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("token index must be an integer or slice")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("token index out of range")
        prompt_length = len(self._prompt)
        return (self._prompt[index] if index < prompt_length else
                self._output[index - prompt_length])


class SegmentedSourceSpan(SourceSpan):
    """SourceSpan-compatible fixed snapshot without copying prior output."""

    __slots__ = ()

    def __init__(self, source_id: Hashable, token_ids: SegmentedTokenView):
        try:
            hash(source_id)
        except TypeError as error:
            raise TypeError("source_id must be hashable") from error
        if not isinstance(token_ids, SegmentedTokenView) or not token_ids:
            raise ValueError("segmented span requires a nonempty token view")
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "token_ids", token_ids)


@dataclass(frozen=True, slots=True)
class OccurrenceId:
    """Identity and evidence for one exact n-gram occurrence in one span."""

    source_id: Hashable
    match_start: int
    matched_token_ids: tuple[int, ...]

    def __post_init__(self):
        try:
            hash(self.source_id)
        except TypeError as error:
            raise TypeError("source_id must be hashable") from error
        if isinstance(self.match_start, bool) or not isinstance(self.match_start, int) or self.match_start < 0:
            raise ValueError("match_start must be a nonnegative integer")
        matched = normalize_token_ids(
            self.matched_token_ids, name="OccurrenceId.matched_token_ids")
        if not matched:
            raise ValueError("OccurrenceId.matched_token_ids must be nonempty")
        object.__setattr__(self, "matched_token_ids", matched)


@dataclass(frozen=True, slots=True)
class AnchorHypothesis:
    """One future source span injected into one independent DFlash row.

    ``source_offset`` is the absolute token offset inside the identified
    ``SourceSpan``. ``block_position`` counts the clean root as position zero,
    so an anchor can never occupy or replace that root.
    """

    source_offset: int
    block_position: int
    token_ids: tuple[int, ...]
    confidence: float
    occurrence_id: OccurrenceId

    def __post_init__(self):
        if (isinstance(self.source_offset, bool) or
                not isinstance(self.source_offset, int) or self.source_offset < 0):
            raise ValueError("source_offset must be a nonnegative integer")
        if (isinstance(self.block_position, bool) or
                not isinstance(self.block_position, int) or self.block_position < 1):
            raise ValueError("block_position must be at least one")
        tokens = normalize_token_ids(self.token_ids, name="AnchorHypothesis.token_ids")
        if not tokens:
            raise ValueError("AnchorHypothesis.token_ids must be nonempty")
        if (isinstance(self.confidence, bool) or
                not isinstance(self.confidence, (int, float)) or
                not 0.0 < float(self.confidence) <= 1.0):
            raise ValueError("confidence must be in (0, 1]")
        continuation = (self.occurrence_id.match_start +
                        len(self.occurrence_id.matched_token_ids))
        if self.source_offset < continuation:
            raise ValueError("source_offset must follow the confirmed-prefix n-gram")
        object.__setattr__(self, "token_ids", tokens)
        object.__setattr__(self, "confidence", float(self.confidence))
