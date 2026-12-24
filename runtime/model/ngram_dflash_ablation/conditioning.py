"""Build independent baseline and future-anchor DFlash input rows."""

from dataclasses import dataclass
from typing import Optional

from .types import AnchorHypothesis, normalize_token_ids


@dataclass(frozen=True, slots=True)
class AnchorBatch:
    """CPU representation of a DFlash batch before tensor materialization."""

    input_ids: tuple[tuple[int, ...], ...]
    row_hypotheses: tuple[Optional[AnchorHypothesis], ...]

    def __post_init__(self):
        if not self.input_ids or len(self.input_ids) != len(self.row_hypotheses):
            raise ValueError("rows and row_hypotheses must be nonempty and aligned")
        width = len(self.input_ids[0])
        if width < 1 or any(len(row) != width for row in self.input_ids):
            raise ValueError("all rows must have the same positive width")
        if self.row_hypotheses[0] is not None:
            raise ValueError("the first row must be the baseline")


def build_anchor_rows(baseline_row, hypotheses, *, mask_token_id: int) -> AnchorBatch:
    """Return baseline first, followed by one isolated row per hypothesis.

    Anchors may replace only MASK cells. Position zero is immutable and each
    branch starts from a fresh copy of the baseline, so hypotheses never see
    tokens belonging to another occurrence or branch.
    """
    baseline = normalize_token_ids(baseline_row, name="baseline_row")
    if not baseline:
        raise ValueError("baseline_row must be nonempty")
    if (isinstance(mask_token_id, bool) or
            not isinstance(mask_token_id, int) or mask_token_id < 0):
        raise ValueError("mask_token_id must be a nonnegative integer")
    hypotheses = tuple(hypotheses)
    if any(not isinstance(item, AnchorHypothesis) for item in hypotheses):
        raise TypeError("hypotheses must contain AnchorHypothesis values")

    rows = [baseline]
    owners = [None]
    for hypothesis in hypotheses:
        start = hypothesis.block_position
        stop = start + len(hypothesis.token_ids)
        if start == 0:
            raise ValueError("an anchor cannot overwrite position zero")
        if stop > len(baseline):
            raise ValueError("anchor does not fit in baseline_row")
        if any(baseline[position] != mask_token_id
               for position in range(start, stop)):
            raise ValueError("an anchor may replace only MASK positions")
        row = list(baseline)
        row[start:stop] = hypothesis.token_ids
        if row[0] != baseline[0]:
            raise AssertionError("position zero changed while building an anchor row")
        rows.append(tuple(row))
        owners.append(hypothesis)
    return AnchorBatch(tuple(rows), tuple(owners))
