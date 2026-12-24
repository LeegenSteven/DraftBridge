"""Training-free edit bridges from one DFlash row into explicit source text.

The module deliberately accepts no reference continuation.  Every branch is
formed from (1) the target-confirmed prefix through the clean DFlash root,
(2) a prefix of one all-MASK baseline row's draft predictions, and (3) tokens
read after an exact occurrence in an explicitly supplied :class:`SourceSpan`.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from time import perf_counter
from typing import Optional

from model.draft_tree_decoding.tree import FrozenTree

from .source_index import SourceBridgeIndex
from .types import OccurrenceId, SourceSpan, normalize_token_ids


DEFAULT_BRIDGE_DEPTHS = (0, 1, 2, 3)
DEFAULT_NGRAM_SIZES = (6, 5, 4, 3)


@dataclass(frozen=True, slots=True)
class BridgeCandidate:
    """One independently identified source-rejoin path.

    ``path_token_ids`` always starts at the clean root.  It is exactly
    ``[root, d1, ..., db, source[continuation_start:...]]``; in particular,
    the matching n-gram itself is not copied a second time.
    """

    occurrence_id: OccurrenceId
    bridge_depth: int
    continuation_start: int
    continuation_token_ids: tuple[int, ...]
    path_token_ids: tuple[int, ...]
    match_occurrence_count: int
    occurrence_rank: int
    draft_prefix_logprob: Optional[float]

    def __post_init__(self):
        if not isinstance(self.occurrence_id, OccurrenceId):
            raise TypeError("occurrence_id must be an OccurrenceId")
        for name, value, minimum in (
                ("bridge_depth", self.bridge_depth, 0),
                ("continuation_start", self.continuation_start, 0),
                ("match_occurrence_count", self.match_occurrence_count, 1),
                ("occurrence_rank", self.occurrence_rank, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        expected_start = (self.occurrence_id.match_start +
                          len(self.occurrence_id.matched_token_ids))
        if self.continuation_start != expected_start:
            raise ValueError("continuation_start must immediately follow the matched n-gram")
        continuation = normalize_token_ids(
            self.continuation_token_ids, name="continuation_token_ids")
        path = normalize_token_ids(self.path_token_ids, name="path_token_ids")
        if not path:
            raise ValueError("path_token_ids must contain the clean root")
        if self.draft_prefix_logprob is not None:
            if (isinstance(self.draft_prefix_logprob, bool) or
                    not isinstance(self.draft_prefix_logprob, (int, float)) or
                    not isfinite(float(self.draft_prefix_logprob))):
                raise ValueError("draft_prefix_logprob must be finite or None")
            object.__setattr__(self, "draft_prefix_logprob",
                               float(self.draft_prefix_logprob))
        object.__setattr__(self, "continuation_token_ids", continuation)
        object.__setattr__(self, "path_token_ids", path)

    @property
    def match_length(self) -> int:
        return len(self.occurrence_id.matched_token_ids)

    @property
    def uniqueness(self) -> float:
        return 1.0 / self.match_occurrence_count


@dataclass(frozen=True, slots=True)
class BridgeDepthRetrieval:
    """The n-gram decision made at one evaluated DFlash bridge depth."""

    bridge_depth: int
    attempted_sizes: tuple[int, ...]
    attempts: tuple[tuple[int, int, int], ...]
    selected_ngram_size: Optional[int]
    total_occurrences: int
    retained_occurrences: int
    fallback_from_max: bool
    selected_ngram_sizes: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class BridgeCandidateInsertion:
    """Actual trie work for one candidate, excluding its shared root node."""

    reused_nodes: int
    new_nodes: int
    truncated: bool
    planned_new_nodes: Optional[int] = None
    score: Optional[float] = None
    support_counts: tuple[int, ...] = ()
    query_retained_occurrences: int = 0
    path_occurrence_count: int = 1

    @property
    def fully_duplicate(self) -> bool:
        return not self.truncated and self.new_nodes == 0


@dataclass(frozen=True, slots=True)
class BridgeTreeResult:
    """A budgeted trie plus occurrence-preserving branch provenance."""

    tree: FrozenTree
    baseline_path_nodes: tuple[int, ...]
    candidates: tuple[BridgeCandidate, ...]
    candidate_path_nodes: tuple[tuple[int, ...], ...]
    truncated: bool
    candidate_insertions: tuple[BridgeCandidateInsertion, ...] = ()
    retrieval_by_depth: tuple[BridgeDepthRetrieval, ...] = ()
    candidate_count_before_cap: Optional[int] = None
    source_lookup_seconds: float = 0.0
    source_tree_seconds: float = 0.0
    source_retrieval_seconds: float = 0.0
    candidate_policy: str = "legacy"
    raw_candidate_count: Optional[int] = None
    unique_path_count: Optional[int] = None
    candidate_provenance: tuple[tuple[BridgeCandidate, ...], ...] = ()
    candidate_policy_diagnostics: dict = field(default_factory=dict)
    tail_extension_nodes: tuple[int, ...] = ()
    tail_extension_path_nodes: tuple[tuple[int, ...], ...] = ()
    tail_extension_13_16_nodes: tuple[int, ...] = ()
    tail_extension_17_20_nodes: tuple[int, ...] = ()
    tail_extension_diagnostics: dict = field(default_factory=dict)
    # The complete cap-bounded trie is constructed before the probability
    # policy selects verification nodes.  Calibration must observe every
    # candidate competing at that decision, including omitted branches.
    preselection_full_candidate_tree: Optional[dict] = None

    def __post_init__(self):
        if not isinstance(self.tree, FrozenTree):
            raise TypeError("tree must be a FrozenTree")
        if not self.baseline_path_nodes or self.baseline_path_nodes[0] != 0:
            raise ValueError("baseline_path_nodes must begin at the tree root")
        if len(self.candidates) != len(self.candidate_path_nodes):
            raise ValueError("candidate metadata and node paths must be aligned")
        if len(self.candidates) != len(self.candidate_insertions):
            raise ValueError("candidate insertions and node paths must be aligned")
        if (self.candidates or self.tail_extension_nodes) and (
                sum(item.new_nodes for item in self.candidate_insertions) +
                len(self.tail_extension_nodes) !=
                len(self.tree.tokens) - len(self.baseline_path_nodes)):
            raise ValueError("candidate and extension new-node counts must match the final tree")
        if self.tail_extension_path_nodes and (
                len(self.tail_extension_path_nodes) != len(self.candidates) or
                any(path[:len(base)] != base for path, base in zip(
                    self.tail_extension_path_nodes, self.candidate_path_nodes))):
            raise ValueError("extension paths must extend aligned candidate paths")
        if (len(set(self.tail_extension_nodes)) != len(self.tail_extension_nodes) or
                any(node < len(self.baseline_path_nodes) or node >= len(self.tree.tokens)
                    for node in self.tail_extension_nodes)):
            raise ValueError("tail_extension_nodes must name distinct added nodes")
        if (not set(self.tail_extension_13_16_nodes).issubset(self.tail_extension_nodes) or
                not set(self.tail_extension_17_20_nodes).issubset(self.tail_extension_nodes)):
            raise ValueError("extension position bands must contain extension nodes")
        if not self.candidate_provenance and self.candidates:
            object.__setattr__(self, "candidate_provenance",
                               tuple((candidate,) for candidate in self.candidates))
        if len(self.candidate_provenance) != len(self.candidates):
            raise ValueError("candidate provenance and candidates must be aligned")
        if any(not sources or any(item.path_token_ids != candidate.path_token_ids
                                  for item in sources)
               for candidate, sources in zip(self.candidates, self.candidate_provenance)):
            raise ValueError("candidate provenance must share the representative path")
        if self.candidate_count_before_cap is None:
            object.__setattr__(self, "candidate_count_before_cap", len(self.candidates))
        elif (isinstance(self.candidate_count_before_cap, bool) or
              not isinstance(self.candidate_count_before_cap, int) or
              self.candidate_count_before_cap < len(self.candidates)):
            raise ValueError("candidate_count_before_cap must cover retained candidates")
        if self.raw_candidate_count is None:
            object.__setattr__(self, "raw_candidate_count",
                               self.candidate_count_before_cap)
        if self.unique_path_count is None:
            object.__setattr__(self, "unique_path_count",
                               len({item.path_token_ids for item in self.candidates}))


def _unique_nonnegative(values: Iterable[int], *, name: str) -> tuple[int, ...]:
    result = []
    seen = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must contain nonnegative integers")
        if value not in seen:
            result.append(value)
            seen.add(value)
    return tuple(result)


def _ngram_sizes_longest_first(values: Iterable[int]) -> tuple[int, ...]:
    result = _unique_nonnegative(values, name="ngram_sizes")
    if not result or 0 in result:
        raise ValueError("ngram_sizes must contain positive integers")
    return tuple(sorted(result, reverse=True))


def _validated_spans(source_spans: Sequence[SourceSpan]) -> tuple[SourceSpan, ...]:
    spans = tuple(source_spans)
    if any(not isinstance(span, SourceSpan) for span in spans):
        raise TypeError("source_spans must contain SourceSpan values")
    source_ids = [span.source_id for span in spans]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("source_spans must have unique source_id values")
    return spans


def _validated_logprobs(values, draft_length: int):
    if values is None:
        return None
    logprobs = tuple(values)
    if len(logprobs) != draft_length:
        raise ValueError("draft_logprobs must align one-to-one with draft_token_ids")
    result = []
    for value in logprobs:
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not isfinite(float(value))):
            raise ValueError("draft_logprobs must contain finite numbers")
        result.append(float(value))
    return tuple(result)


def _optional_positive_limit(value, *, name: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return value


def _occurrences(spans: tuple[SourceSpan, ...], query: tuple[int, ...],
                 *, max_occurrences: Optional[int]):
    found = []
    total = 0
    width = len(query)
    for span_index, span in enumerate(spans):
        for match_start in range(len(span.token_ids) - width + 1):
            if span.token_ids[match_start:match_start + width] == query:
                total += 1
                if max_occurrences is None or len(found) < max_occurrences:
                    found.append((span_index, span, match_start))
    return found, total


def _lookup_occurrences(
        spans: tuple[SourceSpan, ...],
        query: tuple[int, ...],
        *,
        source_index: Optional[SourceBridgeIndex],
        max_occurrences_per_query: Optional[int],
):
    if source_index is None:
        return _occurrences(
            spans, query, max_occurrences=max_occurrences_per_query)
    if not isinstance(source_index, SourceBridgeIndex):
        raise TypeError("source_index must be a SourceBridgeIndex or None")
    if source_index.source_spans != spans:
        raise ValueError("source_index was built from different source_spans")
    lookup = source_index.lookup(
        query, max_occurrences=max_occurrences_per_query)
    found = [
        (item.span_index, spans[item.span_index], item.match_start)
        for item in lookup.occurrences
    ]
    return found, lookup.total_occurrence_count


def _candidate_sort_key(candidate: BridgeCandidate):
    # Every factor here is available at inference: exact-match evidence,
    # DFlash confidence, edit depth, and deterministic occurrence order.
    logprob = (candidate.draft_prefix_logprob
               if candidate.draft_prefix_logprob is not None else 0.0)
    return (-candidate.match_length,
            candidate.match_occurrence_count,
            -logprob,
            candidate.bridge_depth,
            candidate.occurrence_rank)


_CANDIDATE_POLICIES = frozenset((
    "legacy", "path-dedup", "path-dedup-top2", "path-score-top2",
    "prefix-prob-global", "prefix-prob-adaptive"))


def _group_candidates_by_path(
        candidates: Sequence[BridgeCandidate],
) -> tuple[tuple[BridgeCandidate, tuple[BridgeCandidate, ...]], ...]:
    """Keep the best old-rank representative and all source evidence."""
    grouped: dict[tuple[int, ...], list[BridgeCandidate]] = {}
    for candidate in candidates:  # Already sorted by the legacy key.
        grouped.setdefault(candidate.path_token_ids, []).append(candidate)
    return tuple((sources[0], tuple(sources)) for sources in grouped.values())


def _project_path_nodes(path: tuple[int, ...], edges: dict,
                        available: int) -> tuple[tuple[int, ...], int, bool]:
    """Return fitting new edge indices, reused edges, and partial-path flag.

    Once the first edge is missing from a trie, every later edge also needs a
    new node.  An edge index is its token's zero-based index in ``path``.
    """
    parent = 0
    reused = 0
    first_missing = None
    for edge_index, token in enumerate(path[1:], start=1):
        node = edges.get((parent, token))
        if node is None:
            first_missing = edge_index
            break
        reused += 1
        parent = node
    if first_missing is None:
        return (), reused, False
    missing = len(path) - first_missing
    fitting = min(missing, available)
    return (tuple(range(first_missing, first_missing + fitting)),
            reused, fitting < missing)


def _retained_prefix_support(
        candidate: BridgeCandidate,
        query_candidates: Mapping[tuple[int, tuple[int, ...]],
                                  tuple[BridgeCandidate, ...]],
) -> tuple[int, tuple[int, ...]]:
    # This is empirical support among retained, usable locations only.  The
    # source index can count all matches but does not retain their suffixes.
    same_query = query_candidates[(
        candidate.bridge_depth, candidate.occurrence_id.matched_token_ids)]
    continuation = candidate.continuation_token_ids
    counts = tuple(sum(other.continuation_token_ids[:j] == continuation[:j]
                       for other in same_query
                       if len(other.continuation_token_ids) >= j)
                   for j in range(1, len(continuation) + 1))
    return len(same_query), counts


def _calibrated_probability(calibration: Mapping, candidate: BridgeCandidate) -> float:
    b = candidate.bridge_depth
    n = candidate.match_length
    q = calibration["q_by_bn"].get(f"{b}:{n}")
    if q is None:
        q = calibration["q_by_b"].get(str(b))
    if q is None:
        q = calibration["q_global"]
    value = float(q)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("candidate_calibration contains an invalid acceptance probability")
    return value


def _validate_candidate_calibration(calibration: Mapping, tail_length: int):
    for name in ("q_by_bn", "q_by_b", "survival_by_j"):
        if not isinstance(calibration.get(name), Mapping):
            raise ValueError(f"candidate_calibration is missing {name}")
    if "q_global" not in calibration:
        raise ValueError("candidate_calibration is missing q_global")

    def valid_probability(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return isfinite(float(value)) and 0.0 <= value <= 1.0

    probabilities = (calibration["q_global"],
                     *calibration["q_by_bn"].values(),
                     *calibration["q_by_b"].values())
    if any(not valid_probability(value) for value in probabilities):
        raise ValueError("candidate_calibration contains an invalid acceptance probability")
    survival = calibration["survival_by_j"]
    if any(str(j) not in survival for j in range(1, tail_length + 1)):
        raise ValueError("candidate_calibration is missing a suffix survival value")
    if any(not valid_probability(value) for value in survival.values()):
        raise ValueError("candidate_calibration contains an invalid suffix survival")
    if tail_length and survival["1"] != 1.0:
        raise ValueError("candidate_calibration suffix survival at j=1 must equal 1")


def _score_candidate(
        candidate: BridgeCandidate,
        new_edge_indices: tuple[int, ...],
        denominator: int,
        support_counts: tuple[int, ...],
        calibration: Mapping,
) -> tuple[float, float]:
    q = _calibrated_probability(calibration, candidate)
    survival = calibration["survival_by_j"]
    gain = 0.0
    for edge_index in new_edge_indices:
        suffix_index = edge_index - candidate.bridge_depth
        if not 1 <= suffix_index <= len(support_counts):
            raise AssertionError("a proposed new node is outside the source suffix")
        survives = float(survival[str(suffix_index)])
        gain += (support_counts[suffix_index - 1] / denominator) * survives
    return q * gain / len(new_edge_indices), q


def find_edit_bridge_candidates(
        source_spans: Sequence[SourceSpan],
        confirmed_through_root: Sequence[int],
        draft_token_ids: Sequence[int],
        *,
        draft_logprobs: Optional[Sequence[float]] = None,
        bridge_depths: Iterable[int] = DEFAULT_BRIDGE_DEPTHS,
        ngram_sizes: Iterable[int] = DEFAULT_NGRAM_SIZES,
        source_tail_tokens: int = 8,
        source_index: Optional[SourceBridgeIndex] = None,
        max_occurrences_per_query: Optional[int] = None,
        max_candidates: Optional[int] = None,
        retrieval_diagnostics: Optional[dict] = None,
        ngram_strategy: str = "first",
        tail_cap_table: Optional[Mapping[str, int]] = None,
) -> tuple[BridgeCandidate, ...]:
    """Find inference-only DFlash-to-source edit bridges.

    For bridge depth ``b``, matching uses only
    ``confirmed_through_root + draft_token_ids[:b]``.  The first n-gram size
    (longest first) with at least one usable continuation wins for that depth.
    With the backward-compatible default scan, all exact occurrences at that
    size are retained as separate candidates.  A prebuilt ``source_index``
    bounds retained locations while preserving the untruncated occurrence
    count used for uniqueness; ``max_candidates`` adds a final ranked cap.
    """
    spans = _validated_spans(source_spans)
    confirmed = normalize_token_ids(
        confirmed_through_root, name="confirmed_through_root")
    draft = normalize_token_ids(draft_token_ids, name="draft_token_ids")
    if not confirmed:
        raise ValueError("confirmed_through_root must include the clean root")
    if not draft:
        raise ValueError("draft_token_ids must contain baseline-row predictions")
    depths = _unique_nonnegative(bridge_depths, name="bridge_depths")
    sizes = _ngram_sizes_longest_first(ngram_sizes)
    if ngram_strategy not in ("first", "two", "conditional"):
        raise ValueError("ngram_strategy must be first, two, or conditional")
    if (isinstance(source_tail_tokens, bool) or
            not isinstance(source_tail_tokens, int) or source_tail_tokens < 0):
        raise ValueError("source_tail_tokens must be a nonnegative integer")
    if tail_cap_table is not None:
        keys = {"low:early", "low:late", "high:early", "high:late"}
        if (set(tail_cap_table) != keys or any(
                isinstance(value, bool) or not isinstance(value, int) or
                not 1 <= value <= source_tail_tokens
                for value in tail_cap_table.values())):
            raise ValueError("tail_cap_table requires four caps within source_tail_tokens")
    max_occurrences_per_query = _optional_positive_limit(
        max_occurrences_per_query, name="max_occurrences_per_query")
    max_candidates = _optional_positive_limit(
        max_candidates, name="max_candidates")
    if retrieval_diagnostics is not None:
        if not isinstance(retrieval_diagnostics, dict):
            raise TypeError("retrieval_diagnostics must be a dict or None")
        retrieval_diagnostics.clear()
        retrieval_diagnostics["retrieval_by_depth"] = []
        retrieval_diagnostics["source_lookup_seconds"] = 0.0
    logprobs = _validated_logprobs(draft_logprobs, len(draft))
    root = confirmed[-1]
    candidates = []
    seen = set()

    for bridge_depth in depths:
        if bridge_depth > len(draft):
            continue
        branch_prefix = (*confirmed, *draft[:bridge_depth])
        selected = []
        attempted_sizes = []
        attempt_counts = []
        for ngram_size in sizes:
            if ngram_size > len(branch_prefix):
                continue
            attempted_sizes.append(ngram_size)
            query = tuple(branch_prefix[-ngram_size:])
            lookup_started = perf_counter() if retrieval_diagnostics is not None else None
            matches, total_match_count = _lookup_occurrences(
                spans,
                query,
                source_index=source_index,
                max_occurrences_per_query=max_occurrences_per_query,
            )
            if retrieval_diagnostics is not None:
                retrieval_diagnostics["source_lookup_seconds"] += (
                    perf_counter() - lookup_started)
            usable = [item for item in matches
                      if source_tail_tokens == 0 or
                      item[2] + ngram_size < len(item[1].token_ids)]
            if retrieval_diagnostics is not None:
                attempt_counts.append((ngram_size, total_match_count, len(usable)))
            if usable:
                selected.append((query, total_match_count, usable))
                if ngram_strategy == "first" or len(selected) == 2:
                    break
                if ngram_strategy == "conditional" and len(selected) == 1:
                    next_tokens = {
                        span.token_ids[start + ngram_size]
                        for _, span, start in usable
                    }
                    if len(next_tokens) > 1:
                        break
        if retrieval_diagnostics is not None:
            chosen_size = None if not selected else len(selected[0][0])
            retrieval_diagnostics["retrieval_by_depth"].append(BridgeDepthRetrieval(
                bridge_depth=bridge_depth,
                attempted_sizes=tuple(attempted_sizes),
                attempts=tuple(attempt_counts),
                selected_ngram_size=chosen_size,
                total_occurrences=sum(item[1] for item in selected),
                retained_occurrences=sum(len(item[2]) for item in selected),
                fallback_from_max=(
                    chosen_size is not None and sizes[0] in attempted_sizes and
                    chosen_size != sizes[0]),
                selected_ngram_sizes=tuple(len(item[0]) for item in selected),
            ))
        if not selected:
            continue

        prefix_logprob = (None if logprobs is None else
                          sum(logprobs[:bridge_depth]))
        for query, total_match_count, usable_matches in selected:
            bucket = ("high" if len(query) >= 8 else "low") + ":" + (
                "early" if bridge_depth <= 2 else "late")
            tail = (source_tail_tokens if tail_cap_table is None else
                    tail_cap_table[bucket])
            for occurrence_rank, (_, span, match_start) in enumerate(usable_matches):
                continuation_start = match_start + len(query)
                continuation = span.token_ids[
                    continuation_start:continuation_start + tail]
                occurrence = OccurrenceId(span.source_id, match_start, query)
                identity = (bridge_depth, occurrence, continuation_start)
                if identity in seen:
                    continue
                seen.add(identity)
                path = (root, *draft[:bridge_depth], *continuation)
                candidates.append(BridgeCandidate(
                    occurrence_id=occurrence,
                    bridge_depth=bridge_depth,
                    continuation_start=continuation_start,
                    continuation_token_ids=continuation,
                    path_token_ids=path,
                    match_occurrence_count=total_match_count,
                    occurrence_rank=occurrence_rank,
                    draft_prefix_logprob=prefix_logprob,
                ))

    if ngram_strategy == "first":
        ranked = tuple(sorted(candidates, key=_candidate_sort_key))
    else:
        # One path consumes one of the 64 candidate slots. Keep the strongest
        # exact-match provenance, then the earliest source location.
        representatives = {}
        for candidate in sorted(candidates, key=lambda item: (
                -item.match_length, item.occurrence_id.match_start,
                repr(item.occurrence_id.source_id), item.bridge_depth,
                item.occurrence_rank)):
            representatives.setdefault(candidate.path_token_ids, candidate)
        ranked = tuple(sorted(representatives.values(), key=_candidate_sort_key))
    if retrieval_diagnostics is not None:
        retrieval_diagnostics["candidate_count_before_cap"] = len(ranked)
    return ranked if max_candidates is None else ranked[:max_candidates]


def build_edit_bridge_tree(
        source_spans: Sequence[SourceSpan],
        confirmed_through_root: Sequence[int],
        draft_token_ids: Sequence[int],
        *,
        draft_logprobs: Optional[Sequence[float]] = None,
        bridge_depths: Iterable[int] = DEFAULT_BRIDGE_DEPTHS,
        ngram_sizes: Iterable[int] = DEFAULT_NGRAM_SIZES,
        source_tail_tokens: int = 8,
        node_budget: int = 60,
        source_index: Optional[SourceBridgeIndex] = None,
        max_occurrences_per_query: Optional[int] = None,
        max_candidates: Optional[int] = None,
        candidate_policy: str = "legacy",
        candidate_calibration: Optional[Mapping] = None,
        prefix_model: Optional[Mapping] = None,
        latency_model: Optional[Mapping] = None,
        round_started: Optional[float] = None,
        remaining_tokens: Optional[int] = None,
        rank_without_probability: bool = False,
        tail_extension_mode: str = "none",
        tail_extension_length: int = 12,
        ngram_strategy: str = "first",
        tail_cap_table: Optional[Mapping[str, int]] = None,
) -> BridgeTreeResult:
    """Keep the complete baseline path, then merge ranked source branches.

    A budget smaller than the baseline is rejected instead of silently
    dropping DFlash tokens.  Additional branches are inserted as trie paths;
    if the budget ends mid-path, the retained prefix is ancestor-closed.
    Runtime callers should pass a bounded ``source_index`` and
    ``max_candidates``; omitted limits preserve legacy offline behavior.
    """
    retrieval_started = perf_counter()
    confirmed = normalize_token_ids(
        confirmed_through_root, name="confirmed_through_root")
    draft = normalize_token_ids(draft_token_ids, name="draft_token_ids")
    if not confirmed:
        raise ValueError("confirmed_through_root must include the clean root")
    if not draft:
        raise ValueError("draft_token_ids must contain baseline-row predictions")
    if isinstance(node_budget, bool) or not isinstance(node_budget, int) or node_budget < 1:
        raise ValueError("node_budget must be a positive integer")
    baseline = (confirmed[-1], *draft)
    if node_budget < len(baseline):
        raise ValueError("node_budget must preserve the complete baseline path")
    if not isinstance(candidate_policy, str) or candidate_policy not in _CANDIDATE_POLICIES:
        raise ValueError(f"candidate_policy must be one of {sorted(_CANDIDATE_POLICIES)}")
    if tail_extension_mode not in ("none", "focused", "all"):
        raise ValueError("tail_extension_mode must be none, focused, or all")
    if (isinstance(tail_extension_length, bool) or
            not isinstance(tail_extension_length, int) or
            tail_extension_length not in (12, 16, 20)):
        raise ValueError("tail_extension_length must be 12, 16, or 20")
    if tail_extension_mode != "none" and source_tail_tokens != 12:
        raise ValueError("tail extension requires source_tail_tokens=12 for the base tree")
    if tail_extension_mode != "none" and tail_extension_length <= 12:
        raise ValueError("enabled tail extension requires length 16 or 20")
    if candidate_policy == "path-score-top2":
        if not isinstance(candidate_calibration, Mapping):
            raise ValueError("path-score-top2 requires candidate_calibration")
        if (isinstance(source_tail_tokens, bool) or
                not isinstance(source_tail_tokens, int) or source_tail_tokens < 0):
            raise ValueError("source_tail_tokens must be a nonnegative integer")
        _validate_candidate_calibration(candidate_calibration, source_tail_tokens)
    if candidate_policy.startswith("prefix-prob-"):
        from .prefix_policy import validate_latency_model, validate_model
        if not isinstance(prefix_model, Mapping):
            raise ValueError("prefix probability policy requires prefix_model")
        validate_model(prefix_model)
        if tail_extension_mode != "none":
            raise ValueError("prefix probability policy requires tail_extension_mode=none")
        if candidate_policy == "prefix-prob-adaptive":
            if not isinstance(latency_model, Mapping) or round_started is None:
                raise ValueError("adaptive policy requires latency_model and round_started")
            validate_latency_model(latency_model)
    max_candidates = _optional_positive_limit(max_candidates, name="max_candidates")

    retrieval_diagnostics = {}
    raw_candidates = find_edit_bridge_candidates(
        source_spans, confirmed, draft,
        draft_logprobs=draft_logprobs,
        bridge_depths=bridge_depths,
        ngram_sizes=ngram_sizes,
        source_tail_tokens=source_tail_tokens,
        source_index=source_index,
        max_occurrences_per_query=max_occurrences_per_query,
        max_candidates=None,
        retrieval_diagnostics=retrieval_diagnostics,
        ngram_strategy=ngram_strategy,
        tail_cap_table=tail_cap_table)
    if candidate_policy.startswith("prefix-prob-"):
        first_result = _build_prefix_policy_tree(
            raw_candidates, confirmed[-1], draft, draft_logprobs,
            node_budget=node_budget, max_candidates=max_candidates,
            policy=candidate_policy, prefix_model=prefix_model,
            latency_model=latency_model, round_started=round_started,
            remaining_tokens=remaining_tokens,
            rank_without_probability=rank_without_probability,
            retrieval_started=retrieval_started,
            retrieval_diagnostics=retrieval_diagnostics,
            context_length=len(confirmed) - 1,
        )
        if (ngram_strategy != "conditional" or first_result.candidates or
                not any(len(row.selected_ngram_sizes) == 1
                        for row in first_result.retrieval_by_depth)):
            return first_result
        # A zero-source tree can still benefit from the next shorter match.
        # This retry is measured in the same round and uses the same caps.
        retry_diagnostics = {}
        retry_candidates = find_edit_bridge_candidates(
            source_spans, confirmed, draft,
            draft_logprobs=draft_logprobs,
            bridge_depths=bridge_depths,
            ngram_sizes=ngram_sizes,
            source_tail_tokens=source_tail_tokens,
            source_index=source_index,
            max_occurrences_per_query=max_occurrences_per_query,
            retrieval_diagnostics=retry_diagnostics,
            ngram_strategy="two",
            tail_cap_table=tail_cap_table)
        retry_result = _build_prefix_policy_tree(
            retry_candidates, confirmed[-1], draft, draft_logprobs,
            node_budget=node_budget, max_candidates=max_candidates,
            policy=candidate_policy, prefix_model=prefix_model,
            latency_model=latency_model, round_started=round_started,
            remaining_tokens=remaining_tokens,
            rank_without_probability=rank_without_probability,
            retrieval_started=retrieval_started,
            retrieval_diagnostics=retry_diagnostics,
            context_length=len(confirmed) - 1,
        )
        retry_result.candidate_policy_diagnostics["conditional_zero_source_retry"] = True
        return replace(
            retry_result,
            source_lookup_seconds=(first_result.source_lookup_seconds +
                                   retry_result.source_lookup_seconds),
            source_tree_seconds=(first_result.source_tree_seconds +
                                 retry_result.source_tree_seconds),
        )
    tree_started = perf_counter()
    grouped_started = perf_counter()
    all_groups = _group_candidates_by_path(raw_candidates)
    ranking_seconds = perf_counter() - grouped_started
    query_candidates: dict[tuple[int, tuple[int, ...]], list[BridgeCandidate]] = {}
    for candidate in raw_candidates:
        key = (candidate.bridge_depth, candidate.occurrence_id.matched_token_ids)
        query_candidates.setdefault(key, []).append(candidate)
    query_candidates = {key: tuple(items) for key, items in query_candidates.items()}
    support_cache: dict[BridgeCandidate, tuple[int, tuple[int, ...]]] = {}

    def support(candidate):
        if candidate not in support_cache:
            support_cache[candidate] = _retained_prefix_support(
                candidate, query_candidates)
        return support_cache[candidate]

    tokens = [baseline[0]]
    parents = [-1]
    edges = {}

    def insert(path):
        parent = 0
        nodes = [0]
        complete = True
        reused_nodes = 0
        new_nodes = 0
        for token in path[1:]:
            key = (parent, token)
            node = edges.get(key)
            if node is None:
                if len(tokens) >= node_budget:
                    complete = False
                    break
                node = len(tokens)
                edges[key] = node
                tokens.append(token)
                parents.append(parent)
                new_nodes += 1
            else:
                reused_nodes += 1
            nodes.append(node)
            parent = node
        return tuple(nodes), complete, reused_nodes, new_nodes

    baseline_nodes, complete, _, _ = insert(baseline)
    if not complete:  # Guarded by the node_budget check above.
        raise AssertionError("baseline path was unexpectedly truncated")
    candidates = []
    candidate_nodes = []
    candidate_insertions = []
    candidate_provenance = []
    truncated = False
    selected_by_depth: dict[str, int] = {}
    score_details = []
    planned_new_nodes = 0
    actual_new_nodes = 0
    truncated_paths = 0

    def add_candidate(candidate, sources, *, planned, score=None, q=None):
        nonlocal truncated, planned_new_nodes, actual_new_nodes, truncated_paths
        denominator, counts = (
            (0, ()) if candidate_policy == "legacy" else support(candidate))
        nodes, complete, reused_nodes, new_nodes = insert(candidate.path_token_ids)
        if planned != new_nodes:
            raise AssertionError("projected and actual trie node costs disagree")
        candidates.append(candidate)
        candidate_nodes.append(nodes)
        candidate_insertions.append(BridgeCandidateInsertion(
            reused_nodes=reused_nodes,
            new_nodes=new_nodes,
            truncated=not complete,
            planned_new_nodes=planned,
            score=score,
            support_counts=counts,
            query_retained_occurrences=denominator,
            path_occurrence_count=len(sources),
        ))
        candidate_provenance.append(sources)
        planned_new_nodes += planned
        actual_new_nodes += new_nodes
        if new_nodes:
            depth = str(candidate.bridge_depth)
            selected_by_depth[depth] = selected_by_depth.get(depth, 0) + 1
        truncated_paths += int(not complete)
        truncated |= not complete
        if candidate_policy == "path-score-top2":
            score_details.append({
                "bridge_depth": candidate.bridge_depth,
                "match_length": candidate.match_length,
                "score": score,
                "estimated_acceptance": q,
                "planned_new_nodes": planned,
                "actual_new_nodes": new_nodes,
            })

    if candidate_policy == "legacy":
        retained = (raw_candidates if max_candidates is None else
                    raw_candidates[:max_candidates])
        for candidate in retained:
            projected, _, _ = _project_path_nodes(
                candidate.path_token_ids, edges, node_budget - len(tokens))
            # Preserve legacy provenance and insertion order exactly, including
            # zero-cost and truncated occurrences.
            add_candidate(candidate, (candidate,), planned=len(projected))
        before_cap = retrieval_diagnostics["candidate_count_before_cap"]
    else:
        before_cap = len(all_groups)
        if candidate_policy == "path-score-top2":
            remaining = list(all_groups)
            while remaining and len(tokens) < node_budget:
                if max_candidates is not None and len(candidates) >= max_candidates:
                    break
                scan_started = perf_counter()
                best = None
                best_index = None
                for index, (candidate, sources) in enumerate(remaining):
                    if selected_by_depth.get(str(candidate.bridge_depth), 0) >= 2:
                        continue
                    new_edges, _, _ = _project_path_nodes(
                        candidate.path_token_ids, edges, node_budget - len(tokens))
                    if not new_edges:
                        continue
                    denominator, counts = support(candidate)
                    score, q = _score_candidate(
                        candidate, new_edges, denominator, counts,
                        candidate_calibration)
                    if best is None or score > best[0]:
                        best = (score, q, len(new_edges), candidate, sources)
                        best_index = index
                ranking_seconds += perf_counter() - scan_started
                if best is None:
                    break
                score, q, planned, candidate, sources = best
                add_candidate(candidate, sources, planned=planned, score=score, q=q)
                remaining.pop(best_index)
        else:
            # Fixed legacy ranking, with the cap and depth quota charged only
            # to distinct paths that actually create trie nodes.
            for candidate, sources in all_groups:
                if len(tokens) >= node_budget:
                    break
                if max_candidates is not None and len(candidates) >= max_candidates:
                    break
                if (candidate_policy == "path-dedup-top2" and
                        selected_by_depth.get(str(candidate.bridge_depth), 0) >= 2):
                    continue
                check_started = perf_counter()
                new_edges, _, _ = _project_path_nodes(
                    candidate.path_token_ids, edges, node_budget - len(tokens))
                ranking_seconds += perf_counter() - check_started
                if not new_edges:
                    continue
                add_candidate(candidate, sources, planned=len(new_edges))

    base_tree_nodes = len(tokens)
    extension_nodes = []
    extension_13_16_nodes = []
    extension_17_20_nodes = []
    extension_paths = list(candidate_nodes)
    extension_items = []
    extension_source_available = 0
    extension_requested = 0
    extension_reused = 0
    extension_truncated_paths = 0
    if tail_extension_mode != "none":
        span_by_id = {span.source_id: span for span in _validated_spans(source_spans)}
        for rank, (candidate, base_nodes) in enumerate(zip(candidates, candidate_nodes)):
            if (tail_extension_mode == "focused" and
                    (candidate.bridge_depth != 8 or candidate.match_length != 12)):
                continue
            # A partially inserted base path has no valid tail from which to
            # extend.  The base trie and its node numbering remain untouched.
            if len(base_nodes) != len(candidate.path_token_ids):
                continue
            span = span_by_id[candidate.occurrence_id.source_id]
            start = candidate.continuation_start + len(candidate.continuation_token_ids)
            available = len(span.token_ids) - start
            if available <= 0:
                continue
            requested = min(available, tail_extension_length - len(candidate.continuation_token_ids))
            if requested <= 0:
                continue
            extension_source_available += available
            extension_requested += requested
            path_nodes = list(base_nodes)
            parent = base_nodes[-1]
            added = 0
            reused = 0
            for offset, token in enumerate(span.token_ids[start:start + requested], start=1):
                node = edges.get((parent, token))
                if node is None:
                    if len(tokens) >= node_budget:
                        break
                    node = len(tokens)
                    edges[(parent, token)] = node
                    tokens.append(token)
                    parents.append(parent)
                    extension_nodes.append(node)
                    suffix_position = len(candidate.continuation_token_ids) + offset
                    if 13 <= suffix_position <= 16:
                        extension_13_16_nodes.append(node)
                    elif 17 <= suffix_position <= 20:
                        extension_17_20_nodes.append(node)
                    added += 1
                else:
                    reused += 1
                path_nodes.append(node)
                parent = node
            extension_paths[rank] = tuple(path_nodes)
            extension_reused += reused
            cut = len(path_nodes) - len(base_nodes) < requested
            extension_truncated_paths += int(cut)
            extension_items.append({
                "candidate_rank": rank,
                "bridge_depth": candidate.bridge_depth,
                "match_length": candidate.match_length,
                "source_available_tokens": available,
                "requested_tokens": requested,
                "added_nodes": added,
                "reused_nodes": reused,
                "truncated_by_capacity": cut,
            })

    extension_diagnostics = {
        "mode": tail_extension_mode,
        "length": tail_extension_length,
        "base_tree_nodes": base_tree_nodes,
        "source_available_tokens": extension_source_available,
        "requested_tokens": extension_requested,
        "added_nodes": len(extension_nodes),
        "reused_nodes": extension_reused,
        "truncated_paths": extension_truncated_paths,
        "items": extension_items,
    }
    tree = FrozenTree(tuple(tokens), tuple(parents))
    source_tree_seconds = perf_counter() - tree_started
    selected_unique = len({candidate.path_token_ids
                           for candidate, insertion in zip(candidates, candidate_insertions)
                           if insertion.new_nodes > 0})
    candidate_cap_truncated = False
    if (max_candidates is not None and len(tokens) < node_budget and
            len(candidates) >= max_candidates):
        if candidate_policy == "legacy":
            remaining_candidates = raw_candidates[max_candidates:]
        else:
            selected_paths = {candidate.path_token_ids for candidate in candidates}
            remaining_candidates = (candidate for candidate, _ in all_groups
                                    if candidate.path_token_ids not in selected_paths)
        for candidate in remaining_candidates:
            if (candidate_policy.endswith("top2") and
                    selected_by_depth.get(str(candidate.bridge_depth), 0) >= 2):
                continue
            new_edges, _, _ = _project_path_nodes(
                candidate.path_token_ids, edges, node_budget - len(tokens))
            if new_edges:
                candidate_cap_truncated = True
                break
    policy_diagnostics = {
        "raw_candidate_count": len(raw_candidates),
        "unique_path_count": len(all_groups),
        "selected_unique_count": selected_unique,
        "selected_by_depth": selected_by_depth,
        "planned_new_nodes": planned_new_nodes,
        "actual_new_nodes": actual_new_nodes,
        "truncated_paths": truncated_paths,
        "ranking_seconds": ranking_seconds,
        "candidate_cap_truncated": candidate_cap_truncated,
        "scores": score_details,
    }
    return BridgeTreeResult(
        tree=tree,
        baseline_path_nodes=baseline_nodes,
        candidates=tuple(candidates),
        candidate_path_nodes=tuple(candidate_nodes),
        truncated=truncated,
        candidate_insertions=tuple(candidate_insertions),
        retrieval_by_depth=tuple(retrieval_diagnostics["retrieval_by_depth"]),
        candidate_count_before_cap=before_cap,
        source_lookup_seconds=retrieval_diagnostics["source_lookup_seconds"],
        source_tree_seconds=source_tree_seconds,
        source_retrieval_seconds=perf_counter() - retrieval_started,
        candidate_policy=candidate_policy,
        raw_candidate_count=len(raw_candidates),
        unique_path_count=len(all_groups),
        candidate_provenance=tuple(candidate_provenance),
        candidate_policy_diagnostics=policy_diagnostics,
        tail_extension_nodes=tuple(extension_nodes),
        tail_extension_path_nodes=tuple(extension_paths),
        tail_extension_13_16_nodes=tuple(extension_13_16_nodes),
        tail_extension_17_20_nodes=tuple(extension_17_20_nodes),
        tail_extension_diagnostics=extension_diagnostics,
    )


def _build_prefix_policy_tree(
        raw_candidates, root, draft, draft_logprobs, *, node_budget,
        max_candidates, policy, prefix_model, latency_model, round_started,
        remaining_tokens, retrieval_started, retrieval_diagnostics,
        context_length, rank_without_probability=False):
    """Select real trie nodes, then rebuild in legacy full-trie order."""
    from .prefix_policy import (full_candidate_trie, materialize,
                                prefix_probabilities, select_full_nodes)

    tree_started = perf_counter()
    retained = (raw_candidates if max_candidates is None else
                raw_candidates[:max_candidates])
    groups = _group_candidates_by_path(retained)
    full = full_candidate_trie(root, draft, draft_logprobs, retained,
                               context_length)
    full["preselection_candidate_count"] = len(retained)
    full["raw_candidate_count"] = len(raw_candidates)
    probabilities, _, _ = prefix_probabilities(full, prefix_model)
    selected, order, expected_by_size, chosen_k = select_full_nodes(
        full, probabilities, node_budget, policy,
        latency_model=latency_model, round_started=round_started,
        remaining_tokens=remaining_tokens,
        rank_without_probability=rank_without_probability)
    tree, mapping = materialize(full, selected)
    baseline = tuple(mapping[node] for node in full["baseline_nodes"])
    baseline_set = set(full["baseline_nodes"])
    owned = set(baseline_set)
    candidates, paths, insertions, provenance = [], [], [], []
    selected_by_depth = {}
    full_paths_by_tokens = {}
    for candidate, path in zip(retained, full["candidate_paths"]):
        full_paths_by_tokens.setdefault(candidate.path_token_ids, path)
    for candidate, sources in groups:
        full_path = full_paths_by_tokens[candidate.path_token_ids]
        prefix = []
        for node in full_path:
            if node not in selected:
                break
            prefix.append(node)
        if not any(node not in baseline_set for node in prefix):
            continue
        newly_owned = sum(node not in owned for node in prefix[1:])
        owned.update(prefix)
        candidates.append(candidate)
        paths.append(tuple(mapping[node] for node in prefix))
        insertions.append(BridgeCandidateInsertion(
            reused_nodes=len(prefix) - 1 - newly_owned,
            new_nodes=newly_owned,
            truncated=len(prefix) < len(full_path),
            planned_new_nodes=newly_owned,
            path_occurrence_count=len(sources),
        ))
        provenance.append(sources)
        if newly_owned:
            depth = str(candidate.bridge_depth)
            selected_by_depth[depth] = selected_by_depth.get(depth, 0) + 1
    if owned != selected:
        raise AssertionError("selected trie nodes lack source provenance")
    elapsed = perf_counter() - round_started if round_started is not None else 0.0
    diagnostics = {
        "raw_candidate_count": len(raw_candidates),
        "unique_path_count": len(groups),
        "selected_unique_count": sum(item.new_nodes > 0 for item in insertions),
        "selected_by_depth": selected_by_depth,
        "planned_new_nodes": len(tree.tokens) - len(baseline),
        "actual_new_nodes": len(tree.tokens) - len(baseline),
        "truncated_paths": sum(item.truncated for item in insertions),
        "ranking_seconds": perf_counter() - tree_started,
        "candidate_cap_truncated": len(retained) < len(raw_candidates),
        "scores": [],
        "frontier_ranking": ("unweighted_frontier" if rank_without_probability
                             else "prefix_probability"),
        "full_trie_nodes": len(full["tokens"]),
        "expected_acceptance": expected_by_size[chosen_k][1],
        "chosen_nodes": len(tree.tokens),
        "available_order_nodes": len(order),
        "preverify_seconds": elapsed,
    }
    return BridgeTreeResult(
        tree=tree,
        baseline_path_nodes=baseline,
        candidates=tuple(candidates),
        candidate_path_nodes=tuple(paths),
        truncated=len(selected) < len(full["tokens"]),
        candidate_insertions=tuple(insertions),
        retrieval_by_depth=tuple(retrieval_diagnostics["retrieval_by_depth"]),
        candidate_count_before_cap=len(raw_candidates),
        source_lookup_seconds=retrieval_diagnostics["source_lookup_seconds"],
        source_tree_seconds=perf_counter() - tree_started,
        source_retrieval_seconds=perf_counter() - retrieval_started,
        candidate_policy=policy,
        raw_candidate_count=len(raw_candidates),
        unique_path_count=len(groups),
        candidate_provenance=tuple(provenance),
        candidate_policy_diagnostics=diagnostics,
        preselection_full_candidate_tree=full,
    )
