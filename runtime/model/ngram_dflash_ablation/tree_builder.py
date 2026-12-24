"""Prefix-trie construction for baseline and source-anchored DFlash paths."""

from dataclasses import dataclass

from model.draft_tree_decoding.tree import FrozenTree

from .types import AnchorHypothesis, SourceSpan, normalize_token_ids


@dataclass(frozen=True, slots=True)
class AnchoredCandidate:
    """DFlash bridge tokens preceding one source anchor."""

    hypothesis: AnchorHypothesis
    bridge_token_ids: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.hypothesis, AnchorHypothesis):
            raise TypeError("hypothesis must be an AnchorHypothesis")
        bridge = normalize_token_ids(
            self.bridge_token_ids, name="AnchoredCandidate.bridge_token_ids")
        expected = self.hypothesis.block_position - 1
        if len(bridge) != expected:
            raise ValueError(
                "bridge length must place the anchor at hypothesis.block_position")
        object.__setattr__(self, "bridge_token_ids", bridge)


@dataclass(frozen=True, slots=True)
class TreeBuildResult:
    tree: FrozenTree
    base_path_nodes: tuple[tuple[int, ...], ...]
    anchor_path_nodes: tuple[tuple[int, ...], ...]
    truncated: bool


def _span_map(source_spans):
    result = {}
    for span in source_spans:
        if not isinstance(span, SourceSpan):
            raise TypeError("source_spans must contain SourceSpan values")
        if span.source_id in result:
            raise ValueError("source_spans must have unique source_id values")
        result[span.source_id] = span
    return result


def materialize_anchored_path(root_token: int, candidate: AnchoredCandidate,
                              source_spans, *, source_tail_tokens: int = 8):
    """Build one path while deriving its tail from the same occurrence.

    Both the matched n-gram and injected anchor are checked against the source
    span before any tail is read. This prevents an anchor from one occurrence
    being combined with another occurrence's continuation.
    """
    if isinstance(root_token, bool) or not isinstance(root_token, int) or root_token < 0:
        raise ValueError("root_token must be a nonnegative integer")
    if not isinstance(candidate, AnchoredCandidate):
        raise TypeError("candidate must be an AnchoredCandidate")
    if (isinstance(source_tail_tokens, bool) or
            not isinstance(source_tail_tokens, int) or source_tail_tokens < 0):
        raise ValueError("source_tail_tokens must be a nonnegative integer")
    spans = _span_map(source_spans)
    hypothesis = candidate.hypothesis
    occurrence = hypothesis.occurrence_id
    span = spans.get(occurrence.source_id)
    if span is None:
        raise ValueError("anchor occurrence refers to an unknown source span")
    match_stop = occurrence.match_start + len(occurrence.matched_token_ids)
    if span.token_ids[occurrence.match_start:match_stop] != occurrence.matched_token_ids:
        raise ValueError("occurrence n-gram no longer matches its source span")
    anchor_stop = hypothesis.source_offset + len(hypothesis.token_ids)
    if span.token_ids[hypothesis.source_offset:anchor_stop] != hypothesis.token_ids:
        raise ValueError("anchor token_ids do not match their occurrence")
    tail = span.token_ids[anchor_stop:anchor_stop + source_tail_tokens]
    return (root_token, *candidate.bridge_token_ids, *hypothesis.token_ids, *tail)


def merge_candidate_paths(root_token: int, base_paths, anchored_candidates,
                          source_spans, *, capacity: int = 60,
                          source_tail_tokens: int = 8) -> TreeBuildResult:
    """Merge complete-root paths into one topological, budgeted prefix trie.

    Baseline paths are inserted first. Anchored paths are materialized from one
    identified source occurrence and then inserted. If the node budget ends in
    the middle of a path, the ancestor-closed prefix remains a valid candidate.
    """
    if isinstance(root_token, bool) or not isinstance(root_token, int) or root_token < 0:
        raise ValueError("root_token must be a nonnegative integer")
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if (isinstance(source_tail_tokens, bool) or
            not isinstance(source_tail_tokens, int) or source_tail_tokens < 0):
        raise ValueError("source_tail_tokens must be a nonnegative integer")
    spans = tuple(source_spans)
    _span_map(spans)
    candidates = tuple(anchored_candidates)
    if any(not isinstance(item, AnchoredCandidate) for item in candidates):
        raise TypeError("anchored_candidates must contain AnchoredCandidate values")

    tokens = [root_token]
    parents = [-1]
    edges = {}
    truncated = False

    def insert(path):
        nonlocal truncated
        normalized = normalize_token_ids(path, name="candidate path")
        if not normalized or normalized[0] != root_token:
            raise ValueError("every candidate path must begin with root_token")
        parent = 0
        nodes = [0]
        for token in normalized[1:]:
            key = (parent, token)
            node = edges.get(key)
            if node is None:
                if len(tokens) >= capacity:
                    truncated = True
                    break
                node = len(tokens)
                edges[key] = node
                tokens.append(token)
                parents.append(parent)
            nodes.append(node)
            parent = node
        if len(nodes) < len(normalized):
            truncated = True
        return tuple(nodes)

    base_nodes = tuple(insert(path) for path in base_paths)
    anchor_nodes = []
    for candidate in candidates:
        path = materialize_anchored_path(
            root_token, candidate, spans, source_tail_tokens=source_tail_tokens)
        anchor_nodes.append(insert(path))
    tree = FrozenTree(tuple(tokens), tuple(parents))
    return TreeBuildResult(tree, base_nodes, tuple(anchor_nodes), truncated)
