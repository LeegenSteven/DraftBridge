"""Pure-CPU source-anchor preparation for n-gram-conditioned DFlash."""

from .bridge import (
    BridgeCandidate,
    BridgeTreeResult,
    build_edit_bridge_tree,
    find_edit_bridge_candidates,
)
from .conditioning import AnchorBatch, build_anchor_rows
from .retrieval import retrieve_confirmed_prefix_anchors
from .source_index import IndexedOccurrence, SourceBridgeIndex, SourceIndexLookup
from .tree_builder import (
    AnchoredCandidate,
    TreeBuildResult,
    materialize_anchored_path,
    merge_candidate_paths,
)
from .types import AnchorHypothesis, OccurrenceId, SourceSpan

__all__ = [
    "AnchorBatch",
    "AnchorHypothesis",
    "BridgeCandidate",
    "BridgeTreeResult",
    "IndexedOccurrence",
    "AnchoredCandidate",
    "OccurrenceId",
    "SourceBridgeIndex",
    "SourceIndexLookup",
    "SourceSpan",
    "TreeBuildResult",
    "build_anchor_rows",
    "build_edit_bridge_tree",
    "find_edit_bridge_candidates",
    "materialize_anchored_path",
    "merge_candidate_paths",
    "retrieve_confirmed_prefix_anchors",
]
