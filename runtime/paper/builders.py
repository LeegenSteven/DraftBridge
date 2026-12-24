"""Proposal builders. Target verification/commit is exclusively in generation.py.

RACER and CaDDTree call pinned official algorithms. GraftTAIL and RASD are
explicitly labelled DFlash paper adaptations, not official implementations.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import lru_cache
import heapq
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from model.draft_tree_decoding.tree import FrozenTree


@dataclass(frozen=True)
class PaperProposal:
    tree: FrozenTree
    metadata: dict[str, Any] = field(default_factory=dict)
    bridge_result: Any = None


def chain_tree(root: int, tokens: Sequence[int]) -> FrozenTree:
    values = (int(root), *(int(token) for token in tokens))
    return FrozenTree(values, (-1, *range(len(values)-1)))


def merge_paths(root: int, paths: Iterable[Sequence[int]], node_budget: int,
                protected: Sequence[int] = ()) -> tuple[FrozenTree, tuple[int, ...]]:
    """Insert a protected full chain first, then deterministic bounded trie paths."""
    if node_budget < 1 + len(protected):
        raise ValueError("node budget must preserve the entire native DFlash chain")
    tokens, parents, edges = [int(root)], [-1], {}

    def insert(path):
        if not path or int(path[0]) != int(root):
            raise ValueError("candidate paths must start at the confirmed root")
        previous, result = 0, [0]
        for token in path[1:]:
            key = previous, int(token)
            node = edges.get(key)
            if node is None:
                if len(tokens) >= node_budget:
                    break
                node = len(tokens)
                tokens.append(int(token))
                parents.append(previous)
                edges[key] = node
            result.append(node)
            previous = node
        return tuple(result)

    baseline = insert((root, *protected))
    for path in paths:
        insert(path)
    return FrozenTree(tuple(tokens), tuple(parents)), baseline


def prompt_lookup(confirmed: Sequence[int], spans, *, max_ngram: int = 3,
                  min_ngram: int = 1, tail_tokens: int = 20):
    """PLD: first occurrence of the longest matching suffix, one continuation.

    The pending root belongs to the query but never to the indexed source.
    Matching and continuation always stay inside one explicit source span.
    """
    if not confirmed or not 1 <= min_ngram <= max_ngram or tail_tokens < 1:
        raise ValueError("invalid PLD query or parameters")
    for width in range(min(len(confirmed), max_ngram), min_ngram-1, -1):
        query = tuple(confirmed[-width:])
        for span in spans:
            source = span.token_ids
            for start in range(len(source)-width+1):
                end = start+width
                if source[start:end] == query and end < len(source):
                    tail = tuple(source[end:end+tail_tokens])
                    return tail, {"match_length": width, "match_start": start,
                                  "source_id": repr(span.source_id),
                                  "candidate_count": 1}
    return (), {"match_length": 0, "candidate_count": 0}


def racer_buffer_tree(buffer, root: int, node_budget: int) -> FrozenTree:
    """Lossless conversion of official RACER retrieve-index paths to parents."""
    tokens = tuple(int(x) for x in buffer.tree_candidates)
    if not tokens:
        return chain_tree(root, ())
    if tokens[0] != root or len(tokens) > node_budget:
        raise ValueError("official RACER buffer has invalid root or budget")
    parents = [-1] + [None]*(len(tokens)-1)
    for path in buffer.retrieve_indices:
        previous = None
        for node in path:
            node = int(node)
            if node < 0:
                break  # Native retrieve-index padding.
            if node >= len(tokens):
                raise ValueError("RACER retrieve index exceeds token buffer")
            if previous is None:
                if node != 0:
                    raise ValueError("RACER path must start at node zero")
            elif parents[node] is None:
                parents[node] = previous
            elif parents[node] != previous:
                raise ValueError("RACER node has inconsistent ancestors")
            previous = node
    if any(parent is None for parent in parents):
        raise ValueError("RACER buffer has unreachable nodes")
    tree = FrozenTree(tokens, tuple(parents))
    if tuple(tree.depths()) != tuple(int(x) for x in buffer.position_ids):
        raise ValueError("RACER native position IDs disagree with converted tree")
    return tree


def suffix_draft_tree(draft, root: int, node_budget: int) -> FrozenTree:
    """Official Suffix drafts exclude the target-confirmed root."""
    if len(draft.token_ids) != len(draft.parents):
        raise ValueError("Suffix native tokens/parents are not aligned")
    if len(draft.token_ids)+1 > node_budget:
        raise ValueError("Suffix native draft exceeds configured node budget")
    return FrozenTree((int(root), *(int(x) for x in draft.token_ids)),
                      (-1, *(int(x)+1 for x in draft.parents)))


@lru_cache(maxsize=4)
def load_official_caddtree(vendor_path: str):
    """Compile the exact vendored function AST, avoiding model namespace imports.

    No algorithm rewriting is involved; the official source has unrelated
    model imports incompatible with Spec-Bench's `model` package.
    """
    import numpy as np
    import torch
    source = Path(vendor_path)/"caddtree.py"
    module = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    definitions = [node for node in module.body if isinstance(node, ast.FunctionDef)
                   and node.name == "build_caddtree_tree"]
    if len(definitions) != 1:
        raise ValueError("vendored CaDDTree planner was not found uniquely")
    extracted = ast.Module(body=[ast.ImportFrom(module="__future__", level=0,
        names=[ast.alias(name="annotations")]), definitions[0]], type_ignores=[])
    namespace = {"torch": torch, "np": np, "math": math, "heapq": heapq}
    exec(compile(ast.fix_missing_locations(extracted), str(source), "exec"), namespace)
    return namespace["build_caddtree_tree"]


class MeasuredCaDDCost:
    """Official Cd/Cv protocol with the shared device's measured bilinear fit."""
    def __init__(self, coefficients, draft_seconds):
        if (len(coefficients) != 4 or any(not math.isfinite(float(x)) or x < 0
                                         for x in coefficients) or
                not math.isfinite(float(draft_seconds)) or draft_seconds <= 0):
            raise ValueError("CaDDTree needs measured nonnegative Cv and positive Cd")
        self.coefficients = tuple(float(x) for x in coefficients)
        self.Cd = float(draft_seconds)

    def Cv(self, extra_nodes, context_length):
        a, b, c, d = self.coefficients
        nodes, context = 1+extra_nodes, context_length/6144.0
        return a+b*nodes+c*context+d*nodes*context


def caddtree_proposal(root, full_draft_logits, cost_model, context_length,
                      node_budget, vendor_path):
    if node_budget < 2:
        return chain_tree(root, ()), {"candidate_count": 0}
    planner = load_official_caddtree(str(vendor_path))
    tokens, depths, parents, maps, mask, count = planner(
        full_draft_logits, cost_model, context_length, max_budget=node_budget-1)
    tree = FrozenTree((int(root), *(int(x) for x in tokens.tolist())),
                      tuple(int(x) for x in parents))
    if len(tree.tokens) != count+1 or tuple(tree.depths()[1:]) != tuple(depths.tolist()):
        raise ValueError("CaDDTree native outputs disagree")
    return tree, {"candidate_count": count, "planner": "official_caddtree",
                  "draft_cost_seconds": cost_model.Cd,
                  "verify_cost_coefficients": list(cost_model.coefficients)}


def rasd_dflash_paths(confirmed, spans, row, *, ngram_sizes=tuple(range(12, 2, -1)),
                      retrieval_topk=4, model_topk=4, beam_width=8,
                      max_query_depth=8, tail_tokens=20, source_index=None):
    """RASD's recursive model-expanded retrieval and first-token probability prune.

    DFlash marginal rows replace RASD's autoregressive drafting distributions;
    this compatibility adaptation is reported explicitly in metadata/docs.
    """
    import torch
    if min(retrieval_topk, model_topk, beam_width, tail_tokens) < 1:
        raise ValueError("RASD widths and tail cap must be positive")
    logits = row.full_draft_logits.float()
    top_values, top_ids = torch.topk(logits, min(model_topk, logits.shape[-1]), -1)
    top_lps = (top_values-torch.logsumexp(logits, -1, keepdim=True)).tolist()
    top_ids = top_ids.tolist()
    index_details = source_index.prepare(spans) if source_index is not None else {}
    paths, details = _rasd_paths_from_topk(confirmed, spans, top_ids, top_lps,
        ngram_sizes=ngram_sizes, retrieval_topk=retrieval_topk, model_topk=model_topk,
        beam_width=beam_width, max_query_depth=max_query_depth, tail_tokens=tail_tokens,
        source_index=source_index)
    return paths, {**details, **index_details}


def _rasd_paths_from_topk(confirmed, spans, top_ids, top_lps, *, ngram_sizes,
                          retrieval_topk, model_topk, beam_width, max_query_depth,
                          tail_tokens, source_index=None):
    """Original beam/pruning policy, with either exact index or scan oracle."""
    from .rasd_index import brute_force_continuations
    root, paths, queried, pruned = int(confirmed[-1]), [], 0, 0
    widths = tuple(sorted(set(ngram_sizes), reverse=True))
    maximum_width = max(widths, default=0)
    query_tail = tuple(confirmed[-maximum_width:]) if maximum_width else ()
    frontier = [(0.0, ())]
    for depth in range(min(max_query_depth, len(top_ids))+1):
        next_frontier = []
        for score, prefix in frontier:
            # Every query uses at most maximum_width tokens. Keep that exact
            # suffix instead of copying the entire confirmed prompt per beam.
            query_context = (*query_tail, *prefix)
            hits = []
            for width in widths:
                if width > len(query_context):
                    continue
                queried += 1
                query = tuple(query_context[-width:])
                hits = (source_index.continuations(query, tail_tokens=tail_tokens)
                        if source_index is not None else brute_force_continuations(
                            spans, query, retrieval_topk=retrieval_topk, tail_tokens=tail_tokens))
                if hits:
                    break
            if hits:
                allowed = set(top_ids[depth]) if depth < len(top_ids) else set()
                for continuation in hits:
                    if continuation[0] in allowed:
                        paths.append((root, *prefix, *continuation))
                    else:
                        pruned += 1
                # RASD recurses only if the current query did not match.
                continue
            if depth < min(max_query_depth, len(top_ids)):
                for token, lp in zip(top_ids[depth], top_lps[depth]):
                    next_frontier.append((score+lp, (*prefix, int(token))))
        frontier = sorted(next_frontier, key=lambda item: (-item[0], item[1]))[:beam_width]
        if not frontier:
            break
    return paths, {"candidate_count": len(paths), "query_count": queried,
                   "probability_pruned": pruned,
                   "implementation": "rasd_dflash_paper_adaptation",
                   "retrieval_topk": retrieval_topk, "model_topk": model_topk,
                   "beam_width": beam_width}
