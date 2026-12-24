"""Full-prefix probabilities and ancestor-closed node selection for DraftBridge.

The full trie is built before either policy prunes it.  Features contain only
the current prompt, DFlash row, and retrieved source occurrences; reference
tokens are used exclusively by the offline trainer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import math
from time import perf_counter

from model.draft_tree_decoding.tree import FrozenTree


FEATURE_NAMES = (
    "bias", "depth", "dflash", "source", "both", "match_length",
    "bridge_depth", "source_position", "log_source_occurrences",
    "retained_prefix_support", "draft_token_logprob",
    "draft_prefix_logprob", "context_fraction", "source_queries",
)
OTHER_FEATURE_NAMES = ("bias", "parent_depth", "children", "context_fraction")
MODEL_SCHEMA = "draftbridge_prefix_probability_v1"
LATENCY_SCHEMA = "draftbridge_verify_latency_v1"


def _candidate_record(candidate):
    return {
        "path_token_ids": list(candidate.path_token_ids),
        "bridge_depth": candidate.bridge_depth,
        "match_length": candidate.match_length,
        "match_start": candidate.occurrence_id.match_start,
        "source_id": repr(candidate.occurrence_id.source_id),
        "occurrence_rank": candidate.occurrence_rank,
        "match_occurrence_count": candidate.match_occurrence_count,
        "continuation_start": candidate.continuation_start,
        "continuation_token_ids": list(candidate.continuation_token_ids),
        "draft_prefix_logprob": candidate.draft_prefix_logprob,
    }


def full_candidate_trie(root, draft, draft_logprobs, candidates, context_length):
    """Return a deterministic unbudgeted trie and inference-only features."""
    draft = tuple(draft)
    logprobs = tuple(draft_logprobs or (0.0,) * len(draft))
    if len(logprobs) != len(draft):
        raise ValueError("DFlash logprobs must align with its tokens")
    tokens, parents, depths = [int(root)], [-1], [0]
    edges = {}

    def insert(path):
        parent, nodes = 0, [0]
        for token in path[1:]:
            key = (parent, int(token))
            node = edges.get(key)
            if node is None:
                node = len(tokens)
                edges[key] = node
                tokens.append(int(token))
                parents.append(parent)
                depths.append(depths[parent] + 1)
            nodes.append(node)
            parent = node
        return tuple(nodes)

    baseline = insert((root, *draft))
    paths = tuple(insert(candidate.path_token_ids) for candidate in candidates)
    meta = [dict(source_count=0, match_length=0, bridge_depth=0,
                 source_position=0, support=0.0, prefix_logprob=-20.0,
                 queries=set()) for _ in tokens]
    same_query = defaultdict(list)
    for candidate in candidates:
        same_query[(candidate.bridge_depth,
                    candidate.occurrence_id.matched_token_ids)].append(candidate)
    prefix_counts = {}
    for query, group in same_query.items():
        counts = Counter()
        for candidate in group:
            for j in range(1, len(candidate.continuation_token_ids) + 1):
                counts[candidate.continuation_token_ids[:j]] += 1
        prefix_counts[query] = counts
    for candidate, path in zip(candidates, paths):
        query = (candidate.bridge_depth,
                 candidate.occurrence_id.matched_token_ids)
        group = same_query[query]
        for node in path[1:]:
            item = meta[node]
            item["source_count"] += 1
            item["queries"].add(query)
            item["match_length"] = max(item["match_length"], candidate.match_length)
            item["bridge_depth"] = max(item["bridge_depth"], candidate.bridge_depth)
            if candidate.draft_prefix_logprob is not None:
                item["prefix_logprob"] = max(
                    item["prefix_logprob"], candidate.draft_prefix_logprob)
        for j, node in enumerate(path[candidate.bridge_depth + 1:], 1):
            item = meta[node]
            item["source_position"] = (j if item["source_position"] == 0
                                       else min(j, item["source_position"]))
            support = prefix_counts[query][candidate.continuation_token_ids[:j]]
            item["support"] = max(item["support"], support / len(group))

    baseline_set = set(baseline)
    prefix_sum = 0.0
    baseline_logprobs = {0: (0.0, 0.0)}
    for j, node in enumerate(baseline[1:]):
        prefix_sum += logprobs[j]
        baseline_logprobs[node] = (logprobs[j], prefix_sum)
    features = []
    for node, item in enumerate(meta):
        token_lp, prefix_lp = baseline_logprobs.get(
            node, (-20.0, item["prefix_logprob"]))
        source = bool(item["source_count"])
        dflash = node in baseline_set and node != 0
        features.append((
            1.0, float(depths[node]), float(dflash), float(source),
            float(dflash and source), float(item["match_length"]),
            float(item["bridge_depth"]), float(item["source_position"]),
            math.log1p(item["source_count"]), float(item["support"]),
            float(token_lp), float(prefix_lp),
            float(context_length) / 6144.0, float(len(item["queries"])),
        ))
    children = [[] for _ in tokens]
    for node, parent in enumerate(parents[1:], 1):
        children[parent].append(node)
    other_features = tuple((1.0, float(depths[node]), float(len(children[node])),
                            float(context_length) / 6144.0)
                           for node in range(len(tokens)))
    return {
        "tokens": tuple(tokens), "parents": tuple(parents),
        "baseline_nodes": baseline, "candidate_paths": paths,
        "features": tuple(features), "other_features": other_features,
        "candidate_pool": tuple(_candidate_record(item) for item in candidates),
        "context_length": int(context_length),
    }


def validate_model(model):
    if (model.get("schema") != MODEL_SCHEMA or
            tuple(model.get("feature_names", ())) != FEATURE_NAMES or
            tuple(model.get("other_feature_names", ())) != OTHER_FEATURE_NAMES):
        raise ValueError("prefix model schema or feature names differ")
    for prefix, length in (("edge", len(FEATURE_NAMES)),
                           ("other", len(OTHER_FEATURE_NAMES))):
        for field in ("mean", "scale", "weights"):
            values = model.get(f"{prefix}_{field}")
            if (not isinstance(values, list) or len(values) != length or
                    any(not isinstance(v, (int, float)) or
                        not math.isfinite(v) for v in values)):
                raise ValueError(f"invalid prefix model {prefix}_{field}")
        if any(v <= 0 for v in model[f"{prefix}_scale"]):
            raise ValueError("prefix feature scale must be positive")
    return model


def validate_latency_model(model):
    if model.get("schema") != LATENCY_SCHEMA:
        raise ValueError("latency model schema differs")
    coefficients = model.get("coefficients")
    if (not isinstance(coefficients, list) or len(coefficients) != 4 or
            any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                for v in coefficients)):
        raise ValueError("latency model needs four nonnegative coefficients")
    return model


def _linear(values, mean, scale, weights):
    return sum((v - m) / s * w for v, m, s, w in
               zip(values, mean, scale, weights))


def prefix_probabilities(full, model):
    """Normalize over every full-trie child and OTHER before selection."""
    validate_model(model)
    children = [[] for _ in full["tokens"]]
    for node, parent in enumerate(full["parents"][1:], 1):
        children[parent].append(node)
    probability = [0.0] * len(children)
    conditional = [0.0] * len(children)
    other_probability = [1.0] * len(children)
    probability[0] = 1.0
    for parent, siblings in enumerate(children):
        if not siblings:
            continue
        other_logit = _linear(
            full["other_features"][parent], model["other_mean"],
            model["other_scale"], model["other_weights"])
        logits = [_linear(full["features"][node], model["edge_mean"],
                          model["edge_scale"], model["edge_weights"])
                  for node in siblings]
        maximum = max(other_logit, *logits)
        exp_other = math.exp(other_logit - maximum)
        exp_children = [math.exp(value - maximum) for value in logits]
        denominator = exp_other + sum(exp_children)
        other_probability[parent] = exp_other / denominator
        for node, numerator in zip(siblings, exp_children):
            conditional[node] = numerator / denominator
            probability[node] = probability[parent] * conditional[node]
    return tuple(probability), tuple(conditional), tuple(other_probability)


def greedy_frontier(full, probability, capacity, *, rank_without_probability=False):
    """Order optional nodes by full-prefix probability, retaining ancestors."""
    mandatory = set(full["baseline_nodes"])
    if capacity < len(mandatory):
        raise ValueError("capacity cannot remove DFlash baseline nodes")
    children = [[] for _ in full["tokens"]]
    for node, parent in enumerate(full["parents"][1:], 1):
        children[parent].append(node)
    heap = []
    for parent in mandatory:
        for child in children[parent]:
            if child not in mandatory:
                heapq.heappush(heap, (-1.0 if rank_without_probability else
                                     -probability[child], child))
    order = []
    while heap and len(mandatory) + len(order) < capacity:
        _, node = heapq.heappop(heap)
        order.append(node)
        for child in children[node]:
            heapq.heappush(heap, (-1.0 if rank_without_probability else
                                 -probability[child], child))
    return tuple(order)


def verify_latency(model, nodes, context_length):
    a, b, c, d = validate_latency_model(model)["coefficients"]
    context = context_length / 6144.0
    return a + b * nodes + c * context + d * nodes * context


def select_full_nodes(full, probability, capacity, policy, latency_model=None,
                      elapsed_round=0.0, round_started=None,
                      remaining_tokens=None, rank_without_probability=False):
    # The no-prefix-weight ablation changes ranking only. The same frozen
    # probabilities still estimate benefit when choosing adaptive tree size.
    order = greedy_frontier(full, probability, capacity,
                            rank_without_probability=rank_without_probability)
    if round_started is not None:
        elapsed_round = perf_counter() - round_started
    mandatory = set(full["baseline_nodes"])
    score = 1.0 + sum(
        probability[node] for node in mandatory
        if node != 0 and (remaining_tokens is None or
                          _depth(full["parents"], node) < remaining_tokens))
    best_k, best_ratio = 0, -math.inf
    expected_by_size = [(len(mandatory), score)]
    if policy == "prefix-prob-adaptive":
        if latency_model is None or elapsed_round <= 0:
            raise ValueError("adaptive policy requires latency model and elapsed time")
        best_ratio = score / (elapsed_round + verify_latency(
            latency_model, len(mandatory), full["context_length"]))
    for k, node in enumerate(order, 1):
        if remaining_tokens is None or _depth(full["parents"], node) < remaining_tokens:
            score += probability[node]
        expected_by_size.append((len(mandatory) + k, score))
        if policy == "prefix-prob-adaptive":
            ratio = score / (elapsed_round + verify_latency(
                latency_model, len(mandatory) + k, full["context_length"]))
            if ratio > best_ratio + 1e-12:
                best_k, best_ratio = k, ratio
    if policy == "prefix-prob-global":
        best_k = len(order)
    selected = mandatory | set(order[:best_k])
    return selected, order, tuple(expected_by_size), best_k


def _depth(parents, node):
    depth = 0
    while node:
        depth += 1
        node = parents[node]
    return depth


def materialize(full, selected):
    kept = tuple(node for node in range(len(full["tokens"])) if node in selected)
    mapping = {node: rank for rank, node in enumerate(kept)}
    tree = FrozenTree(
        tuple(full["tokens"][node] for node in kept),
        tuple(-1 if node == 0 else mapping[full["parents"][node]]
              for node in kept),
    )
    return tree, mapping
