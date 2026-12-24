"""CanItEdit round gate evaluated after DFlash drafts and before source query."""

from __future__ import annotations

import math


SCHEMA = "draftbridge_round_gate_v1"
FEATURE_NAMES = ("mean_draft_logprob", "context_tokens", "draft_tokens")


def features(draft_logprobs, context_length, *_unused_prior_history):
    """Only current draft confidence and lengths are exposed at inference."""
    if not draft_logprobs:
        raise ValueError("round gate requires draft confidence")
    values = [float(x) for x in draft_logprobs]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("draft logprob must be finite")
    if context_length < 0:
        raise ValueError("context length must be nonnegative")
    return [sum(values) / len(values), float(context_length), float(len(values))]


def predict(model, values):
    if (model.get("schema") != SCHEMA or
            tuple(model.get("feature_names", ())) != FEATURE_NAMES):
        raise ValueError("round gate schema or feature names differ")
    if len(values) != len(FEATURE_NAMES) or not all(math.isfinite(x) for x in values):
        raise ValueError("invalid round gate features")
    node = model["tree"]
    while "feature" in node:
        index = int(node["feature"])
        node = node["left" if values[index] <= node["threshold"] else "right"]
    return float(node["prediction"])
