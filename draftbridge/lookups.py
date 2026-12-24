"""Retrieval-swap controls: the host loop stays, only the root query is replaced.

Both propose a single chain on a match and leave the round to the host's own draft on a miss.
"""
import importlib.util
import sys

from . import ROOT
from .bridge import chain


class PldLookup:
    """Prompt lookup: the first occurrence of the longest matching suffix."""

    def __init__(self, prompt, *, max_match, min_match, tail):
        self.max_match, self.min_match, self.tail = max_match, min_match, tail
        self.source = []
        self.first = {width: {} for width in range(min_match, max_match + 1)}
        self.commit(prompt)

    def commit(self, tokens):
        old = len(self.source)
        self.source.extend(int(x) for x in tokens)
        for width, first in self.first.items():
            for start in range(max(0, old - width + 1), len(self.source) - width + 1):
                first.setdefault(tuple(self.source[start:start + width]), start)

    def root_chain(self, pending, remaining, min_match):
        """`min_match` is DraftBridge's gate width and is not used: the hit rule is PLD's."""
        source = self.source
        query = tuple(source[max(0, len(source) - self.max_match + 1):]) + (int(pending),)
        for width in range(min(len(query), self.max_match), self.min_match - 1, -1):
            start = self.first[width].get(query[-width:])
            if start is None or start + width >= len(source):
                continue
            tail = tuple(source[start + width:start + width + min(self.tail, remaining - 1)])
            return (chain(pending, tail), width) if tail else (None, None)
        return None, None


def _dyn_sam():
    name = 'official_dyn_sam'
    if name not in sys.modules:
        path = ROOT / 'third_party/Spec-Bench/model/samd/sam/dyn_sam.py'
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name].DynSAM


class SamLookup:
    """SAM-Decoding's dynamic suffix automaton over the prompt and the committed output."""

    def __init__(self, prompt, *, min_match, length):
        self.min_match, self.length = min_match, length  # the length counts the pending root
        self.sam = _dyn_sam()(length, device='cpu')
        self.commit(prompt)

    def commit(self, tokens):
        self.sam.add_tokens([int(x) for x in tokens])

    def root_chain(self, pending, remaining, min_match):
        """`min_match` is DraftBridge's gate width and is not used: the hit rule is SAM-Decoding's."""
        index, match = self.sam.lookup(int(pending))
        if match < self.min_match:
            return None, None
        end = self.sam.states[self.sam.to_anc(index)].min_endpos
        tail = tuple(self.sam.input_ids[end + 1:end + self.length][:remaining - 1])
        return (chain(pending, tail), match) if tail else (None, None)
