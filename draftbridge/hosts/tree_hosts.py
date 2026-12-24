"""EAGLE-3, SpS (an independent draft model) and SWIFT (layer skipping)."""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from model.draft_tree_decoding.backend import EagleBackend
from swift_choices import get_choices_list

from .. import ROOT
from ..bridge import FrozenTree
from .target import TargetHost


def branches(root, rows, widths, budget):
    """Siblings at each position of the greedy path, scored by cumulative log-probability."""
    tokens, parents, scores = [root], [-1], [0.]
    parent = 0
    for row, width in zip(rows, widths):
        next_parent = len(tokens)
        for token, score in row[:width]:
            parents.append(parent)
            tokens.append(token)
            scores.append(scores[parent] + score)
        parent = next_parent
    if len(tokens) <= budget:
        return FrozenTree(tuple(tokens), tuple(parents)), scores
    # A child cannot outrank its parent. Index breaks ties in topological order.
    selected = sorted(sorted(range(len(tokens)), key=lambda i: (-scores[i], i))[:budget])
    remap = {old: new for new, old in enumerate(selected)}
    tree = FrozenTree(tuple(tokens[i] for i in selected),
                      tuple(-1 if i == 0 else remap[parents[i]] for i in selected))
    return tree, [scores[i] for i in selected]


class EagleHost(TargetHost):
    def __init__(self, target, target_path, drafter_path, capacity, budget):
        self.drafter_path = drafter_path
        super().__init__(target, target_path, capacity, budget)

    def load_target(self, target, path):
        cfg = json.loads((ROOT / 'configs/eagle3.json').read_text())
        cfg.update(target=str(path), drafter=str(self.drafter_path), max_context=self.capacity,
                   numerical_backend='upstream')
        if cfg['tree_nodes'] != self.budget:
            raise ValueError('EAGLE-3 fills its own tree, so tree_nodes must equal the node budget')
        self.eagle = EagleBackend(cfg)
        return self.eagle.model.base_model, self.eagle.kv, self.eagle.data, self.eagle.lengths

    def begin(self, drafting):
        self.collect = drafting

    def reset(self):
        self.eagle.reset()

    def append_features(self, features):
        self.eagle._append_features(features)

    def sync(self, context, pending):
        return self.eagle.sync_prefix(torch.tensor([context + [pending]], device=self.device))

    def draft(self, context, pending, remaining):
        tree, scores = self.eagle.expand_tree(pending, with_scores=True)
        return tree, scores, 1 + self.eagle.cfg['depth']

    def commit(self, length, path, features):
        self.eagle.commit(path, features, length)


class SpsHost(TargetHost):
    """A small model of the same family drafts a fixed-length greedy chain."""

    def __init__(self, target, target_path, drafter_path, capacity, budget, chain):
        super().__init__(target, target_path, capacity, budget)
        self.chain = chain
        tokenizer = AutoTokenizer.from_pretrained(drafter_path, use_fast=True, local_files_only=True)
        if tokenizer.get_vocab() != self.tokenizer.get_vocab():
            raise ValueError('target and draft model use different token IDs')
        self.small = AutoModelForCausalLM.from_pretrained(
            drafter_path, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, local_files_only=True,
            attn_implementation='sdpa').eval()

    def begin(self, drafting):
        self.cache = DynamicCache()
        self.confirmed = 0   # committed tokens in the draft model's cache
        self.written = []    # drafted tokens behind them

    def _step(self, ids):
        out = self.small(input_ids=torch.tensor([ids], device=self.small.device), past_key_values=self.cache,
                         use_cache=True, logits_to_keep=1)
        self.cache = out.past_key_values
        return out.logits[0, -1]

    def sync(self, context, pending):
        if self.confirmed > len(context) or self.cache.get_seq_length() != self.confirmed + len(self.written):
            raise RuntimeError('Draft KV prefix length is inconsistent')
        tail = context[self.confirmed:]
        shared = 0
        for saved, actual in zip(self.written, tail):
            if saved != actual:
                break
            shared += 1
        self.cache.crop(self.confirmed + shared)
        missing = tail[shared:]
        for i in range(0, len(missing), 2048):
            self._step(missing[i:i + 2048])
        self.confirmed, self.written = len(context), []
        return len(missing)

    def draft(self, context, pending, remaining):
        rows, token = [], pending
        for _ in range(min(self.chain, remaining - 1)):
            logits = self._step([token])
            self.written.append(token)
            token = int(logits.argmax())
            rows.append([(token, float(logits.float().log_softmax(-1).max()))])
        return (*branches(pending, rows, [1] * len(rows), self.budget), len(rows))


class SwiftHost(TargetHost):
    """The target drafts for itself with a fixed set of attention and MLP layers skipped."""
    MAX_DRAFT, STOP = 25, 0.8

    def __init__(self, target, target_path, capacity, budget):
        super().__init__(target, target_path, capacity, budget)
        layers = json.loads((ROOT / 'configs/swift.json').read_text())[target]
        self.skip = frozenset(layers['attention']), frozenset(layers['mlp'])

    def draft(self, context, pending, remaining):
        kv = self.scratch_kv()
        token, rows, confidence = pending, [], []
        for _ in range(min(self.MAX_DRAFT, remaining - 1)):
            _, logits, _ = self.kernel(torch.tensor([[token]], device=self.device), kv, skip=self.skip)
            raw = logits[0, -1]
            # Upstream greedy SWIFT reads its thresholds from a BF16 softmax.
            values, indices = raw.topk(10)
            ids = indices.tolist()
            prob = float(raw.softmax(-1)[indices[0]])
            rows.append(list(zip(ids, raw.float().log_softmax(-1)[indices].tolist())))
            confidence.append(prob)
            token = ids[0]
            if prob < self.STOP:
                break
        widths = [0] * len(rows)
        for choice in get_choices_list(confidence):
            widths[len(choice) - 1] += 1
        return (*branches(pending, rows, widths, self.budget), len(rows))
