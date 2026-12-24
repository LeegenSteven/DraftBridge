"""DFlash and CaDDTree: one diffusion forward drafts a whole block."""
import json

import torch
from transformers import AutoTokenizer

from paper.builders import MeasuredCaDDCost, caddtree_proposal

from .. import ROOT
from ..bridge import chain
from .target import STOP_IDS


class BlockHost:
    """DFlash verifies the greedy block as a chain. CaDDTree plans a tree over the same logits."""

    def __init__(self, target, host, target_path, drafter_path, capacity, budget):
        cfg = json.loads((ROOT / f'configs/dflash_{target}.json').read_text())
        for key in ('vendor_path', 'caddtree_vendor_path'):
            if key in cfg:
                cfg[key] = str(ROOT / cfg[key])
        cfg.update(target=str(target_path), drafter=str(drafter_path), max_context=capacity, tree_nodes=budget)
        if target == 'qwen':
            from qwen_bridge.backend import QwenBridgeBackend as Backend
        else:
            from model.ngram_dflash_ablation.backend import DFlashBridgeBackend as Backend
        self.backend = Backend(cfg)
        self.name, self.capacity, self.budget = host, capacity, budget
        self.cost = MeasuredCaDDCost(cfg['latency_model']['coefficients'], cfg['draft_cost_seconds'])
        self.planner = cfg['caddtree_vendor_path']
        self.numerical_backend = self.backend.numerical_backend
        self.tokenizer = AutoTokenizer.from_pretrained(target_path, use_fast=True, local_files_only=True)
        self.stops = STOP_IDS[target]
        self.device = self.backend.device

    def begin(self, drafting):
        self.backend.set_capture_dflash_features(drafting)

    def prefill(self, ids):
        return self.backend.prefill(torch.tensor([ids], device=self.device))

    def sync(self, context, pending):
        return 0  # the drafter consumes the queued target features inside its own forward

    def draft(self, context, pending, remaining):
        row = self.backend.draft_row(context + [pending])
        if self.name == 'dflash':
            tree, scores = chain(pending, row.draft_token_ids), [0.]
            for logp in row.draft_logprobs:
                scores.append(scores[-1] + float(logp))
            return tree, scores, 1
        logits = row.full_draft_logits
        tree, _ = caddtree_proposal(pending, logits, self.cost, len(context), self.budget, self.planner)
        positions = torch.tensor([depth - 1 for depth in tree.depths()[1:]], device=logits.device, dtype=torch.long)
        tokens = torch.tensor(tree.tokens[1:], device=logits.device, dtype=torch.long)
        scores = [0.]
        for parent, logp in zip(tree.parents[1:], logits.float().log_softmax(-1)[positions, tokens].tolist()):
            scores.append(scores[parent] + logp)
        return tree, scores, 1

    def verify(self, tree):
        logits, features = self.backend.verify(tree)
        return logits.argmax(-1).tolist(), features

    def commit(self, length, path, features):
        self.backend.commit(path, features, length)

    def committed_length(self):
        return self.backend.target_length
