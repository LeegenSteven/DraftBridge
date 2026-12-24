import os
import json
from pathlib import Path
import sys
import time
from contextlib import contextmanager

import torch

from .tree import FrozenTree


def load_upstream():
    root = Path(os.environ.get('DTD_ROOT', Path(__file__).resolve().parents[2]))
    path = root/'third_party/EAGLE'
    if not (path/'eagle/model/ea_model.py').exists():
        raise RuntimeError('Set DTD_ROOT to the project containing pinned third_party sources')
    sys.path.insert(0, str(path))
    from eagle.model.ea_model import EaModel
    return EaModel


@contextmanager
def measured(stats, name):
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        stats[name] += time.perf_counter() - start


class EagleBackend:
    def __init__(self, config):
        self.cfg = config
        sync_chunk = config.get('draft_sync_chunk_size', 0)
        if type(sync_chunk) is not int or sync_chunk < 0:
            raise ValueError('draft_sync_chunk_size must be a nonnegative integer')
        if type(config.get('prefill_last_logits_only', False)) is not bool:
            raise ValueError('prefill_last_logits_only must be boolean')
        self.numerical_backend = config.get('numerical_backend', 'upstream')
        if self.numerical_backend not in ('upstream', 'invariant_bf16_v1'):
            raise ValueError('Unknown numerical_backend: '+str(self.numerical_backend))
        torch.manual_seed(config.get('seed', 1234))
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = config.get('allow_bf16_reduced_precision_reduction', False)
        torch.backends.cuda.matmul.allow_tf32 = False
        EaModel = load_upstream()
        import eagle.model.ea_model as upstream_module
        original_tokenizer = upstream_module.AutoTokenizer
        tokenizer_config = json.loads((Path(config['target'])/'tokenizer_config.json').read_text())
        # This pinned mirror names the abstract slow tokenizer but ships tokenizer.json.
        # Scope the loader override to EAGLE's module; every baseline shares this tokenizer.
        class JsonTokenizerLoader:
            @staticmethod
            def from_pretrained(path, **kwargs):
                kwargs.update(use_fast=True, local_files_only=True)
                return original_tokenizer.from_pretrained(path, **kwargs)
        try:
            if tokenizer_config.get('tokenizer_class') == 'PreTrainedTokenizer':
                upstream_module.AutoTokenizer = JsonTokenizerLoader
            self.model = EaModel.from_pretrained(
                base_model_path=config['target'], ea_model_path=config['drafter'],
                total_token=config.get('tree_nodes', 60), depth=config.get('depth', 7),
                top_k=config.get('top_k', 10), torch_dtype=torch.bfloat16,
                device_map={'': 'cuda:0'}, low_cpu_mem_usage=True, local_files_only=True)
        finally:
            upstream_module.AutoTokenizer = original_tokenizer
        self.model.eval()
        self.draft_load_audit = getattr(self.model, 'draft_load_audit', None)
        if self.draft_load_audit is None:
            raise RuntimeError('Pinned EAGLE loader must export its actual weight-load audit')
        self.draft_rope_policy = {'id': 'legacy'}
        rope_policy = config.get('draft_rope_policy', 'legacy')
        if rope_policy == 'fp32_cache_v1':
            from .draft_rope import install_stable_draft_rope
            self.draft_rope_policy = install_stable_draft_rope(
                self.model.ea_layer, config.get('max_context', 2048)+config.get('tree_nodes', 60))
        elif rope_policy != 'legacy':
            raise ValueError('Unknown drafter RoPE policy')
        self.tokenizer = self.model.get_tokenizer()
        self.device = self.model.base_model.device
        self.invariant_target = None
        self.numerical_policy = {'id': 'upstream', 'reference': 'pinned PyTorch/cuBLAS BF16 AR'}
        if self.numerical_backend == 'invariant_bf16_v1':
            from .invariant_target import InvariantLlamaTarget
            self.invariant_target = InvariantLlamaTarget(self.model.base_model, config.get('max_context', 2048))
            self.numerical_policy = self.invariant_target.policy
        from eagle.model.kv_cache import initialize_past_key_values
        self.capacity = config.get('max_context', 2048) + config.get('tree_nodes', 60)
        self.kv, self.data, self.lengths = initialize_past_key_values(self.model.base_model, self.capacity)
        self.expand_calls = 0
        self.queue = []
        self.last_hidden = None
        self._reset_feature_queue_stats()

    @property
    def target_length(self):
        values = self.lengths.tolist()
        assert min(values) == max(values), 'Unequal target KV lengths'
        return values[0]

    @property
    def draft_length(self):
        kv = self.model.ea_layer.stable_kv
        return 0 if kv is None else kv[0][0].shape[2]

    def reset(self):
        self.lengths.zero_()
        self.model.base_model.model.tree_mask = None
        self.model.ea_layer.reset_kv()
        self.model.ea_layer.reset()
        self.queue = []
        self.last_hidden = None
        self._reset_feature_queue_stats()

    def _reset_feature_queue_stats(self):
        self._feature_queue_stats = dict(feature_queue_tokens=0, feature_queue_bytes=0,
            feature_queue_peak_tokens=0, feature_queue_peak_bytes=0,
            feature_queue_peak_segments=0)

    def _refresh_feature_queue_stats(self):
        # Tensor metadata only: no device reads, allocator query or CUDA sync.
        if not hasattr(self, '_feature_queue_stats'):
            self._reset_feature_queue_stats()
        values = self._feature_queue_stats
        values['feature_queue_tokens'] = sum(x.shape[1] for x in self.queue)
        values['feature_queue_bytes'] = sum(x.numel()*x.element_size() for x in self.queue)
        for name in ('tokens', 'bytes'):
            values['feature_queue_peak_'+name] = max(values['feature_queue_peak_'+name],
                values['feature_queue_'+name])
        values['feature_queue_peak_segments'] = max(values['feature_queue_peak_segments'], len(self.queue))

    def _append_features(self, features):
        if not hasattr(self, '_feature_queue_stats'):
            self._refresh_feature_queue_stats()
        self.queue.append(features)
        values = self._feature_queue_stats
        values['feature_queue_tokens'] += features.shape[1]
        values['feature_queue_bytes'] += features.numel()*features.element_size()
        for name in ('tokens', 'bytes'):
            values['feature_queue_peak_'+name] = max(values['feature_queue_peak_'+name],
                values['feature_queue_'+name])
        values['feature_queue_peak_segments'] = max(values['feature_queue_peak_segments'], len(self.queue))

    def clear_feature_queue(self):
        self.queue.clear()
        if hasattr(self, '_feature_queue_stats'):
            self._feature_queue_stats['feature_queue_tokens'] = 0
            self._feature_queue_stats['feature_queue_bytes'] = 0

    def feature_queue_stats(self):
        """Retained tensor logical bytes, excluding temporary cat and model workspaces."""
        self._refresh_feature_queue_stats()
        return dict(self._feature_queue_stats)

    @torch.no_grad()
    def prefill(self, ids, collect_features=True):
        self.reset()
        invariant = getattr(self, 'invariant_target', None)
        target = self.model if invariant is None else invariant
        options = {}
        if invariant is not None and getattr(self, 'cfg', {}).get('prefill_last_logits_only', False):
            options['last_logits_only'] = True
        outputs, logits, _ = target(ids, past_key_values=self.kv, output_orig=True, **options)
        if collect_features:
            self._append_features(torch.cat(outputs['hidden_states'], dim=-1))
        return int(logits[0, -1].argmax())

    @torch.no_grad()
    def sync_prefix(self, context_with_pending, *, end_position=None):
        s, target_end = self.draft_length, self.target_length
        n = target_end if end_position is None else end_position
        if type(n) is not int or not s <= n <= target_end:
            raise ValueError('Sync end_position must be between draft and target KV lengths')
        if s == n:
            assert self.last_hidden is not None
            if n == target_end:
                assert not self.queue
            return 0
        assert sum(x.shape[1] for x in self.queue) == target_end-s
        if context_with_pending.ndim != 2 or context_with_pending.shape[0] != 1:
            raise ValueError('Sync context must contain one request')
        if context_with_pending.shape[1] < n+1:
            raise ValueError('Sync context is missing the next-token alignment endpoint')
        # Consume exactly this logical call's feature prefix. In particular, a
        # deferred prompt sync must not consume features from later cache hits.
        remaining, consumed, tail = n-s, [], []
        for part in self.queue:
            if remaining == 0:
                tail.append(part)
            elif part.shape[1] <= remaining:
                consumed.append(part)
                remaining -= part.shape[1]
            else:
                consumed.append(part[:, :remaining])
                # Do not retain a whole prompt/tree allocation through a tiny tail.
                tail.append(part[:, remaining:].clone())
                remaining = 0
        assert remaining == 0
        features = torch.cat(consumed, dim=1)
        assert features.shape[1] == n-s, (features.shape, s, n)
        tokens = context_with_pending[:, s+1:n+1]
        assert tokens.shape[1] == n-s
        layer = self.model.ea_layer
        layer.reset()
        # Bound the drafter's dense attention query dimension. Each feature g_i
        # still pairs with token x_(i+1), and every chunk sees all preceding KV.
        # This affects proposal numerics, so the configured chunk size is shared
        # by all methods and recorded with the correctness audit.
        chunk = getattr(self, 'cfg', {}).get('draft_sync_chunk_size', 0) or (n-s)
        for start in range(0, n-s, chunk):
            stop = min(start+chunk, n-s)
            out, past = layer(features[:, start:stop],
                              input_ids=tokens[:, start:stop].to(features.device),
                              past_key_values=layer.stable_kv, use_cache=True)
            layer.stable_kv = past
            self.last_hidden = out[:, -1]
            assert self.draft_length == s+stop
        self.queue[:] = tail
        self._refresh_feature_queue_stats()
        assert self.draft_length == n
        return n-s

    @torch.no_grad()
    def expand_tree(self, pending, *, with_scores=False):
        from ._expansion import expand_from_synced
        assert self.draft_length == self.target_length
        assert not self.queue
        self.expand_calls += 1
        packed = expand_from_synced(self.model.ea_layer, self.last_hidden,
                                    torch.tensor([pending], device=self.device), self.target_length, with_scores)
        tokens, _, _, _, parents = packed[:5]
        tree = FrozenTree(tuple(tokens[0].tolist()), tuple(parents))
        return (tree, packed[5]) if with_scores else tree

    @torch.no_grad()
    def verify(self, tree, collect_features=True):
        old_length = self.target_length
        assert old_length + len(tree.tokens) <= self.capacity
        invariant = getattr(self, 'invariant_target', None)
        if invariant is None:
            tokens, mask, depth, retrieve = tree.buffers(self.device)
            self.model.base_model.model.tree_mask = mask if len(tree.tokens) > 1 else None
            outputs, logits, _ = self.model(tokens, past_key_values=self.kv,
                                            position_ids=(depth+old_length)[None], output_orig=True)
        else:
            tokens = torch.tensor([tree.tokens], device=self.device, dtype=torch.long)
            self.model.base_model.model.tree_mask = None
            outputs, logits, _ = invariant(tokens, past_key_values=self.kv, tree=tree, output_orig=True)
        features = torch.cat(outputs['hidden_states'], dim=-1) if collect_features else None
        return logits[0], features

    @torch.no_grad()
    def commit(self, path, features, old_length):
        # AR and strict serial verification already wrote the accepted KV in place.
        # A contiguous tree path also needs no gather, even with trailing branches.
        contiguous = list(path) == list(range(len(path)))
        if not contiguous:
            select = torch.tensor(path, device=self.device) + old_length
            for data in self.data:
                accepted = data.index_select(-2, select.to(data.device))
                data[..., old_length:old_length+len(path), :].copy_(accepted)
        self.lengths.fill_(old_length + len(path))
        if features is not None:
            if contiguous and features.shape[1] == len(path):
                self._append_features(features)
            else:
                # Copy a subset so a small accepted path cannot retain a full tree buffer.
                select_features = torch.tensor(path, device=features.device)
                self._append_features(features.index_select(1, select_features))
        self.model.base_model.model.tree_mask = None

    @torch.no_grad()
    def serial_accept(self, tree, old_length, limit, stops, collect_features=True):
        """Walk a proposal using AR-sized forwards, with canonical KV at every step.

        Call directly to avoid a discarded parallel verification. The optional legacy
        probe may call this after a tree forward; its temporary KV is overwritten.
        This remains a serial reference mode, not a parallel speedup claim.
        """
        self.lengths.fill_(old_length)
        self.model.base_model.model.tree_mask = None
        children, path, node = tree.children(), [], 0
        while True:
            token = tree.tokens[node]
            position = self.target_length
            logits, features = self.verify(FrozenTree((token,), (-1,)), collect_features)
            pending = int(logits[0].argmax())
            self.commit([0], features, position)
            path.append(node)
            if len(path) >= limit or token in stops:
                break
            next_node = next((i for i in children[node] if tree.tokens[i] == pending), None)
            if next_node is None:
                break
            node = next_node
        return path, pending
