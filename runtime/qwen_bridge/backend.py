"""Qwen backend reusing the frozen draft, verify and commit orchestration."""
import json
from pathlib import Path
import torch
from transformers import AutoModel, AutoModelForCausalLM, DynamicCache
from model.ngram_dflash_ablation.backend import DFlashBridgeBackend
from .cache import allocate
from .target import QwenTreeTarget


class QwenBridgeBackend(DFlashBridgeBackend):
    def __init__(self, config, *, target=None, draft=None, cpu_test=False):
        self.cfg = dict(config)
        self.device = torch.device(self.cfg.get('device', 'cuda:0'))
        if cpu_test:
            if self.device.type != 'cpu' or target is None:
                raise ValueError('CPU tests require an injected small CPU target')
        elif self.device.type != 'cuda':
            raise ValueError('production backend requires CUDA')
        self.load_drafter = bool(self.cfg.get('load_drafter', True))
        self.max_context = int(self.cfg.get('max_context', 16384))
        self.node_budget = int(self.cfg.get('tree_nodes', 60))
        if self.max_context < 1 or self.node_budget < 1:
            raise ValueError('positive context and tree budget required')
        self.capacity = self.max_context + self.node_budget
        torch.manual_seed(self.cfg.get('seed', 1234))
        load = dict(local_files_only=True, torch_dtype=torch.bfloat16,
                    device_map={'': str(self.device)}, low_cpu_mem_usage=True)
        self.target = target if target is not None else AutoModelForCausalLM.from_pretrained(self.cfg['target'], attn_implementation='eager', **load).eval()
        self.draft = draft
        if self.load_drafter and self.draft is None:
            self.draft = AutoModel.from_pretrained(self.cfg['drafter'], trust_remote_code=True,
                                                 attn_implementation='eager', **load).eval()
        self.target_layer_ids = tuple(self.draft.target_layer_ids if self.draft is not None else self.cfg.get('target_layer_ids', [1,9,17,25,33]))
        if self.draft is not None and self.target.config.vocab_size != self.draft.config.vocab_size:
            raise ValueError('target/drafter vocabularies differ')
        self.block_size = int(self.draft.block_size) if self.draft is not None else int(self.cfg.get('native_block_size', 16))
        self.mask_token_id = int(self.draft.mask_token_id) if self.draft is not None else 0
        if self.node_budget < self.block_size or not 0 <= self.mask_token_id < self.target.config.vocab_size:
            raise ValueError('invalid block preservation or mask token')
        self.numerical_backend = self.cfg.get('numerical_backend', 'qwen3_invariant_bf16_v1')
        modes = {'qwen3_eager_bf16_v1': 'eager', 'qwen3_sdpa_bf16_v1': 'sdpa', 'qwen3_invariant_bf16_v1': 'invariant'}
        if self.numerical_backend not in modes:
            raise ValueError('unknown Qwen backend')
        self.kv, self.data, self.lengths = allocate(self.target, self.capacity)
        self.invariant_target = QwenTreeTarget(self.target, self.capacity, self.target_layer_ids, modes[self.numerical_backend]).eval()
        self.sdpa_target = None
        self._DynamicCache = DynamicCache
        self._draft_cache = DynamicCache()
        self.feature_queue, self._hook_handles = [], []
        self._capture = None
        self.proposal_calls = self.draft_calls = 0
        self._last_verify_tree = None
        self.vendor_path = str(Path(__file__).parent)
        self.set_capture_dflash_features(self.cfg.get('capture_dflash_features', self.load_drafter))
