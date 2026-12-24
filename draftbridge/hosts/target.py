"""Target weights, committed KV cache and tree verification for EAGLE-3, SpS and SWIFT."""
import os

import torch
from transformers import AutoTokenizer

from eagle.model.kv_cache import KVCache, initialize_past_key_values
from model.draft_tree_decoding import invariant_ops as ops
from model.draft_tree_decoding.invariant_attention import logical_attention, rope
from model.draft_tree_decoding.invariant_target import InvariantLlamaTarget

from .. import ROOT

# The pinned EAGLE sources are looked up below this directory.
os.environ['DTD_ROOT'] = str(ROOT)
STOP_IDS = {'llama': {128009}, 'qwen': {151645, 151643}}


class HostTarget(InvariantLlamaTarget):
    """The fixed-arithmetic target with Qwen3's Q/K head norms and SWIFT's draft-only skipping.

    Every row is computed the same way whether it is verified alone or inside a tree, so a tree
    commits the tokens that AR commits.
    """

    def __init__(self, target, capacity):
        self.is_qwen = target.config.model_type == 'qwen3'
        if not self.is_qwen:
            super().__init__(target, capacity)
            return
        torch.nn.Module.__init__(self)
        cfg = target.config
        if cfg.use_sliding_window or cfg.rope_scaling or cfg.hidden_act != 'silu':
            raise ValueError('Unsupported Qwen3 attention, RoPE or MLP configuration')
        self.target, self.max_context, self.device = target, capacity, target.device
        self.heads, self.kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        # HF Qwen3 default RoPE builds inverse frequencies in FP32 from rope_theta.
        freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        phase = torch.outer(torch.arange(capacity, device=self.device, dtype=torch.float32), freq.to(self.device))
        angles = torch.cat([phase, phase], dim=-1)
        self.register_buffer('cos', angles.cos().bfloat16().contiguous(), persistent=False)
        self.register_buffer('sin', angles.sin().bfloat16().contiguous(), persistent=False)
        self.policy = {'id': 'qwen3_host_invariant_bf16_v1', 'head_norm': True, 'rope_theta': cfg.rope_theta}

    @torch.no_grad()
    def forward(self, input_ids, past_key_values, tree=None, output_orig=True,
                last_logits_only=False, skip=None, capture_features=False):
        if not self.is_qwen and skip is None:
            return super().forward(input_ids, past_key_values, tree=tree, output_orig=output_orig,
                                   last_logits_only=last_logits_only)
        count = input_ids.shape[1]
        n = past_key_values[0][0].shape[2]
        max_pos = n + (max(tree.depths()) if tree else count - 1)
        if max_pos >= self.max_context:
            raise ValueError('Logical context capacity exceeded')
        skip_attn, skip_mlp = skip if skip else ((), ())
        pos, indices, lengths = self._layout(n, count, tree)
        model = self.target.model
        hidden = model.embed_tokens(input_ids)
        features = []
        layers = model.layers
        for i, layer in enumerate(layers):
            if capture_features and i in (2, len(layers) // 2, len(layers) - 3):
                features.append(hidden)
            if i not in skip_attn:
                norm = layer.input_layernorm
                h = ops.rms_norm(hidden, norm.weight, norm.variance_epsilon)
                a = layer.self_attn
                q = ops.linear(h, a.q_proj.weight, a.q_proj.bias).view(count, self.heads, self.head_dim)
                k = ops.linear(h, a.k_proj.weight, a.k_proj.bias).view(count, self.kv_heads, self.head_dim)
                v = ops.linear(h, a.v_proj.weight, a.v_proj.bias).view(count, self.kv_heads, self.head_dim)
                if self.is_qwen:
                    q = ops.rms_norm(q, a.q_norm.weight, a.q_norm.variance_epsilon)
                    k = ops.rms_norm(k, a.k_norm.weight, a.k_norm.variance_epsilon)
                q = rope(q, self.cos, self.sin, pos)
                k = rope(k, self.cos, self.sin, pos)
                cache_k, cache_v = past_key_values[i]
                keys = cache_k.cat(k.transpose(0, 1)[None].contiguous())
                values = cache_v.cat(v.transpose(0, 1)[None].contiguous())
                out = logical_attention(q, keys, values, indices, lengths).view(1, count, -1)
                hidden = ops.add(hidden, ops.linear(out, a.o_proj.weight, a.o_proj.bias))
            if i not in skip_mlp:
                norm = layer.post_attention_layernorm
                h = ops.rms_norm(hidden, norm.weight, norm.variance_epsilon)
                mlp = layer.mlp
                gate = ops.silu_mul(ops.linear(h, mlp.gate_proj.weight, mlp.gate_proj.bias),
                                    ops.linear(h, mlp.up_proj.weight, mlp.up_proj.bias))
                hidden = ops.add(hidden, ops.linear(gate, mlp.down_proj.weight, mlp.down_proj.bias))
        hidden = ops.rms_norm(hidden, model.norm.weight, model.norm.variance_epsilon)
        outputs = {'hidden_states': tuple(features), 'last_hidden_state': hidden}
        if not output_orig:
            return outputs, hidden
        last = hidden[:, -1:].contiguous() if last_logits_only else hidden
        logits = ops.linear(last, self.target.lm_head.weight, self.target.lm_head.bias)
        return outputs, logits, hidden


class TargetHost:
    """Base of the hosts that verify with HostTarget. Subclasses add the drafter."""

    def __init__(self, target, target_path, capacity, budget):
        self.capacity, self.budget = capacity, budget
        torch.manual_seed(1234)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model, self.kv, self.data, self.lengths = self.load_target(target, target_path)
        self.kernel = HostTarget(self.model, capacity)
        self.numerical_backend = self.kernel.policy['id']
        self.tokenizer = AutoTokenizer.from_pretrained(target_path, use_fast=True, local_files_only=True)
        self.stops = STOP_IDS[target]
        self.device = self.model.device
        self.collect = False

    def load_target(self, target, path):
        if target == 'llama':
            from eagle.model.modeling_llama_kv import LlamaForCausalLM as Model
        else:
            from eagle.model.modeling_qwen3_kv import Qwen3ForCausalLM as Model
        model = Model.from_pretrained(path, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'},
                                      local_files_only=True).eval()
        return model, *initialize_past_key_values(model, self.capacity + self.budget)

    def begin(self, drafting):
        pass

    def reset(self):
        self.lengths.zero_()

    def forward(self, tokens, *, tree=None, last=False):
        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device).view(1, -1)
        out, logits, _ = self.kernel(ids, self.kv, tree=tree, last_logits_only=last,
                                     capture_features=self.collect)
        features = torch.cat(out['hidden_states'], dim=-1) if self.collect else None
        return logits[0], features

    def append_features(self, features):
        pass

    def prefill(self, ids):
        self.reset()
        # Long prompts go in chunks, so the LM head never materializes prompt x vocabulary.
        for offset in range(0, len(ids), 2048):
            logits, features = self.forward(ids[offset:offset + 2048], last=True)
            if features is not None:
                self.append_features(features)
        return int(logits[-1].argmax())

    def sync(self, context, pending):
        return 0

    def draft(self, context, pending, remaining):
        raise NotImplementedError

    def verify(self, tree):
        logits, features = self.forward(tree.tokens, tree=tree)
        return logits.argmax(-1).tolist(), features

    def commit(self, length, path, features):
        if list(path) != list(range(len(path))):
            rows = torch.tensor(path, device=self.device) + length
            for data in self.data:
                data[..., length:length + len(path), :].copy_(data.index_select(-2, rows))
        self.lengths.fill_(length + len(path))

    def committed_length(self):
        return int(self.lengths[0])

    def scratch_kv(self):
        """A cache view with its own cursors. A draft writes behind the committed prefix, and
        verification overwrites those rows."""
        return [[KVCache(k.data, k.current_length.clone()), KVCache(v.data, v.current_length.clone())]
                for k, v in self.kv]
