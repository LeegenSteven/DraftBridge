"""Qwen3 tree target with native Torch and fixed-arithmetic BF16 channels.

The invariant channel is a separately named numerical reference. GPU fidelity
and speed are not established by CPU toy-model tests.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class QwenTreeTarget(nn.Module):
    def __init__(self, target, max_context, feature_layer_ids, mode='eager'):
        super().__init__()
        cfg = target.config
        if cfg.model_type != 'qwen3' or cfg.hidden_act != 'silu':
            raise ValueError('Qwen3 and SiLU are required')
        if cfg.rope_scaling is not None or getattr(cfg, 'use_sliding_window', False):
            raise ValueError('only the pinned static full-attention Qwen3 checkpoint is supported')
        if mode not in ('eager', 'sdpa', 'invariant'):
            raise ValueError('unknown Qwen numerical mode')
        ids = tuple(feature_layer_ids)
        if not ids or tuple(sorted(set(ids))) != ids or ids[0] < 0 or ids[-1] >= len(target.model.layers) - 1:
            raise ValueError('capture distinct post-layer features before the final normalized layer')
        self.target, self.mode, self.feature_ids = target, mode, ids
        self.max_context = int(max_context)
        self.device = target.model.embed_tokens.weight.device
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = getattr(cfg, 'head_dim', cfg.hidden_size // self.heads)
        if self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError('invalid Qwen GQA or rotary dimensions')
        if any(not hasattr(layer.self_attn, 'q_norm') or not hasattr(layer.self_attn, 'k_norm') for layer in target.model.layers):
            raise ValueError('Qwen Q/K norms are missing')
        inv = target.model.rotary_emb.inv_freq.detach().float()
        positions = torch.arange(self.max_context, dtype=torch.float32, device=self.device)
        angles = torch.cat((positions[:, None] * inv[None], positions[:, None] * inv[None]), dim=-1)
        scale = float(target.model.rotary_emb.attention_scaling)
        dtype = target.model.embed_tokens.weight.dtype
        self.register_buffer('cos', (angles.cos() * scale).to(dtype), persistent=False)
        self.register_buffer('sin', (angles.sin() * scale).to(dtype), persistent=False)
        self.ops = None
        if mode == 'invariant':
            import triton
            if triton.__version__ != '3.2.0' or self.device.type != 'cuda' or dtype != torch.bfloat16:
                raise ValueError('Qwen invariant channel requires CUDA BF16 and pinned Triton 3.2.0')
            from model.draft_tree_decoding import invariant_ops
            from model.draft_tree_decoding.invariant_attention import logical_attention, rope
            self.ops, self.logical_attention, self.invariant_rope = invariant_ops, logical_attention, rope
        self.policy = {'id': 'qwen3_%s_bf16_v1' % mode, 'feature_layer_ids': list(ids),
                       'qk_normalization': True, 'serial_target_reverification': False,
                       'reference': 'separate fixed-arithmetic AR' if mode == 'invariant' else 'native Torch Qwen3 arithmetic',
                       'gpu_fidelity_pending': True}

    def _layout(self, prefix, count, tree):
        if tree is None:
            positions = torch.arange(prefix, prefix + count, device=self.device)
            paths = None
        else:
            if len(tree.tokens) != count:
                raise ValueError('tree token count differs')
            paths = []
            for node in range(count):
                chain, parent = [], node
                while parent >= 0:
                    chain.append(parent)
                    parent = tree.parents[parent]
                paths.append(chain[::-1])
            positions = torch.tensor([prefix + len(path) - 1 for path in paths], device=self.device)
        return positions, paths

    def _norm(self, x, module):
        return self.ops.rms_norm(x, module.weight, module.variance_epsilon) if self.ops else module(x)

    def _linear(self, x, module):
        return self.ops.linear(x, module.weight, module.bias) if self.ops else module(x)

    def _add(self, a, b):
        return self.ops.add(a, b) if self.ops else a + b

    def _attention(self, q, k, v, prefix, count, paths):
        if self.ops:
            if paths is None:
                indices = torch.arange(prefix + count, dtype=torch.int32, device=self.device)[None].expand(count, -1)
                lengths = torch.arange(prefix + 1, prefix + count + 1, dtype=torch.int32, device=self.device)
            else:
                width = max(map(len, paths))
                suffix = torch.tensor([[prefix + i for i in p] + [0] * (width - len(p)) for p in paths], dtype=torch.int32, device=self.device)
                before = torch.arange(prefix, dtype=torch.int32, device=self.device)[None].expand(count, -1)
                indices = torch.cat((before, suffix), dim=1)
                lengths = torch.tensor([prefix + len(p) for p in paths], dtype=torch.int32, device=self.device)
            return self.logical_attention(q, k, v, indices, lengths).view(1, count, -1)
        allowed = torch.zeros((count, prefix + count), dtype=torch.bool, device=self.device)
        allowed[:, :prefix] = True
        if paths is None:
            allowed[:, prefix:] = torch.ones((count, count), dtype=torch.bool, device=self.device).tril()
        else:
            for row, path in enumerate(paths):
                allowed[row, [prefix + i for i in path]] = True
        q = q.transpose(0, 1)[None]
        groups = self.heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        if self.mode == 'sdpa':
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[None, None], dropout_p=0.0)
        else:
            weights = (q @ k.transpose(-1, -2)) * self.head_dim ** -0.5
            weights = weights.masked_fill(~allowed[None, None], torch.finfo(q.dtype).min)
            weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(q.dtype)
            out = weights @ v
        return out.transpose(1, 2).contiguous().view(1, count, -1)

    @torch.inference_mode()
    def forward(self, input_ids, past_key_values, tree=None, last_logits_only=False, capture_features=True, **kwargs):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError('one nonempty request required')
        if input_ids.dtype != torch.long or input_ids.device != self.device:
            raise ValueError('input dtype/device differs')
        count = input_ids.shape[1]
        prefix = past_key_values[0][0].shape[2]
        if len(past_key_values) != len(self.target.model.layers):
            raise ValueError('KV layer count differs')
        if any(k.shape[2] != prefix or v.shape[2] != prefix or k.data.shape[2] < prefix + count for k, v in past_key_values):
            raise ValueError('KV lengths or capacity differ')
        positions, paths = self._layout(prefix, count, tree)
        if int(positions.max().item()) >= self.max_context:
            raise ValueError('logical context exceeded')
        if tree is not None and tuple(input_ids[0].tolist()) != tree.tokens:
            raise ValueError('tree and input tokens differ')
        hidden = self.target.model.embed_tokens(input_ids)
        features = []
        for index, layer in enumerate(self.target.model.layers):
            attn = layer.self_attn
            normalized = self._norm(hidden, layer.input_layernorm)
            q = self._linear(normalized, attn.q_proj).view(count, self.heads, self.head_dim)
            k = self._linear(normalized, attn.k_proj).view(count, self.kv_heads, self.head_dim)
            v = self._linear(normalized, attn.v_proj).view(count, self.kv_heads, self.head_dim)
            q, k = self._norm(q, attn.q_norm), self._norm(k, attn.k_norm)
            if self.ops:
                q = self.invariant_rope(q, self.cos, self.sin, positions)
                k = self.invariant_rope(k, self.cos, self.sin, positions)
            else:
                cos, sin = self.cos[positions, None], self.sin[positions, None]
                qrot = torch.cat((-q[..., self.head_dim // 2:], q[..., :self.head_dim // 2]), -1)
                krot = torch.cat((-k[..., self.head_dim // 2:], k[..., :self.head_dim // 2]), -1)
                q, k = q * cos + qrot * sin, k * cos + krot * sin
            cache_k, cache_v = past_key_values[index]
            keys = cache_k.cat(k.transpose(0, 1)[None].contiguous())
            values = cache_v.cat(v.transpose(0, 1)[None].contiguous())
            attended = self._attention(q, keys, values, prefix, count, paths)
            hidden = self._add(hidden, self._linear(attended, attn.o_proj))
            normalized = self._norm(hidden, layer.post_attention_layernorm)
            if self.ops:
                mlp = layer.mlp
                gated = self.ops.silu_mul(self._linear(normalized, mlp.gate_proj), self._linear(normalized, mlp.up_proj))
                update = self._linear(gated, mlp.down_proj)
            else:
                update = layer.mlp(normalized)
            hidden = self._add(hidden, update)
            if capture_features and index in self.feature_ids:
                features.append(hidden)
        hidden = self._norm(hidden, self.target.model.norm)
        projected = hidden[:, -1:].contiguous() if last_logits_only else hidden
        logits = self._linear(projected, self.target.lm_head)
        return {'last_hidden_state': hidden, 'hidden_states': tuple(features)}, logits, hidden
