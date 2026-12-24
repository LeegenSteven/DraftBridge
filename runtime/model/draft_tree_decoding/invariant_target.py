"""Independent BF16 Llama target with fixed-arithmetic parallel tree verification.

Shares the existing BF16 checkpoint Parameters; the upstream modules and their
forward methods remain untouched. This defines a NEW numerical reference, not
bitwise compatibility with the original cuBLAS AR implementation.
"""
import hashlib
from pathlib import Path

import torch
import triton

from . import invariant_ops as ops
from .invariant_attention import logical_attention, rope, POLICY as ATTENTION_POLICY


POLICY_ID = 'invariant_bf16_v1'


class InvariantLlamaTarget(torch.nn.Module):
    def __init__(self, target, max_context=2048):
        super().__init__()
        if triton.__version__ != '3.2.0':
            raise RuntimeError('invariant_bf16_v1 is pinned to Triton 3.2.0; rerun validation before changing compiler')
        self.target = target
        self.max_context = int(max_context)
        cfg = target.config
        if cfg.model_type != 'llama' or cfg.pretraining_tp != 1 or cfg.hidden_act != 'silu':
            raise ValueError('invariant_bf16_v1 requires Llama, pretraining_tp=1, hidden_act=silu')
        if self.max_context < 1 or len(target.model.layers) < 7:
            raise ValueError('Positive context and at least seven layers are required for three distinct EAGLE features')
        scaling = cfg.rope_scaling or {}
        rope_type = scaling.get('rope_type', scaling.get('type', 'default'))
        if rope_type not in ('default', 'llama3'):
            raise ValueError('Only static default and Llama-3 RoPE are supported')
        self.device = target.model.embed_tokens.weight.device
        if self.device.type != 'cuda' or any(p.dtype != torch.bfloat16 or p.device != self.device
                                             for p in target.parameters()):
            raise ValueError('The invariant target requires BF16 weights on one CUDA device')
        if cfg.num_attention_heads % cfg.num_key_value_heads:
            raise ValueError('Invalid grouped-query attention head counts')
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.heads
        if getattr(cfg, 'head_dim', self.head_dim) != self.head_dim or self.head_dim % 2:
            raise ValueError('Only standard even Llama head dimensions are supported')
        rotary = target.model.layers[0].self_attn.rotary_emb
        inv_freq = rotary.inv_freq.detach().float()
        attention_scale = float(getattr(rotary, 'attention_scaling', 1.0))
        for layer in target.model.layers:
            r = layer.self_attn.rotary_emb
            if not torch.equal(r.inv_freq.float(), inv_freq) or float(getattr(r, 'attention_scaling', 1.0)) != attention_scale:
                raise ValueError('All layers must use the same static rotary frequencies')
        # Precomputed once at a fixed capacity: later query count cannot change trig numerics.
        positions = torch.arange(self.max_context, device=self.device, dtype=torch.float32)
        frequencies = positions[:, None] * inv_freq[None, :]
        angles = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer('cos', (angles.cos()*attention_scale).to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer('sin', (angles.sin()*attention_scale).to(torch.bfloat16).contiguous(), persistent=False)
        source_hash = hashlib.sha256()
        for source in sorted(Path(__file__).parent.glob('*.py')):
            source_hash.update(source.name.encode()+b'\0'+source.read_bytes()+b'\0')
        self.policy = dict(id=POLICY_ID, operators=ops.POLICY, attention=ATTENTION_POLICY,
                           max_context=self.max_context, tree_attention_parallel=True,
                           serial_target_reverification=False, reference='new invariant BF16 AR',
                           source_sha256=source_hash.hexdigest(),
                           runtime=dict(torch=torch.__version__, triton=triton.__version__,
                                        cuda=torch.version.cuda,
                                        gpu=torch.cuda.get_device_name(self.device),
                                        capability=list(torch.cuda.get_device_capability(self.device))))

    def _layout(self, n, count, tree):
        if tree is None:
            positions = torch.arange(n, n+count, dtype=torch.long, device=self.device)
            lengths = torch.arange(n+1, n+count+1, dtype=torch.int32, device=self.device)
            # Zero-stride broadcast is a map view, not duplicated prefix KV.
            indices = torch.arange(n+count, dtype=torch.int32, device=self.device)[None].expand(count, -1)
        else:
            if len(tree.tokens) != count:
                raise ValueError('Tree size does not match input')
            paths = []
            for node in range(count):
                ancestors, parent = [], node
                while parent >= 0:
                    ancestors.append(n+parent)
                    parent = tree.parents[parent]
                paths.append(ancestors[::-1])
            width = max(map(len, paths))
            positions = torch.tensor([n+len(p)-1 for p in paths], dtype=torch.long, device=self.device)
            lengths = torch.tensor([n+len(p) for p in paths], dtype=torch.int32, device=self.device)
            suffix = torch.tensor([p+[0]*(width-len(p)) for p in paths], dtype=torch.int32, device=self.device)
            prefix = torch.arange(n, dtype=torch.int32, device=self.device)[None].expand(count, -1)
            indices = torch.cat((prefix, suffix), dim=1)
        return positions, indices, lengths

    @torch.no_grad()
    def forward(self, input_ids, past_key_values, position_ids=None, tree=None, output_orig=True,
                last_logits_only=False):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError('Only a nonempty single request is supported')
        if input_ids.dtype != torch.long or input_ids.device != self.device:
            raise ValueError('input_ids must be torch.long on the target device')
        if len(past_key_values) != len(self.target.model.layers):
            raise ValueError('Wrong number of KV layers')
        n, count = past_key_values[0][0].shape[2], input_ids.shape[1]
        maximum_position = n+count-1 if tree is None else n+max(tree.depths())
        if maximum_position >= self.max_context:
            raise ValueError('Logical context capacity exceeded')
        if any(k.shape[2] != n or v.shape[2] != n or k.data.shape[2] < n+count or v.data.shape[2] < n+count
               or k.data.shape[0:2] != (1, self.kv_heads) or v.data.shape[0:2] != (1, self.kv_heads)
               or k.data.shape[-1] != self.head_dim or v.data.shape[-1] != self.head_dim
               for k, v in past_key_values):
            raise ValueError('Inconsistent KV length or insufficient physical capacity')
        positions, indices, lengths = self._layout(n, count, tree)
        if position_ids is not None and (position_ids.shape != (1, count) or not torch.equal(position_ids[0], positions)):
            raise ValueError('Positions disagree with the logical attention path')
        if tree is not None and tuple(input_ids[0].tolist()) != tree.tokens:
            raise ValueError('Input tokens disagree with the tree')
        hidden = torch.nn.functional.embedding(input_ids, self.target.model.embed_tokens.weight)
        features = []
        layers = self.target.model.layers
        for index, layer in enumerate(layers):
            # Exactly the same pre-layer feature indices as pinned EAGLE's Llama model.
            if index in (2, len(layers)//2, len(layers)-3):
                features.append(hidden)
            normalized = ops.rms_norm(hidden, layer.input_layernorm.weight,
                                      layer.input_layernorm.variance_epsilon)
            attn = layer.self_attn
            q = ops.linear(normalized, attn.q_proj.weight, attn.q_proj.bias).view(count, self.heads, self.head_dim)
            k = ops.linear(normalized, attn.k_proj.weight, attn.k_proj.bias).view(count, self.kv_heads, self.head_dim)
            v = ops.linear(normalized, attn.v_proj.weight, attn.v_proj.bias).view(count, self.kv_heads, self.head_dim)
            q, k = rope(q, self.cos, self.sin, positions), rope(k, self.cos, self.sin, positions)
            cache_k, cache_v = past_key_values[index]
            keys = cache_k.cat(k.transpose(0, 1)[None].contiguous(), dim=2)
            values = cache_v.cat(v.transpose(0, 1)[None].contiguous(), dim=2)
            attended = logical_attention(q, keys, values, indices, lengths).view(1, count, -1)
            hidden = ops.add(hidden, ops.linear(attended, attn.o_proj.weight, attn.o_proj.bias))
            normalized = ops.rms_norm(hidden, layer.post_attention_layernorm.weight,
                                      layer.post_attention_layernorm.variance_epsilon)
            mlp = layer.mlp
            gated = ops.silu_mul(ops.linear(normalized, mlp.gate_proj.weight, mlp.gate_proj.bias),
                                 ops.linear(normalized, mlp.up_proj.weight, mlp.up_proj.bias))
            hidden = ops.add(hidden, ops.linear(gated, mlp.down_proj.weight, mlp.down_proj.bias))
        hidden = ops.rms_norm(hidden, self.target.model.norm.weight, self.target.model.norm.variance_epsilon)
        outputs = {'last_hidden_state': hidden, 'hidden_states': tuple(features)}
        if output_orig:
            # Prompt generation only needs the final row's logits. The fixed
            # row arithmetic is unchanged; all KV and drafter features remain.
            projected = hidden[:, -1:].contiguous() if last_logits_only else hidden
            logits = ops.linear(projected, self.target.lm_head.weight, self.target.lm_head.bias)
            return outputs, logits, hidden
        return outputs, hidden
