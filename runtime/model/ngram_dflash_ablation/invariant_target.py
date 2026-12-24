"""Path-invariant BF16 verifier with DFlash's five post-layer features.

The numerical operators, cache layout, and logical tree attention are the
same as the repository's invariant Llama target.  Only the feature capture
points differ: DFlash was trained on the outputs of layers 1, 8, 15, 22, 29.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from model.draft_tree_decoding.invariant_target import InvariantLlamaTarget
from model.draft_tree_decoding import invariant_ops as ops
from model.draft_tree_decoding.invariant_attention import logical_attention, rope


DFLASH_FEATURE_LAYERS = (1, 8, 15, 22, 29)


class InvariantDFlashTarget(InvariantLlamaTarget):
    """A parallel tree target whose arithmetic is independent of tree width."""

    def __init__(self, target, max_context=2048):
        super().__init__(target, max_context=max_context)
        if len(target.model.layers) <= max(DFLASH_FEATURE_LAYERS):
            raise ValueError("DFlash requires at least 30 target decoder layers")
        self.policy = dict(self.policy)
        self.policy["feature_capture"] = {
            "layer_ids": list(DFLASH_FEATURE_LAYERS),
            "position": "after_decoder_layer",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        past_key_values,
        position_ids=None,
        tree=None,
        output_orig=True,
        last_logits_only=False,
        capture_features=True,
    ):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Only a nonempty single request is supported")
        if input_ids.dtype != torch.long or input_ids.device != self.device:
            raise ValueError("input_ids must be torch.long on the target device")
        if len(past_key_values) != len(self.target.model.layers):
            raise ValueError("Wrong number of KV layers")
        n, count = past_key_values[0][0].shape[2], input_ids.shape[1]
        maximum_position = n + count - 1 if tree is None else n + max(tree.depths())
        if maximum_position >= self.max_context:
            raise ValueError("Logical context capacity exceeded")
        if any(
            k.shape[2] != n
            or v.shape[2] != n
            or k.data.shape[2] < n + count
            or v.data.shape[2] < n + count
            or k.data.shape[0:2] != (1, self.kv_heads)
            or v.data.shape[0:2] != (1, self.kv_heads)
            or k.data.shape[-1] != self.head_dim
            or v.data.shape[-1] != self.head_dim
            for k, v in past_key_values
        ):
            raise ValueError("Inconsistent KV length or insufficient physical capacity")
        positions, indices, lengths = self._layout(n, count, tree)
        if position_ids is not None and (
            position_ids.shape != (1, count)
            or not torch.equal(position_ids[0], positions)
        ):
            raise ValueError("Positions disagree with the logical attention path")
        if tree is not None and tuple(input_ids[0].tolist()) != tree.tokens:
            raise ValueError("Input tokens disagree with the tree")

        hidden = torch.nn.functional.embedding(
            input_ids, self.target.model.embed_tokens.weight
        )
        features = []
        for index, layer in enumerate(self.target.model.layers):
            normalized = ops.rms_norm(
                hidden,
                layer.input_layernorm.weight,
                layer.input_layernorm.variance_epsilon,
            )
            attn = layer.self_attn
            q = ops.linear(normalized, attn.q_proj.weight, attn.q_proj.bias).view(
                count, self.heads, self.head_dim
            )
            k = ops.linear(normalized, attn.k_proj.weight, attn.k_proj.bias).view(
                count, self.kv_heads, self.head_dim
            )
            v = ops.linear(normalized, attn.v_proj.weight, attn.v_proj.bias).view(
                count, self.kv_heads, self.head_dim
            )
            q, k = rope(q, self.cos, self.sin, positions), rope(
                k, self.cos, self.sin, positions
            )
            cache_k, cache_v = past_key_values[index]
            keys = cache_k.cat(k.transpose(0, 1)[None].contiguous(), dim=2)
            values = cache_v.cat(v.transpose(0, 1)[None].contiguous(), dim=2)
            attended = logical_attention(q, keys, values, indices, lengths).view(
                1, count, -1
            )
            hidden = ops.add(
                hidden, ops.linear(attended, attn.o_proj.weight, attn.o_proj.bias)
            )
            normalized = ops.rms_norm(
                hidden,
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            )
            mlp = layer.mlp
            gated = ops.silu_mul(
                ops.linear(normalized, mlp.gate_proj.weight, mlp.gate_proj.bias),
                ops.linear(normalized, mlp.up_proj.weight, mlp.up_proj.bias),
            )
            hidden = ops.add(
                hidden, ops.linear(gated, mlp.down_proj.weight, mlp.down_proj.bias)
            )
            if capture_features and index in DFLASH_FEATURE_LAYERS:
                features.append(hidden)

        hidden = ops.rms_norm(
            hidden,
            self.target.model.norm.weight,
            self.target.model.norm.variance_epsilon,
        )
        outputs = {"last_hidden_state": hidden, "hidden_states": tuple(features)}
        if output_orig:
            projected = hidden[:, -1:].contiguous() if last_logits_only else hidden
            logits = ops.linear(
                projected, self.target.lm_head.weight, self.target.lm_head.bias
            )
            return outputs, logits, hidden
        return outputs, hidden
