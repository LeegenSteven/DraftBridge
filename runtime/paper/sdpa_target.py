"""Shared BF16 Llama target using PyTorch SDPA and the pinned KV storage.

This is an efficient numerical channel, not the invariant BF16 reference.
Different legal SDPA kernels or query layouts can produce different greedy
tokens. No serial target re-verification is inserted into the timed path.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


POLICY_ID = "sdpa_bf16_v1"
DFLASH_FEATURE_LAYERS = (1, 8, 15, 22, 29)
_BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}
_KERNEL_NAMES = {int(value.value): name for name, value in _BACKENDS.items()}
_KERNEL_NAMES[3] = "cudnn"


def attention_layout(prefix_length, count, tree, device):
    """Return logical positions and SDPA's True-means-visible attention mask.

    is_causal's upper-left bias is safe only for an empty prefix. Cached
    multi-token AR needs an explicit offset causal mask; cached single-token
    AR can see every key. A tree node sees all confirmed keys and its own
    root-to-node ancestors, never a physical-layout sibling.
    """
    if prefix_length < 0 or count < 1:
        raise ValueError("Nonnegative prefix and positive query count required")
    if tree is None:
        positions = torch.arange(prefix_length, prefix_length + count, device=device)
        if prefix_length == 0:
            return positions, None, True, "prefill"
        if count == 1:
            return positions, None, False, "ar_step"
        keys = torch.arange(prefix_length + count, device=device)
        mask = keys[None, :] <= positions[:, None]
        return positions, mask[None, None], False, "causal_append"
    if len(tree.tokens) != count or len(tree.parents) != count or tree.parents[0] != -1:
        raise ValueError("Tree size/root does not match input")
    suffix = [[False] * count for _ in range(count)]
    depths = []
    for node, parent in enumerate(tree.parents):
        if node and (parent < 0 or parent >= node):
            raise ValueError("Tree parents must precede their children")
        depths.append(0 if node == 0 else depths[parent] + 1)
        ancestor = node
        while ancestor >= 0:
            suffix[node][ancestor] = True
            ancestor = tree.parents[ancestor]
    positions = torch.tensor(depths, dtype=torch.long, device=device) + prefix_length
    suffix = torch.tensor(suffix, dtype=torch.bool, device=device)
    mask = torch.cat((torch.ones(count, prefix_length, dtype=torch.bool, device=device), suffix), dim=1)
    return positions, mask[None, None], False, "tree_verify"


def _rms_norm(hidden, module):
    # Same float32 variance and BF16 rounding convention as the pinned module.
    normalized = hidden.float()
    normalized = normalized * torch.rsqrt(
        normalized.square().mean(-1, keepdim=True) + module.variance_epsilon
    )
    return module.weight * normalized.to(hidden.dtype)


def _rope(hidden, cos, sin, positions):
    c, s = cos[positions][None, None], sin[positions][None, None]
    first, second = hidden.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return hidden * c + rotated * s


class SdpaLlamaTarget(nn.Module):
    """Share loaded Llama weights; keep all cache/feature writes on this path."""

    def __init__(self, target, max_context=2048, *, prefill_backend="auto",
                 verify_backend="auto", feature_layer_ids=DFLASH_FEATURE_LAYERS,
                 allow_cpu_for_tests=False, kernel_log_limit=128):
        super().__init__()
        self.target = target
        self.max_context = int(max_context)
        self.device = target.model.embed_tokens.weight.device
        self.dtype = target.model.embed_tokens.weight.dtype
        self.feature_layer_ids = tuple(feature_layer_ids)
        self.prefill_backend, self.verify_backend = prefill_backend, verify_backend
        for choice in (prefill_backend, verify_backend):
            if choice not in ("auto", *_BACKENDS):
                raise ValueError("SDPA backend must be auto, flash, efficient, or math")
        if not isinstance(kernel_log_limit, int) or kernel_log_limit < 1:
            raise ValueError("kernel_log_limit must be positive")
        self.kernel_log_limit = kernel_log_limit
        self._kernel_records = []
        self._kernel_counts = Counter()
        cfg = target.config
        if (cfg.model_type != "llama" or getattr(cfg, "pretraining_tp", 1) != 1
                or cfg.hidden_act != "silu"):
            raise ValueError("SDPA target requires Llama, pretraining_tp=1 and SiLU")
        if self.max_context < 1 or not target.model.layers:
            raise ValueError("Positive context and at least one target layer required")
        if len(set(self.feature_layer_ids)) != len(self.feature_layer_ids):
            raise ValueError("Feature layer IDs must be distinct")
        if any(index < 0 or index >= len(target.model.layers) for index in self.feature_layer_ids):
            raise ValueError("Feature layer IDs exceed the target architecture")
        if self.device.type != "cuda" or self.dtype != torch.bfloat16:
            if not (allow_cpu_for_tests and self.device.type == "cpu"):
                raise ValueError("Production SDPA target requires BF16 on one CUDA device")
        if any(p.device != self.device or p.dtype != self.dtype for p in target.parameters()):
            raise ValueError("All target parameters must share one device and dtype")
        self.heads, self.kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
        if self.heads % self.kv_heads:
            raise ValueError("Invalid GQA head counts")
        self.head_dim = cfg.hidden_size // self.heads
        if getattr(cfg, "head_dim", self.head_dim) != self.head_dim or self.head_dim % 2:
            raise ValueError("Only standard even Llama head dimensions supported")
        scaling = cfg.rope_scaling or {}
        if scaling.get("rope_type", scaling.get("type", "default")) not in ("default", "llama3"):
            raise ValueError("Only static default and Llama-3 RoPE supported")
        rotary = target.model.layers[0].self_attn.rotary_emb
        inv_freq = rotary.inv_freq.detach().float()
        attention_scale = float(getattr(rotary, "attention_scaling", 1.0))
        for layer in target.model.layers:
            rotary = layer.self_attn.rotary_emb
            if (not torch.equal(rotary.inv_freq.float(), inv_freq)
                    or float(getattr(rotary, "attention_scaling", 1.0)) != attention_scale):
                raise ValueError("All layers must share static rotary frequencies")
        positions = torch.arange(self.max_context, device=self.device, dtype=torch.float32)
        angles = positions[:, None] * inv_freq[None, :]
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", (angles.cos() * attention_scale).to(self.dtype), persistent=False)
        self.register_buffer("sin", (angles.sin() * attention_scale).to(self.dtype), persistent=False)
        runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "device": str(self.device), "dtype": str(self.dtype)}
        if self.device.type == "cuda":
            runtime.update(gpu=torch.cuda.get_device_name(self.device),
                           capability=list(torch.cuda.get_device_capability(self.device)))
        self.policy = {
            "id": POLICY_ID, "reference": "shared SDPA BF16 greedy AR",
            "bitwise_tree_invariance": False, "serial_target_reverification": False,
            "max_context": self.max_context, "prefill_backend": prefill_backend,
            "verify_backend": verify_backend, "dropout_p": 0.0,
            "gqa": "native for unmasked CUDA; explicit KV repeat for masked SDPA",
            "feature_layer_ids": list(self.feature_layer_ids), "runtime": runtime,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "kernel_log_source": "dispatcher probe inside the same sdpa_kernel context",
        }

    def kernel_log(self):
        return {"source": self.policy["kernel_log_source"],
                "counts": dict(self._kernel_counts), "records": list(self._kernel_records),
                "record_limit": self.kernel_log_limit}

    def _attention(self, query, keys, values, mask, is_causal, phase, prefix, *, log):
        requested = self.verify_backend if phase == "tree_verify" else self.prefill_backend
        backends = list(_BACKENDS.values()) if requested == "auto" else [_BACKENDS[requested]]
        if self.device.type == "cpu":
            if requested not in ("auto", "math"):
                raise ValueError("CPU tests support only the math SDPA backend")
            backends = [SDPBackend.MATH]
        native_gqa = (self.heads != self.kv_heads and self.device.type == "cuda"
                      and mask is None and requested != "efficient")
        if self.heads != self.kv_heads and not native_gqa:
            # Explicit repeat also allows the memory-efficient masked kernel.
            repeats = self.heads // self.kv_heads
            keys = keys.repeat_interleave(repeats, dim=1)
            values = values.repeat_interleave(repeats, dim=1)
        with sdpa_kernel(backends):
            if log:
                record = {"phase": phase, "prefix_tokens": prefix,
                          "query_tokens": query.shape[-2], "key_tokens": keys.shape[-2],
                          "mask": "none" if mask is None else "boolean_visible",
                          "is_causal": is_causal, "native_gqa": native_gqa,
                          "allowed": [_KERNEL_NAMES[int(b.value)] for b in backends]}
                try:
                    # Metadata dispatcher only: no second attention evaluation.
                    selected = int(torch._fused_sdp_choice(
                        query, keys, values, attn_mask=mask, dropout_p=0.0,
                        is_causal=is_causal, enable_gqa=native_gqa))
                    record["selected_probe"] = _KERNEL_NAMES.get(selected, str(selected))
                except (AttributeError, RuntimeError, TypeError) as error:
                    record["selected_probe"] = "unavailable"
                    record["probe_error"] = type(error).__name__
                self._kernel_counts[phase + ":" + record["selected_probe"]] += 1
                if len(self._kernel_records) < self.kernel_log_limit:
                    self._kernel_records.append(record)
            return F.scaled_dot_product_attention(
                query, keys, values, attn_mask=mask, dropout_p=0.0,
                is_causal=is_causal, enable_gqa=native_gqa)

    @torch.no_grad()
    def forward(self, input_ids, past_key_values, position_ids=None, tree=None,
                output_orig=True, last_logits_only=False, capture_features=True):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("Only a nonempty single request supported")
        if input_ids.dtype != torch.long or input_ids.device != self.device:
            raise ValueError("input_ids must be torch.long on the target device")
        if len(past_key_values) != len(self.target.model.layers):
            raise ValueError("Wrong number of KV layers")
        prefix, count = past_key_values[0][0].shape[2], input_ids.shape[1]
        positions, mask, is_causal, phase = attention_layout(prefix, count, tree, self.device)
        maximum_position = prefix + count - 1 if tree is None else prefix + max(tree.depths())
        if maximum_position >= self.max_context:
            raise ValueError("Logical context capacity exceeded")
        if position_ids is not None and (position_ids.shape != (1, count)
                                        or not torch.equal(position_ids[0], positions)):
            raise ValueError("Positions disagree with logical attention")
        if tree is not None and tuple(input_ids[0].tolist()) != tree.tokens:
            raise ValueError("Input tokens disagree with tree")
        if any(k.shape[2] != prefix or v.shape[2] != prefix
               or k.data.shape != v.data.shape or k.data.shape[:2] != (1, self.kv_heads)
               or k.data.shape[2] < prefix + count or k.data.shape[-1] != self.head_dim
               or k.data.device != self.device or v.data.device != self.device
               or k.data.dtype != self.dtype or v.data.dtype != self.dtype
               for k, v in past_key_values):
            raise ValueError("Invalid KV layout, length, dtype, device or physical capacity")
        hidden = F.embedding(input_ids, self.target.model.embed_tokens.weight)
        features = []
        for index, layer in enumerate(self.target.model.layers):
            normalized = _rms_norm(hidden, layer.input_layernorm)
            attn = layer.self_attn
            query = attn.q_proj(normalized).view(1, count, self.heads, self.head_dim).transpose(1, 2)
            key = attn.k_proj(normalized).view(1, count, self.kv_heads, self.head_dim).transpose(1, 2)
            value = attn.v_proj(normalized).view(1, count, self.kv_heads, self.head_dim).transpose(1, 2)
            query, key = _rope(query, self.cos, self.sin, positions), _rope(key, self.cos, self.sin, positions)
            cache_k, cache_v = past_key_values[index]
            keys = cache_k.cat(key.contiguous(), dim=2)
            values = cache_v.cat(value.contiguous(), dim=2)
            attended = self._attention(query, keys, values, mask, is_causal, phase,
                                       prefix, log=index == 0)
            attended = attended.transpose(1, 2).contiguous().view(1, count, -1)
            hidden = hidden + attn.o_proj(attended)
            normalized = _rms_norm(hidden, layer.post_attention_layernorm)
            mlp = layer.mlp
            hidden = hidden + mlp.down_proj(F.silu(mlp.gate_proj(normalized)) * mlp.up_proj(normalized))
            if capture_features and index in self.feature_layer_ids:
                features.append(hidden)
        hidden = _rms_norm(hidden, self.target.model.norm)
        outputs = {"last_hidden_state": hidden, "hidden_states": tuple(features)}
        if output_orig:
            projected = hidden[:, -1:].contiguous() if last_logits_only else hidden
            return outputs, self.target.lm_head(projected), hidden
        return outputs, hidden
