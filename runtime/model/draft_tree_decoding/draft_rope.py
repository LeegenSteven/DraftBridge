"""Drafter-only RoPE tables from original FP32 parameters, independent of .to()."""
import torch


class StableDraftRotary(torch.nn.Module):
    def __init__(self, dim, base, capacity, device, dtype):
        super().__init__()
        self.dim, self.base = int(dim), float(base)
        self.max_position_embeddings = int(capacity)
        self.max_seq_len_cached = 0
        self.register_buffer('inv_freq', torch.empty(0), persistent=False)
        self.register_buffer('cos_cached', torch.empty(0), persistent=False)
        self.register_buffer('sin_cached', torch.empty(0), persistent=False)
        self._build(int(capacity), device, dtype)

    def _build(self, length, device, dtype):
        # Reconstruct, never upcast a rounded BF16 inverse-frequency buffer.
        # CPU construction also preserves the pinned model's original short table.
        freq = 1.0/(self.base**(torch.arange(0, self.dim, 2, dtype=torch.float32)/self.dim))
        positions = torch.arange(length, dtype=torch.float32)
        angles = torch.outer(positions, freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.inv_freq = freq.to(device=device)
        self.cos_cached = angles.cos()[None, None].to(device=device, dtype=dtype)
        self.sin_cached = angles.sin()[None, None].to(device=device, dtype=dtype)
        self.max_seq_len_cached = length

    def forward(self, x, seq_len=None):
        if seq_len is None or seq_len < 0:
            raise ValueError('A nonnegative RoPE length is required')
        if seq_len > self.max_seq_len_cached:
            self._build(seq_len, x.device, x.dtype)
        return (self.cos_cached[:, :, :seq_len].to(device=x.device, dtype=x.dtype),
                self.sin_cached[:, :, :seq_len].to(device=x.device, dtype=x.dtype))


def install_stable_draft_rope(layer, capacity):
    attention = layer.midlayer.self_attn
    old = attention.rotary_emb
    if getattr(layer.config, 'rope_scaling', None) is not None:
        raise ValueError('fp32_cache_v1 currently requires the pinned unscaled drafter RoPE')
    weight = attention.q_proj.weight
    attention.rotary_emb = StableDraftRotary(old.dim, old.base, capacity, weight.device, weight.dtype)
    return dict(id='fp32_cache_v1', base=old.base, dim=old.dim, capacity=capacity,
                construction='CPU FP32 original parameters; final table cast only')
