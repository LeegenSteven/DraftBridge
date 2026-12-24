"""Logical-path attention: one parallel GPU program per query/head.

Every query traverses its *logical* keys in fixed blocks of 32, independent of
other queries, tree storage slots, or the prefill/KV boundary. BF16 Q/K/V and
output; FP32 dot, online softmax and value reductions. No model-token replay.
These are independently implemented inference kernels, not upstream patches.
"""
import torch
import triton
import triton.language as tl


POLICY = dict(id='dtd-logical-attention-v1', keys_per_block=32, queries_per_program=1,
              num_warps=4, num_stages=1, fp_fusion=False, accumulation='fp32',
              key_order='confirmed prefix then root-to-node ancestors',
              softmax='fixed logical blocks, FP32 online max/sum',
              value_reduction='FP32 products and sums', rope_rounding='bf16 products then bf16 add')


@triton.jit
def _rope_kernel(X, COS, SIN, POS, OUT, HEADS: tl.constexpr, DIM: tl.constexpr,
                 BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = row // HEADS
    d = tl.arange(0, BLOCK)
    position = tl.load(POS + token)
    x = tl.load(X + row * DIM + d, d < DIM, other=0).to(tl.float32)
    other_d = tl.where(d < DIM // 2, d + DIM // 2, d - DIM // 2)
    rotated = tl.load(X + row * DIM + other_d, d < DIM, other=0).to(tl.float32)
    rotated = tl.where(d < DIM // 2, -rotated, rotated)
    c = tl.load(COS + position * DIM + d, d < DIM, other=0).to(tl.float32)
    s = tl.load(SIN + position * DIM + d, d < DIM, other=0).to(tl.float32)
    a = (x * c).to(tl.bfloat16).to(tl.float32)
    b = (rotated * s).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * DIM + d, (a + b).to(tl.bfloat16), d < DIM)


@triton.jit
def _attention_kernel(Q, K, V, MAP, LENGTH, OUT, map_stride_row, map_stride_col,
                      key_stride_head, key_stride_seq, value_stride_head, value_stride_seq,
                      HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
                      SCALE: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    kv_head = head // (HEADS // KV_HEADS)
    length = tl.load(LENGTH + row)
    d = tl.arange(0, BD)
    lanes = tl.arange(0, BK)
    query = tl.load(Q + (row * HEADS + head) * DIM + d, d < DIM, other=0).to(tl.float32)
    maximum = tl.full((), -float('inf'), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    accumulator = tl.full((BD,), 0.0, tl.float32)
    for block in range(tl.cdiv(length, BK)):
        logical = block * BK + lanes
        physical = tl.load(MAP + row * map_stride_row + logical * map_stride_col,
                           logical < length, other=0)
        keys = tl.load(K + kv_head * key_stride_head + physical[:, None] * key_stride_seq + d[None, :],
                       (logical[:, None] < length) & (d[None, :] < DIM), other=0).to(tl.float32)
        scores = tl.sum(keys * query[None, :], axis=1) * SCALE
        scores = tl.where(logical < length, scores, -float('inf'))
        next_max = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp(maximum - next_max)
        probability = tl.exp(scores - next_max)
        denominator = denominator * correction + tl.sum(probability, axis=0)
        values = tl.load(V + kv_head * value_stride_head + physical[:, None] * value_stride_seq + d[None, :],
                         (logical[:, None] < length) & (d[None, :] < DIM), other=0).to(tl.float32)
        accumulator = accumulator * correction + tl.sum(probability[:, None] * values, axis=0)
        maximum = next_max
    result = accumulator / denominator
    tl.store(OUT + (row * HEADS + head) * DIM + d, result.to(tl.bfloat16), d < DIM)


def rope(x, cos, sin, positions):
    """x is contiguous [tokens, heads, head_dim], using fixed cached RoPE tables."""
    if x.ndim != 3 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        raise ValueError('RoPE expects contiguous BF16 CUDA [tokens, heads, head_dim]')
    if x.shape[-1] % 2 or not 2 <= x.shape[-1] <= 256:
        raise ValueError('Unsupported RoPE head dimension')
    if cos.shape != sin.shape or cos.ndim != 2 or cos.shape[-1] != x.shape[-1]:
        raise ValueError('Invalid RoPE table shape')
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (cos, sin)):
        raise ValueError('RoPE tables must be contiguous BF16')
    if any(t.device != x.device for t in (cos, sin, positions)):
        raise ValueError('RoPE tables and positions must be on the input device')
    if positions.numel() != x.shape[0] or not positions.is_contiguous() or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError('Invalid position tensor')
    result = torch.empty_like(x)
    _rope_kernel[(x.shape[0]*x.shape[1],)](x, cos, sin, positions, result,
        x.shape[1], x.shape[2], triton.next_power_of_2(x.shape[2]),
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return result


def logical_attention(query, key, value, indices, lengths):
    """Q=[N,H,D], K/V=[1,Hkv,physical_length,D]; map logical keys to physical slots.

    indices and lengths are validated layout metadata constructed by the target
    wrapper. Each row must have at least one valid key, all indices within KV.
    """
    if query.ndim != 3 or not query.is_contiguous():
        raise ValueError('Q must be contiguous [tokens, heads, head_dim]')
    if key.ndim != 4 or value.shape != key.shape or key.shape[0] != 1:
        raise ValueError('KV must be [1, kv_heads, physical_length, head_dim]')
    n, heads, dim = query.shape
    if key.shape[-1] != dim or heads % key.shape[1] or not 2 <= dim <= 256:
        raise ValueError('Unsupported attention dimensions')
    if key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError('KV head dimension must be contiguous')
    if any(x.dtype != torch.bfloat16 or not x.is_cuda or x.device != query.device
           for x in (query, key, value)):
        raise ValueError('Attention expects BF16 tensors on the same CUDA device')
    if indices.ndim != 2 or indices.shape[0] != n or lengths.shape != (n,) or not lengths.is_contiguous():
        raise ValueError('Invalid logical attention metadata shape')
    if any(x.dtype != torch.int32 or x.device != query.device for x in (indices, lengths)):
        raise ValueError('Attention metadata must be int32 on the input device')
    result = torch.empty_like(query)
    _attention_kernel[(n, heads)](query, key, value, indices, lengths, result,
        indices.stride(0), indices.stride(1), key.stride(1), key.stride(2),
        value.stride(1), value.stride(2), heads, key.shape[1], dim, dim**-0.5,
        32, triton.next_power_of_2(dim), num_warps=4, num_stages=1, enable_fp_fusion=False)
    return result
