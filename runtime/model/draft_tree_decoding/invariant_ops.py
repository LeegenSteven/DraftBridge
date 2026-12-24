"""Fixed-arithmetic BF16 inference primitives for the invariant target backend.

These kernels are an independent implementation.  The policy fixes reduction
tiles, K traversal, launch geometry and intermediate BF16 rounding.  A token's
arithmetic therefore does not depend on the number or ordering of other rows.
This property is scoped to the same GPU architecture, Triton/compiler version
and policy; it is not a promise of bitwise portability between devices.

There is deliberately no autotuning, split-K, torch.matmul fallback or FP32
weight copy.  FP32 tensor-core accumulators and FP32 scalar reductions operate
on BF16 inputs.  Linear output, SiLU output, RMS-normalized activations and
residual addition each retain their explicit BF16 rounding boundaries.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


POLICY_ID = "dtd-bf16-row-invariant-v1"
POLICY = {
    "id": POLICY_ID,
    "linear": {"block_m": 16, "block_n": 64, "block_k": 32,
               "num_warps": 4, "num_stages": 2, "split_k": False},
    "rms_norm": {"rows_per_program": 1, "num_warps": 4,
                 "num_stages": 1, "normalized_activation_rounding": "bf16"},
    "pointwise": {"block": 256, "num_warps": 4, "num_stages": 1,
                  "silu_intermediate_rounding": "bf16"},
    "fp_fusion": False,
    "accumulation": "fp32",
    "inputs_outputs": "bf16",
    "supported_device": "cuda, compute capability >= 8.0",
    "scope": "same GPU architecture, compiler/version and policy",
}


@triton.jit
def _linear_kernel(X, W, BIAS, Y, M, N: tl.constexpr, K: tl.constexpr,
                   HAS_BIAS: tl.constexpr, BM: tl.constexpr,
                   BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    accum = tl.full((BM, BN), 0, tl.float32)
    # The trip count and reduction grouping depend only on the layer width.
    # Rows absent from the last tile are zero padded, never regrouped.
    for block in range(tl.cdiv(K, BK)):
        kk = block * BK + ks
        a = tl.load(X + rows[:, None] * K + kk[None, :],
                    mask=(rows[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(W + cols[None, :] * K + kk[:, None],
                    mask=(cols[None, :] < N) & (kk[:, None] < K), other=0)
        accum = tl.dot(a, b, accum)
    if HAS_BIAS:
        bias = tl.load(BIAS + cols, mask=cols < N, other=0).to(tl.float32)
        accum = accum + bias[None, :]
    # Large prompt-by-vocabulary outputs can exceed signed 32-bit offsets.
    # Widen addressing only; the fixed reduction arithmetic is unchanged.
    tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], accum.to(tl.bfloat16),
             mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _rms_norm_kernel(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + cols, mask=cols < WIDTH, other=0).to(tl.float32)
    weight = tl.load(W + cols, mask=cols < WIDTH, other=0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / WIDTH
    inv_rms = tl.rsqrt(variance + EPS)
    # Match the BF16 boundary in the Llama RMSNorm implementation: normalize
    # in FP32, convert the normalized activation, then multiply by the weight.
    normalized = (x * inv_rms).to(tl.bfloat16).to(tl.float32)
    output = (normalized * weight).to(tl.bfloat16)
    tl.store(Y + row * WIDTH + cols, output, mask=cols < WIDTH)


@triton.jit
def _silu_mul_kernel(GATE, UP, Y, SIZE, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GATE + offsets, mask=offsets < SIZE, other=0).to(tl.float32)
    up = tl.load(UP + offsets, mask=offsets < SIZE, other=0).to(tl.float32)
    activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offsets, (activated * up).to(tl.bfloat16), mask=offsets < SIZE)


@triton.jit
def _add_kernel(X, Y, OUT, SIZE, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, mask=offsets < SIZE, other=0).to(tl.float32)
    y = tl.load(Y + offsets, mask=offsets < SIZE, other=0).to(tl.float32)
    tl.store(OUT + offsets, (x + y).to(tl.bfloat16), mask=offsets < SIZE)


def _validate(*named_tensors: tuple[str, torch.Tensor]) -> torch.device:
    device = None
    for name, value in named_tensors:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.bfloat16:
            raise TypeError(f"{name} must have dtype torch.bfloat16, got {value.dtype}")
        if value.device.type != "cuda":
            raise ValueError(f"{name} must be on CUDA, got {value.device}")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if torch.is_grad_enabled() and value.requires_grad:
            raise RuntimeError("invariant_ops support inference only; use torch.no_grad() "
                               "or torch.inference_mode()")
        if device is None:
            device = value.device
        elif value.device != device:
            raise ValueError("all inputs must be on the same CUDA device")
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError("invariant_ops require CUDA compute capability >= 8.0")
    return device


def _width(x: torch.Tensor) -> int:
    if x.ndim < 1 or x.shape[-1] <= 0:
        raise ValueError("x must have at least one dimension and positive last dimension")
    return x.shape[-1]


def linear(x: torch.Tensor, weight: torch.Tensor,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``x @ weight.T + bias`` with fixed BF16 tensor-core arithmetic.

    ``x`` is (..., K), ``weight`` is (N, K), and optional ``bias`` is (N,).
    Both non-tile-aligned widths and empty leading dimensions are supported.
    Parameters with requires_grad=True are allowed inside no_grad/inference_mode.
    """
    values = [("x", x), ("weight", weight)]
    if bias is not None:
        values.append(("bias", bias))
    device = _validate(*values)
    k = _width(x)
    if weight.ndim != 2 or weight.shape[1] != k or weight.shape[0] <= 0:
        raise ValueError("weight must have shape (N, x.shape[-1]) with N > 0")
    n = weight.shape[0]
    if bias is not None and bias.shape != (n,):
        raise ValueError("bias must have shape (weight.shape[0],)")
    rows = x.numel() // k
    output = torch.empty((*x.shape[:-1], n), device=device, dtype=torch.bfloat16)
    if rows:
        with torch.cuda.device(device):
            _linear_kernel[(triton.cdiv(rows, 16), triton.cdiv(n, 64))](
                x, weight, bias if bias is not None else x, output, rows, n, k,
                bias is not None, 16, 64, 32, num_warps=4, num_stages=2,
                enable_fp_fusion=False,
            )
    return output


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Llama RMSNorm with fixed per-row FP32 reduction and BF16 boundaries."""
    device = _validate(("x", x), ("weight", weight))
    width = _width(x)
    if weight.shape != (width,):
        raise ValueError("weight must have shape (x.shape[-1],)")
    if not isinstance(eps, (float, int)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number")
    if width > 32768:
        raise ValueError("rms_norm currently supports last dimensions <= 32768")
    output = torch.empty_like(x)
    rows = x.numel() // width
    if rows:
        with torch.cuda.device(device):
            _rms_norm_kernel[(rows,)](
                x, weight, output, width, float(eps), triton.next_power_of_2(width),
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
    return output


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute BF16 SiLU(gate), then BF16 multiplication by up, without broadcast."""
    device = _validate(("gate", gate), ("up", up))
    _width(gate)
    if gate.shape != up.shape:
        raise ValueError("gate and up must have identical shapes")
    output = torch.empty_like(gate)
    if gate.numel():
        with torch.cuda.device(device):
            _silu_mul_kernel[(triton.cdiv(gate.numel(), 256),)](
                gate, up, output, gate.numel(), 256,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
    return output


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """BF16 residual addition without broadcast or in-place mutation."""
    device = _validate(("x", x), ("y", y))
    _width(x)
    if x.shape != y.shape:
        raise ValueError("x and y must have identical shapes")
    output = torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(device):
            _add_kernel[(triton.cdiv(x.numel(), 256),)](
                x, y, output, x.numel(), 256,
                num_warps=4, num_stages=1, enable_fp_fusion=False,
            )
    return output
