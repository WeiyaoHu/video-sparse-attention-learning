"""FlashAttention-style fused attention forward kernel (Triton).

q, k, v: [B, H, N, D] CUDA tensors (fp32 / fp16 / bf16).
mask:    optional bool, broadcastable to [B, H, N, N]; True = attend.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)


@triton.jit
def _flash_fwd_kernel(
    Q, K, V, O, M, scale, N, H,
    stride_qbh, stride_qn,
    stride_kbh, stride_kn,
    stride_vbh, stride_vn,
    stride_obh, stride_on,
    stride_mb, stride_mh, stride_mm, stride_mn,
    HAS_MASK: tl.constexpr,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    # grid = (cdiv(N, BLOCK_M), B*H)
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < N

    q = tl.load(Q + bh * stride_qbh + offs_m[:, None] * stride_qn + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)

    # Online-softmax state (fp32): running max m_i, sum l_i, unnormalized output acc
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        col_ok = offs_n < N

        k = tl.load(K + bh * stride_kbh + offs_n[:, None] * stride_kn + offs_d[None, :],
                    mask=col_ok[:, None], other=0.0)
        v = tl.load(V + bh * stride_vbh + offs_n[:, None] * stride_vn + offs_d[None, :],
                    mask=col_ok[:, None], other=0.0)

        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = s * scale
        s = tl.where(col_ok[None, :], s, -float("inf"))
        if HAS_MASK:
            keep = tl.load(M + b * stride_mb + h * stride_mh
                           + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
                           mask=row_ok[:, None] & col_ok[None, :], other=0)
            s = tl.where(keep != 0, s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # Avoid exp(-inf - (-inf)) = nan for rows with no valid key yet
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)

        alpha = tl.exp(m_i - m_safe)

        p = tl.exp(s - m_safe[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if IEEE:
            acc += tl.dot(p, v, input_precision="ieee")
        else:
            # tl.dot needs matching input dtypes; accumulation stays fp32
            acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)   # fully masked rows -> 0
    out = acc / l_safe[:, None]
    tl.store(O + bh * stride_obh + offs_m[:, None] * stride_on + offs_d[None, :],
             out.to(O.dtype.element_ty), mask=row_ok[:, None])


def triton_flash_attention(q, k, v, mask=None):
    assert q.is_cuda, "Triton kernel requires CUDA tensors"
    assert q.shape == k.shape == v.shape, "q, k, v must have the same shape (self-attention only)"
    B, H, N, D = q.shape
    assert D in SUPPORTED_HEAD_DIMS, f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {D}"

    BH = B * H
    q_, k_, v_ = (t.contiguous().reshape(BH, N, D) for t in (q, k, v))
    O = torch.empty((BH, N, D), device=q.device, dtype=q.dtype)

    ieee = q.dtype == torch.float32
    # Block sizes chosen to fit shared memory on RTX 4060 (~100 KB per SM)
    if ieee:
        block_m, block_n = 32, 32
    else:
        block_m, block_n = 64, (64 if D <= 64 else 32)

    if mask is not None:
        assert mask.dtype == torch.bool, "mask must be bool"
        m = mask.to(q.device).expand(B, H, N, N).view(torch.uint8)  # expand: no copy
        has_mask, m_strides = True, m.stride()
    else:
        m, has_mask, m_strides = O, False, (0, 0, 0, 0)  # placeholder, never read

    grid = (triton.cdiv(N, block_m), BH)
    _flash_fwd_kernel[grid](
        q_, k_, v_, O, m, 1.0 / math.sqrt(D), N, H,
        q_.stride(0), q_.stride(1),
        k_.stride(0), k_.stride(1),
        v_.stride(0), v_.stride(1),
        O.stride(0), O.stride(1),
        *m_strides,
        HAS_MASK=has_mask,
        HEAD_DIM=D, BLOCK_M=block_m, BLOCK_N=block_n, IEEE=ieee,
        num_warps=4, num_stages=2,
    )
    return O.reshape(B, H, N, D)
