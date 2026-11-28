"""Unfused dense attention in Triton: separate QK^T, softmax and PV kernels.

S and P are materialized in global memory ([B*H, N, N]), so memory is O(N^2).

q, k, v: [B, H, N, D] CUDA tensors (fp32 / fp16 / bf16).
mask:    optional bool, broadcastable to [B, H, N, N]; True = attend.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)


# S = Q K^T * scale; grid = (cdiv(N, BLOCK_M), cdiv(N, BLOCK_N), B*H)
@triton.jit
def _qk_kernel(
    Q, K, S, scale, N,
    stride_qbh, stride_qn,
    stride_kbh, stride_kn,
    stride_sbh, stride_sm,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bh = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(Q + bh * stride_qbh + offs_m[:, None] * stride_qn + offs_d[None, :],
                mask=offs_m[:, None] < N, other=0.0)
    k = tl.load(K + bh * stride_kbh + offs_n[:, None] * stride_kn + offs_d[None, :],
                mask=offs_n[:, None] < N, other=0.0)

    # Force IEEE for fp32; default TF32 is not accurate enough for the fp32 tests
    if IEEE:
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
    s = s * scale

    tl.store(S + bh * stride_sbh + offs_m[:, None] * stride_sm + offs_n[None, :],
             s.to(S.dtype.element_ty),
             mask=(offs_m[:, None] < N) & (offs_n[None, :] < N))


# P = softmax(S) row-wise; grid = (N, B*H).
# Fixed BLOCK, looped along the row (a whole-row block hangs ptxas at N = 8192, see legacy/).
# Pass 1: per-lane online max/sum, then reduce. Pass 2: write exp(x - m) / l.
@triton.jit
def _softmax_kernel(
    S, P, M, N, H,
    stride_sbh, stride_sm,
    stride_pbh, stride_pm,
    stride_mb, stride_mh, stride_mm, stride_mn,
    HAS_MASK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    s_row = S + bh * stride_sbh + row * stride_sm
    p_row = P + bh * stride_pbh + row * stride_pm
    m_row = M + b * stride_mb + h * stride_mh + row * stride_mm
    offs = tl.arange(0, BLOCK)

    # Pass 1
    m_i = tl.full([BLOCK], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    for start in range(0, N, BLOCK):
        cols = start + offs
        valid = cols < N
        x = tl.load(s_row + cols, mask=valid, other=-float("inf")).to(tl.float32)
        if HAS_MASK:
            keep = tl.load(m_row + cols * stride_mn, mask=valid, other=0)
            x = tl.where(keep != 0, x, -float("inf"))
        m_new = tl.maximum(m_i, x)
        seen = m_new != -float("inf")  # avoid nan before the first valid value
        alpha = tl.where(seen, tl.exp(m_i - m_new), 0.0)
        l_i = l_i * alpha + tl.where(seen, tl.exp(x - m_new), 0.0)
        m_i = m_new

    m = tl.max(m_i, axis=0)
    l = tl.sum(tl.where(m_i != -float("inf"), l_i * tl.exp(m_i - m), 0.0), axis=0)

    # Pass 2
    for start in range(0, N, BLOCK):
        cols = start + offs
        valid = cols < N
        x = tl.load(s_row + cols, mask=valid, other=-float("inf")).to(tl.float32)
        if HAS_MASK:
            keep = tl.load(m_row + cols * stride_mn, mask=valid, other=0)
            x = tl.where(keep != 0, x, -float("inf"))
        p = tl.exp(x - m) / l
        tl.store(p_row + cols, p.to(P.dtype.element_ty), mask=valid)


# O = P V; grid = (cdiv(N, BLOCK_M), B*H)
@triton.jit
def _pv_kernel(
    P, V, O, N,
    stride_pbh, stride_pm,
    stride_vbh, stride_vn,
    stride_obh, stride_om,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, HEAD_DIM)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for start in range(0, N, BLOCK_K):
        k_idx = start + offs_k
        p = tl.load(P + bh * stride_pbh + offs_m[:, None] * stride_pm + k_idx[None, :],
                    mask=(offs_m[:, None] < N) & (k_idx[None, :] < N), other=0.0)
        v = tl.load(V + bh * stride_vbh + k_idx[:, None] * stride_vn + offs_d[None, :],
                    mask=k_idx[:, None] < N, other=0.0)
        if IEEE:
            acc += tl.dot(p, v, input_precision="ieee")
        else:
            acc += tl.dot(p, v)

    tl.store(O + bh * stride_obh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N)


def triton_dense_attention(q, k, v, mask=None):
    assert q.is_cuda, "Triton kernel requires CUDA tensors"
    assert q.shape == k.shape == v.shape, "q, k, v must have the same shape (self-attention only)"
    B, H, N, D = q.shape
    assert D in SUPPORTED_HEAD_DIMS, f"head_dim must be one of {SUPPORTED_HEAD_DIMS}, got {D}"

    BH = B * H
    q_, k_, v_ = (t.contiguous().reshape(BH, N, D) for t in (q, k, v))
    # S and P use the input dtype, matching the naive baseline's memory footprint
    S = torch.empty((BH, N, N), device=q.device, dtype=q.dtype)
    P = torch.empty_like(S)
    O = torch.empty((BH, N, D), device=q.device, dtype=q.dtype)

    ieee = q.dtype == torch.float32
    # Smaller blocks for fp32 to fit shared memory
    blk = 32 if ieee else 64

    # kernel 1
    grid = (triton.cdiv(N, blk), triton.cdiv(N, blk), BH)
    _qk_kernel[grid](
        q_, k_, S, 1.0 / math.sqrt(D), N,
        q_.stride(0), q_.stride(1),
        k_.stride(0), k_.stride(1),
        S.stride(0), S.stride(1),
        HEAD_DIM=D, BLOCK_M=blk, BLOCK_N=blk, IEEE=ieee,
        num_warps=4,
    )

    # kernel 2
    if mask is not None:
        assert mask.dtype == torch.bool, "mask must be bool"
        m = mask.to(q.device).expand(B, H, N, N).view(torch.uint8)  # expand: no copy
        has_mask, m_strides = True, m.stride()
    else:
        m, has_mask, m_strides = S, False, (0, 0, 0, 0)  # placeholder, never read
    _softmax_kernel[(N, BH)](
        S, P, m, N, H,
        S.stride(0), S.stride(1),
        P.stride(0), P.stride(1),
        *m_strides,
        HAS_MASK=has_mask, BLOCK=1024,
        num_warps=4,
    )

    # kernel 3
    _pv_kernel[(triton.cdiv(N, 64), BH)](
        P, v_, O, N,
        P.stride(0), P.stride(1),
        v_.stride(0), v_.stride(1),
        O.stride(0), O.stride(1),
        HEAD_DIM=D, BLOCK_M=64, BLOCK_K=32, IEEE=ieee,
        num_warps=4, num_stages=2,
    )

    return O.reshape(B, H, N, D)
