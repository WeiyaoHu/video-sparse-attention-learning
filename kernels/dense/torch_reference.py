"""PyTorch dense attention baselines.

Shared interface for all kernels in this repo:
    q, k, v : [B, H, N, D]
    mask    : optional bool, broadcastable to [B, H, N, N]; True = attend (same as SDPA)
    returns : [B, H, N, D]
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def naive_attention(q, k, v, mask=None):
    """Explicit QK^T -> softmax -> PV with [B, H, N, N] intermediates."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # QK^T
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)  # Softmax
    return torch.matmul(probs, v)  # PV


def sdpa_attention(q, k, v, mask=None):
    """torch.nn.functional.scaled_dot_product_attention."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def reference_attention(q, k, v, mask=None):
    """float64 reference for correctness checks only."""
    return naive_attention(q.double(), k.double(), v.double(), mask)
