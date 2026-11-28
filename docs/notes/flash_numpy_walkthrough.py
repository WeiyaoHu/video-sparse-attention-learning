"""NumPy reference of the tiled online-softmax algorithm in kernels/flash/triton_flash.py.

Runs on CPU and checks against standard attention (ragged N, block mask, fully masked rows):
    python docs/notes/flash_numpy_walkthrough.py
"""

from __future__ import annotations

import numpy as np


def standard_attention(q, k, v, mask=None):
    """Standard attention with full N x N S and P. q, k, v: [N, D]."""
    s = q @ k.T / np.sqrt(q.shape[1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    m = s.max(axis=1, keepdims=True)
    m = np.where(np.isneginf(m), 0.0, m)
    p = np.exp(s - m)
    l = p.sum(axis=1, keepdims=True)
    return np.where(l > 0, p @ v / np.where(l > 0, l, 1.0), 0.0)


def flash_attention(q, k, v, mask=None, BLOCK_M=64, BLOCK_N=64):
    """Tiled attention with online softmax."""
    N, D = q.shape
    scale = 1.0 / np.sqrt(D)
    out = np.zeros_like(q)

    for row0 in range(0, N, BLOCK_M):                 # one Triton program per iteration
        rows = np.arange(row0, min(row0 + BLOCK_M, N))
        q_blk = q[rows]

        m_i = np.full(len(rows), -np.inf)
        l_i = np.zeros(len(rows))
        acc = np.zeros((len(rows), D))

        for col0 in range(0, N, BLOCK_N):
            cols = np.arange(col0, min(col0 + BLOCK_N, N))
            k_blk, v_blk = k[cols], v[cols]

            s = q_blk @ k_blk.T * scale
            if mask is not None:
                s = np.where(mask[np.ix_(rows, cols)], s, -np.inf)

            m_new = np.maximum(m_i, s.max(axis=1))
            m_safe = np.where(np.isneginf(m_new), 0.0, m_new)

            with np.errstate(invalid="ignore"):
                alpha = np.exp(m_i - m_safe)
            p = np.exp(s - m_safe[:, None])

            l_i = l_i * alpha + p.sum(axis=1)
            acc = acc * alpha[:, None] + p @ v_blk
            m_i = m_new

        l_safe = np.where(l_i > 0, l_i, 1.0)
        out[rows] = acc / l_safe[:, None]
    return out


def _check(name, N, D, mask=None, **blocks):
    rng = np.random.default_rng(N + D)
    q, k, v = (rng.standard_normal((N, D)) for _ in range(3))
    ref = standard_attention(q, k, v, mask)
    got = flash_attention(q, k, v, mask, **blocks)
    err = np.abs(got - ref).max()
    print(f"{name:<38} N={N:<5} D={D:<4} max|diff| = {err:.2e}")
    assert err < 1e-10, name


if __name__ == "__main__":
    _check("dense, N multiple of block", 512, 64)
    _check("dense, N=1000 (ragged last block)", 1000, 64)
    _check("dense, D=128, BLOCK_N=32", 1000, 128, BLOCK_M=64, BLOCK_N=32)

    rng = np.random.default_rng(0)
    nb = (1000 + 63) // 64
    bm = (rng.random((nb, nb)) < 0.125) | np.eye(nb, dtype=bool)
    block_mask = np.kron(bm, np.ones((64, 64), dtype=bool))[:1000, :1000]
    _check("block-sparse mask (12.5% density)", 1000, 64, block_mask)

    # Leading key blocks fully masked: exercises the -inf / nan handling
    late = np.zeros((300, 300), dtype=bool)
    late[:, 250:] = True
    _check("rows see only the last key block", 300, 64, late)

    empty = np.ones((256, 256), dtype=bool)
    empty[10] = False                                   # fully masked row -> zeros
    _check("one fully masked row", 256, 64, empty)

    print("all checks passed")
