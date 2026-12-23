"""Triton AOT kernel for rotary position embeddings (RoPE)."""

import triton
import triton.language as tl


@triton.jit
def rotary_kernel(
    q,
    k,
    cos,
    sin,
    out_q,
    out_k,
    q_total_pairs,
    k_total_pairs,
    start_pos,
    head_dim: tl.constexpr,
    seq: tl.constexpr,
    rotary_pairs: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Rotates (i, i + rotary_pairs) element pairs of ``q`` and ``k``.

    This is rotate-half RoPE, as Qwen uses: dimension ``i`` of the rotary
    prefix is paired with ``i + rotary_pairs`` rather than with its neighbor.
    Each lane processes one pair index in both tensors, applying
    ``(x0, x1) -> (x0 * cos - x1 * sin, x0 * sin + x1 * cos)``, and is masked
    separately for queries and keys because grouped-query attention gives keys
    fewer heads. Elements past ``2 * rotary_pairs`` in each head vector are not
    written. Launch grid: ``(cdiv(max(q_total_pairs, k_total_pairs), BLOCK),)``.

    Args:
        q: Pointer to the contiguous query tensor, flattened to
            ``[vectors, head_dim]`` with ``seq`` as the fastest vector index.
        k: Pointer to the key tensor, same layout as ``q`` but possibly with
            fewer vectors.
        cos: Pointer to the ``[max_positions, rotary_pairs]`` cosine table.
        sin: Pointer to the ``[max_positions, rotary_pairs]`` sine table.
        out_q: Pointer to the output query tensor, same layout as ``q``.
        out_k: Pointer to the output key tensor, same layout as ``k``.
        q_total_pairs: Number of rotated query pairs
            (``query vectors * rotary_pairs``).
        k_total_pairs: Number of rotated key pairs
            (``key vectors * rotary_pairs``).
        start_pos: Position of the first token (offset into the tables): the
            node's start position plus the run's position offset.
        head_dim: Size of each head vector.
        seq: Number of tokens per sequence.
        rotary_pairs: Number of rotated pairs per head vector.
        BLOCK: Number of pairs per program instance.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q_mask = offs < q_total_pairs
    k_mask = offs < k_total_pairs
    mask = q_mask | k_mask
    # Decompose the flat pair index into (vector, token, pair-in-vector).
    pair = offs % rotary_pairs
    token = (offs // rotary_pairs) % seq
    vector = offs // rotary_pairs
    base = vector * head_dim
    c = tl.load(cos + (start_pos + token) * rotary_pairs + pair, mask=mask, other=1.0)
    s = tl.load(sin + (start_pos + token) * rotary_pairs + pair, mask=mask, other=0.0)
    # Qwen uses rotate-half RoPE: dimension i in the rotary prefix is paired
    # with i + rotary_pairs, rather than pairing adjacent dimensions.
    q0 = tl.load(q + base + pair, mask=q_mask, other=0.0)
    q1 = tl.load(q + base + pair + rotary_pairs, mask=q_mask, other=0.0)
    k0 = tl.load(k + base + pair, mask=k_mask, other=0.0)
    k1 = tl.load(k + base + pair + rotary_pairs, mask=k_mask, other=0.0)
    tl.store(out_q + base + pair, q0 * c - q1 * s, mask=q_mask)
    tl.store(out_q + base + pair + rotary_pairs, q0 * s + q1 * c, mask=q_mask)
    tl.store(out_k + base + pair, k0 * c - k1 * s, mask=k_mask)
    tl.store(out_k + base + pair + rotary_pairs, k0 * s + k1 * c, mask=k_mask)
