"""Entropy-based token filtering for Reinforcement Pre-Training (arXiv:2506.08007).

Computes top-K next-token Shannon entropy from a small proxy model (or caller-
supplied entropy scorer) so RPT spends GRPO rollouts on high-uncertainty token
positions rather than trivially predictable tokens.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

from astrapretrain.prefix_reward import encode_no_special, pieces_from_token_ids


def top_k_shannon_entropy(logits_row: Sequence[float], top_k: int = 16) -> float:
    """Shannon entropy (nats) over the softmax of the top-``top_k`` logits.

    Pure Python so callers and unit tests do not require MLX or NumPy.
    """
    vals = [float(x) for x in logits_row]
    if not vals:
        return 0.0
    k = max(1, min(int(top_k), len(vals)))
    if k < len(vals):
        vals = sorted(vals, reverse=True)[:k]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    total = sum(exps)
    if total <= 0.0:
        return 0.0
    entropy = 0.0
    for e in exps:
        p = e / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return entropy


def select_high_entropy_positions(
    entropies: Sequence[float],
    *,
    min_entropy: float = 0.5,
    top_fraction: Optional[float] = None,
    min_prefix_tokens: int = 8,
    max_positions_per_doc: int = 8,
    min_spacing: int = 1,
) -> list[int]:
    """Select token indices ``t`` suitable as RPT prediction points.

    ``entropies[t]`` is the uncertainty of predicting token ``t`` given ``[:t]``.
    Returns indices sorted in ascending token order.
    """
    n = len(entropies)
    start = max(1, int(min_prefix_tokens))
    if start >= n:
        return []

    candidates = [
        (t, float(entropies[t]))
        for t in range(start, n)
        if float(entropies[t]) >= float(min_entropy)
    ]
    if not candidates:
        return []

    # Sort by highest entropy first, breaking ties by earlier position.
    candidates.sort(key=lambda item: (-item[1], item[0]))

    if top_fraction is not None and 0.0 < float(top_fraction) < 1.0:
        keep_n = max(1, int(math.ceil(len(candidates) * float(top_fraction))))
        candidates = candidates[:keep_n]

    cap = max(1, int(max_positions_per_doc))
    spacing = max(1, int(min_spacing))
    chosen: list[int] = []
    for pos, _ent in candidates:
        if all(abs(pos - existing) >= spacing for existing in chosen):
            chosen.append(pos)
            if len(chosen) >= cap:
                break
    chosen.sort()
    return chosen


def score_document_entropies(
    proxy_model: Any,
    token_ids: Sequence[int],
    *,
    top_k: int = 16,
    max_seq_length: int = 1024,
) -> list[float]:
    """Single forward pass of an MLX proxy model → per-position top-K entropy.

    Position 0 has entropy 0.0 (no prefix). For ``t >= 1``, ``entropies[t]`` is
    the top-``top_k`` Shannon entropy of the distribution predicting ``token_ids[t]``
    from ``token_ids[:t]``.
    """
    ids = [int(tid) for tid in token_ids[: int(max_seq_length)]]
    if len(ids) < 2:
        return [0.0] * len(ids)

    import mlx.core as mx
    import mlx.nn as nn

    inp = mx.array(ids[:-1], dtype=mx.uint32)[None]
    logits = proxy_model(inp)[0].astype(mx.float32)  # [T-1, V]
    vocab = int(logits.shape[-1])
    k = max(1, min(int(top_k), vocab))
    if k < vocab:
        # Take top-k logits per step via partition (descending)
        part = mx.partition(logits, vocab - k, axis=-1)[:, vocab - k :]
        top_logits = part
    else:
        top_logits = logits
    log_probs = nn.log_softmax(top_logits, axis=-1)
    probs = mx.exp(log_probs)
    ent = -mx.sum(probs * log_probs, axis=-1)
    mx.eval(ent)
    mx.clear_cache()
    return [0.0] + [float(x) for x in ent.tolist()]


def build_entropy_filtered_cases(
    rows: Sequence[dict],
    *,
    tokenizer: Any,
    proxy_model: Any = None,
    entropy_fn: Optional[Callable[[list[int]], Sequence[float]]] = None,
    top_k: int = 16,
    min_entropy: float = 0.5,
    top_fraction: Optional[float] = None,
    min_prefix_tokens: int = 8,
    continuation_tokens: int = 8,
    max_positions_per_doc: int = 8,
    min_spacing: int = 2,
    max_seq_length: int = 1024,
) -> list[dict]:
    """Extract high-entropy token-boundary prefix cases from ``{"text"}`` rows.

    Either ``entropy_fn`` or ``proxy_model`` must be provided.
    """
    if entropy_fn is None:
        if proxy_model is None:
            raise ValueError("build_entropy_filtered_cases requires proxy_model or entropy_fn")

        def _default_entropy_fn(ids: list[int]) -> list[float]:
            return score_document_entropies(
                proxy_model, ids, top_k=top_k, max_seq_length=max_seq_length,
            )

        entropy_fn = _default_entropy_fn

    span = max(1, int(continuation_tokens))
    cases: list[dict] = []
    for doc_idx, row in enumerate(rows):
        text = row.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        all_ids = encode_no_special(tokenizer, text)[: int(max_seq_length)]
        if len(all_ids) <= int(min_prefix_tokens):
            continue
        entropies = list(entropy_fn(all_ids))
        positions = select_high_entropy_positions(
            entropies,
            min_entropy=min_entropy,
            top_fraction=top_fraction,
            min_prefix_tokens=min_prefix_tokens,
            max_positions_per_doc=max_positions_per_doc,
            min_spacing=min_spacing,
        )
        for pos in positions:
            cont_ids = all_ids[pos : pos + span]
            if not cont_ids:
                continue
            pieces = pieces_from_token_ids(cont_ids, tokenizer.decode)
            continuation = "".join(pieces)
            if not continuation:
                continue
            context = tokenizer.decode(all_ids[:pos])
            cases.append({
                "id": f"p{doc_idx}_t{pos}",
                "context": context,
                "continuation": continuation,
                "token_pieces": pieces,
                "entropy": float(entropies[pos]),
                "token_index": int(pos),
            })
    return cases
