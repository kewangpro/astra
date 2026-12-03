"""Prefix-match reward for reinforcement pre-training.

Reward is 1 only when the predicted continuation is a byte-for-byte prefix of
the ground-truth continuation and its byte length lands on a token boundary.
Anything else — a wrong token, or a cut in the middle of a token — is 0.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence


def boundary_lengths(token_pieces: Sequence[str]) -> set[int]:
    """Cumulative UTF-8 byte lengths of successive token pieces."""
    acc = 0
    bounds: set[int] = set()
    for piece in token_pieces:
        acc += len(piece.encode("utf-8"))
        bounds.add(acc)
    return bounds


def prefix_match_reward(
    prediction: str,
    continuation: str,
    token_pieces: Optional[Sequence[str]] = None,
) -> float:
    """1 if ``prediction`` is an exact token-boundary prefix of ``continuation``.

    ``token_pieces`` must concatenate to ``continuation``. When omitted, the
    only valid boundary is the full continuation (a single span).
    """
    pred_b = (prediction or "").encode("utf-8")
    gt_b = (continuation or "").encode("utf-8")
    length = len(pred_b)
    if length == 0 or length > len(gt_b) or gt_b[:length] != pred_b:
        return 0.0
    if token_pieces is None:
        bounds = {len(gt_b)} if gt_b else set()
    else:
        bounds = boundary_lengths(token_pieces)
    if length not in bounds:
        return 0.0
    return 1.0


def extract_prediction(completion: str) -> str:
    """Text the model offers as the next span.

    Prefer the span after a closing think tag. Otherwise the last non-empty line.
    """
    text = completion or ""
    lower = text.lower()
    close = lower.rfind("</think>")
    if close >= 0:
        text = text[close + len("</think>"):]
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return text.strip()


def pieces_from_token_ids(
    token_ids: Iterable[int],
    decode_one,
) -> list[str]:
    """Decode each id on its own so byte lengths match tokenizer boundaries."""
    return [decode_one([int(tid)]) for tid in token_ids]
