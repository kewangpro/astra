"""Prefix-match reward for reinforcement pre-training (arXiv:2506.08007).

Reward is 1 only when the predicted continuation is a byte-for-byte prefix of
the ground-truth continuation and its byte length lands on a token boundary.
Anything else — a wrong token, or a cut in the middle of a token — is 0.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

_PREDICTION_TAG_RE = re.compile(
    r"<prediction>(.*?)</prediction>", re.IGNORECASE | re.DOTALL,
)
_PREDICTION_LABEL_RE = re.compile(r"PREDICTION\s*:", re.IGNORECASE)


def encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` without inserting BOS/EOS special tokens when supported."""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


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
    """Text the model offers as the next span, preserving meaningful leading spaces.

    Resolution order:
    1. Content inside the last ``<prediction>...</prediction>`` tag (verbatim).
    2. Text after the last closing ``</think>`` tag (leading/trailing newlines
       trimmed, leading spaces on the prediction line preserved so BPE/SP
       space-prefixed tokens like ``" world"`` can match byte-for-byte).
    3. Text after the last ``PREDICTION:`` marker if present.
    4. Last non-empty line (preserving leading spaces, trimming ``\\r\\n``).
    """
    text = completion or ""
    tag_matches = list(_PREDICTION_TAG_RE.finditer(text))
    if tag_matches:
        inner = tag_matches[-1].group(1)
        return inner.strip("\r\n")

    lower = text.lower()
    close = lower.rfind("</think>")
    if close >= 0:
        text = text[close + len("</think>"):]

    label_matches = list(_PREDICTION_LABEL_RE.finditer(text))
    if label_matches:
        after_label = text[label_matches[-1].end():]
        # Strip newlines right after the label; keep spaces on the prediction line
        # unless there is a single space directly after ``PREDICTION:`` on the
        # same line and nothing else distinguishes it from formatting.
        lines = [ln.rstrip("\r\n") for ln in after_label.splitlines() if ln.strip()]
        if lines:
            return lines[-1]

    for line in reversed(text.splitlines()):
        cleaned = line.rstrip("\r\n")
        if cleaned.strip():
            return cleaned
    return text.strip("\r\n")


def pieces_from_token_ids(
    token_ids: Iterable[int],
    decode_one,
) -> list[str]:
    """Decode each id on its own so byte lengths match tokenizer boundaries."""
    return [decode_one([int(tid)]) for tid in token_ids]
