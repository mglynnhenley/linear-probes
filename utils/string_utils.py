"""String matching utilities for aligning annotation spans to text."""

import difflib
from typing import Optional


def try_matching_span_in_text(
    span: str,
    text: str,
    cur_idx: int = 0,
    min_similarity: float = 0.6,
) -> tuple[Optional[str], Optional[int]]:
    """
    Try to find a span in text, starting from cur_idx.
    First tries exact match, then falls back to fuzzy matching.

    Returns:
        (matched_text, start_index) or (None, None) if no match found.
    """
    # Try exact match first
    idx = text.find(span, cur_idx)
    if idx != -1:
        return span, idx

    # Fuzzy matching: slide a window over text and find best match
    span_len = len(span)
    best_match = None
    best_ratio = min_similarity
    best_idx = None

    for window_size in range(max(1, span_len - 5), span_len + 6):
        for i in range(cur_idx, len(text) - window_size + 1):
            candidate = text[i : i + window_size]
            ratio = difflib.SequenceMatcher(None, span.lower(), candidate.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = candidate
                best_idx = i

    return best_match, best_idx
