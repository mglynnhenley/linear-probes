"""Align annotation spans to exact positions in the original text."""

import logging

from annotator.models import AnnotatedSpan
from utils.string_utils import try_matching_span_in_text

logger = logging.getLogger(__name__)


def assign_span_positions(
    spans: list[AnnotatedSpan],
    text: str,
    min_similarity: float = 0.8,
) -> list[AnnotatedSpan]:
    """
    Assign character positions to spans by matching them against the text.
    Spans that can't be found get index=None and label=None.
    """
    results = []
    cur_idx = 0
    used_positions: set[int] = set()

    for span in spans:
        matched_text, matched_idx = try_matching_span_in_text(
            span.span,
            text,
            cur_idx=cur_idx,
            min_similarity=min_similarity,
        )

        if matched_text is None or matched_idx is None:
            logger.warning(f"Could not locate span {repr(span.span)} in text")
            span.label = None
            span.index = None
            results.append(span)
            continue

        span_positions = set(range(matched_idx, matched_idx + len(matched_text)))
        if span_positions.issubset(used_positions):
            logger.warning(f"Span {repr(span.span)} overlaps with already-matched span")
            continue

        if matched_text != span.span:
            logger.info(f"Fuzzy matched {repr(span.span)} to {repr(matched_text)}")

        span.span = matched_text
        span.index = matched_idx
        results.append(span)

        used_positions.update(span_positions)
        cur_idx = max(cur_idx, matched_idx + len(matched_text))

    return results
