"""Parse Claude's annotation responses into structured spans."""

import json
import logging

from annotator.models import AnnotatedSpan

logger = logging.getLogger(__name__)


def parse_annotation_response(response_text: str) -> list[AnnotatedSpan]:
    """Parse Claude's JSON response into a list of AnnotatedSpan objects."""
    text = response_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        raw_spans = json.loads(text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON from response: {e}")
        return []

    if not isinstance(raw_spans, list):
        logger.error(f"Expected a JSON array, got {type(raw_spans)}")
        return []

    spans = []
    for raw in raw_spans:
        try:
            span = AnnotatedSpan(
                span=raw.get("span", ""),
                label=raw.get("label"),
                reasoning=raw.get("reasoning", ""),
            )
            spans.append(span)
        except Exception as e:
            logger.warning(f"Skipping invalid span: {e}")

    return spans
