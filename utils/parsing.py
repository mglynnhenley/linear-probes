"""Parsing utilities for validating data against Pydantic models."""

import json
import logging
from typing import Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def validate_dicts_to_pydantic(
    items: list[dict],
    model_class: Type[T],
    skip_invalid: bool = True,
) -> list[T]:
    """Validate a list of dicts against a Pydantic model, optionally skipping invalid items."""
    validated = []
    for item in items:
        try:
            validated.append(model_class.model_validate(item))
        except Exception as e:
            if skip_invalid:
                logger.warning(f"Skipping invalid item: {e}")
            else:
                raise
    return validated


def parse_and_validate_json(text: str) -> list[dict]:
    """Extract and parse JSON from text that may contain markdown code fences."""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    return json.loads(text)
