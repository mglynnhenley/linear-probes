"""Claude API client for entity annotation with web search."""

import logging
from typing import Optional

import anthropic

from annotator.aligner import assign_span_positions
from annotator.models import AnnotatedSpan
from annotator.parser import parse_annotation_response
from annotator.prompts import format_annotation_prompt

logger = logging.getLogger(__name__)


async def annotate_completion(
    instruction: str,
    completion: str,
    api_key: str,
    model_id: str = "claude-sonnet-4-20250514",
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> Optional[list[AnnotatedSpan]]:
    """
    Annotate a completion using Claude with web search.

    Returns a list of AnnotatedSpan with positions assigned, or None on failure.
    """
    client = anthropic.AsyncAnthropic(api_key=api_key)
    prompt = format_annotation_prompt(instruction, completion)

    try:
        response = await client.messages.create(
            model=model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 10,
                }
            ],
            messages=[{"role": "user", "content": prompt}],
        )

        text_content = ""
        for block in response.content:
            if block.type == "text":
                text_content += block.text

        if not text_content:
            logger.error("No text content in Claude response")
            return None

        spans = parse_annotation_response(text_content)
        spans = assign_span_positions(spans, completion)
        return spans

    except Exception as e:
        logger.error(f"Error annotating completion: {e}")
        return None
