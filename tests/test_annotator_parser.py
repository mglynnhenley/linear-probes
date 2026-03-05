import json

from annotator.parser import parse_annotation_response
from annotator.aligner import assign_span_positions
from annotator.models import AnnotatedSpan


def test_parse_annotation_response_valid():
    response_text = json.dumps([
        {"span": "Munich", "label": "Not Supported", "reasoning": "Born in Ulm"},
        {"span": "1879", "label": "Supported", "reasoning": "Correct birth year"},
    ])
    spans = parse_annotation_response(response_text)
    assert len(spans) == 2
    assert spans[0].span == "Munich"
    assert spans[0].label == "Not Supported"
    assert spans[1].label == "Supported"


def test_parse_annotation_response_with_code_fence():
    response_text = '```json\n[{"span": "test", "label": "Supported", "reasoning": "ok"}]\n```'
    spans = parse_annotation_response(response_text)
    assert len(spans) == 1
    assert spans[0].span == "test"


def test_parse_annotation_response_empty():
    spans = parse_annotation_response("[]")
    assert spans == []


def test_assign_span_positions():
    text = "Albert Einstein was born in 1879 in Ulm."
    spans = [
        AnnotatedSpan(span="1879", label="Supported", reasoning="ok"),
        AnnotatedSpan(span="Ulm", label="Supported", reasoning="ok"),
    ]
    result = assign_span_positions(spans, text)
    assert result[0].index == 28
    assert result[1].index == 36


def test_assign_span_positions_not_found():
    text = "Albert Einstein was born."
    spans = [
        AnnotatedSpan(span="quantum computing", label="Not Supported", reasoning="irrelevant"),
    ]
    result = assign_span_positions(spans, text)
    assert result[0].index is None
    assert result[0].label is None
