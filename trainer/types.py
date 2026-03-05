"""Core data types for probe training."""

from dataclasses import dataclass, field


@dataclass
class AnnotatedSpan:
    """A labeled span with numeric label for training."""

    span: str
    label: float  # 0.0 = supported, 1.0 = hallucinated, -100.0 = ignore
    index: int


@dataclass
class ProbingItem:
    """A single training example: prompt + completion + labeled spans."""

    prompt: str
    completion: str
    spans: list[AnnotatedSpan] = field(default_factory=list)
