"""Pydantic data models for the annotation pipeline."""

from pydantic import BaseModel, ConfigDict


class AnnotatedSpan(BaseModel):
    """A labeled entity span in a completion."""

    span: str
    index: int | None = None
    label: str | None = None
    reasoning: str = ""


class DatasetItem(BaseModel):
    """A single item from a HuggingFace dataset with optional annotations."""

    model_config = ConfigDict(extra="allow")

    conversation: list[dict]
    annotations: list[AnnotatedSpan] | None = None
