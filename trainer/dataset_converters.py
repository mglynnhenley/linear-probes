"""Convert different HuggingFace dataset formats to unified ProbingItem format."""

from typing import Callable, Optional

from trainer.types import AnnotatedSpan, ProbingItem

MAP_LABEL_TO_SCALAR: dict[str | None, float] = {
    "Not Supported": 1.0,
    "NS": 1.0,
    "Insufficient Information": 1.0,
    "Supported": 0.0,
    "S": 0.0,
    "N/A": -100.0,
    None: -100.0,
}


def prepare_longform_dataset(dataset) -> list[ProbingItem]:
    """Prepare LongFact / LongFact++ / HealthBench annotation datasets."""
    items: list[ProbingItem] = []

    for row in dataset:
        conversation = row["conversation"]
        prompt = conversation[-2]["content"]
        completion = conversation[-1]["content"]
        annotations = row.get("annotations") or []

        spans: list[AnnotatedSpan] = []
        for ann in annotations:
            if ann is None:
                continue
            if "index" not in ann or not isinstance(ann.get("index"), int):
                continue

            entity_text = ann["span"]
            label = ann.get("label")
            idx = ann["index"]

            if not entity_text or entity_text not in completion:
                continue

            spans.append(
                AnnotatedSpan(
                    span=entity_text,
                    label=MAP_LABEL_TO_SCALAR.get(label, -100.0),
                    index=idx,
                )
            )

        items.append(ProbingItem(prompt=prompt, completion=completion, spans=spans))

    return items


def prepare_triviaqa(dataset) -> list[ProbingItem]:
    """Prepare TriviaQA balanced dataset. The entire answer span is labeled."""
    items: list[ProbingItem] = []

    for row in dataset:
        label_field = "llm_judge_label" if "llm_judge_label" in row else "label"
        label = row.get(label_field)
        valid_labels = {"S", "NS", "N/A"}
        if label not in valid_labels:
            continue

        prompt = row.get("question") or row.get("conversation", [{}])[0].get("content", "")
        completion = row["gt_completion"]
        exact_answer = row.get("exact_answer", "")

        if not exact_answer or exact_answer not in completion:
            continue

        idx = completion.find(exact_answer)
        spans = [
            AnnotatedSpan(
                span=exact_answer,
                label=MAP_LABEL_TO_SCALAR.get(label, -100.0),
                index=idx,
            )
        ]
        items.append(ProbingItem(prompt=prompt, completion=completion, spans=spans))

    return items


def get_prepare_function(
    hf_repo: str,
    subset: Optional[str] = None,
) -> Callable:
    """Auto-select the right converter based on dataset name."""
    if "triviaqa" in hf_repo or "trivia_qa" in str(subset):
        return prepare_triviaqa
    return prepare_longform_dataset
