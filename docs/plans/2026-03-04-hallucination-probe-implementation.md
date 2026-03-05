# Hallucination Probe MVP — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an end-to-end hallucination detection system that annotates LLM text with Claude, trains a linear probe on hidden states, and serves real-time probe scores via Streamlit.

**Architecture:** Three microservices (Annotator, Trainer, Inference+UI) communicating via HuggingFace Hub datasets and PyTorch weight files. All data flows through HF. Modal for GPU compute.

**Tech Stack:** Python 3.10+, PyTorch, Transformers, Anthropic SDK, Modal, Streamlit, HuggingFace datasets, Pydantic, uv

**Reference:** [obalcells/hallucination_probes](https://github.com/obalcells/hallucination_probes) — study this codebase for patterns, especially `probe/`, `annotation_pipeline/`, and `demo/`.

**Design doc:** `docs/plans/2026-03-04-hallucination-probe-design.md`

---

## Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `annotator/__init__.py`
- Create: `trainer/__init__.py`
- Create: `inference/__init__.py`
- Create: `app/__init__.py`
- Create: `utils/__init__.py`
- Create: `scripts/__init__.py`
- Create: `configs/train_config.yaml`
- Create: `configs/eval_config.yaml`

**Step 1: Initialize git repo**

```bash
cd "/Users/matildaglynn/Documents/projects/linear probes"
git init
```

**Step 2: Create `pyproject.toml`**

```toml
[project]
name = "hallucination-probes"
version = "0.1.0"
description = "Real-time hallucination detection using linear probes on LLM hidden states"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.0",
    "transformers>=4.40",
    "datasets",
    "anthropic>=0.40.0",
    "pydantic>=2.0",
    "pyyaml",
    "modal",
    "streamlit>=1.30",
    "requests",
    "scikit-learn",
    "tqdm",
    "python-dotenv",
]

[project.optional-dependencies]
dev = [
    "pytest",
    "pytest-asyncio",
]
train = [
    "wandb",
    "vllm",
]
```

**Step 3: Create `.gitignore`**

```
__pycache__/
*.pyc
.env
data/
*.pt
*.pth
wandb/
.venv/
.uv/
.modal/
```

**Step 4: Create `.env.example`**

```bash
ANTHROPIC_API_KEY=sk-ant-...
HF_TOKEN=hf_...
HF_WRITE_TOKEN=hf_...
WANDB_API_KEY=...
```

**Step 5: Create all `__init__.py` files and directories**

```bash
mkdir -p annotator trainer inference app utils scripts configs data/annotations data/probes tests
touch annotator/__init__.py trainer/__init__.py inference/__init__.py app/__init__.py utils/__init__.py scripts/__init__.py
```

**Step 6: Create `configs/train_config.yaml`**

```yaml
probe_config:
  probe_id: "llama3_1_8b_linear"
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  layer: 16

wandb_project: "hallucination-probes"
upload_to_hf: false

per_device_train_batch_size: 4
per_device_eval_batch_size: 4
probe_head_lr: 1e-3
max_steps: 1000
eval_steps: 100
logging_steps: 10
seed: 42

train_datasets:
  - dataset_id: "llama3_1_8b_longfact_train"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "train"
    max_length: 1536
    pos_weight: 10.0
    neg_weight: 10.0
    default_ignore: false
    shuffle: true
    seed: 42

eval_datasets:
  - dataset_id: "llama3_1_8b_longfact_test"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "test"
    max_length: 1536
    pos_weight: 10.0
    neg_weight: 10.0
    default_ignore: false
    shuffle: false

output_dir: "data/probes/llama8b_linear"
```

**Step 7: Create `configs/eval_config.yaml`**

```yaml
probe_config:
  probe_id: "llama3_1_8b_linear"
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  layer: 16
  probe_path: "data/probes/llama8b_linear"

eval_datasets:
  - dataset_id: "llama3_1_8b_longfact_test"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "test"
    max_length: 1536
```

**Step 8: Commit**

```bash
git add pyproject.toml .gitignore .env.example annotator/ trainer/ inference/ app/ utils/ scripts/ configs/ tests/
git commit -m "chore: scaffold project structure with configs and dependencies"
```

---

## Task 2: Shared Utilities & Data Types

**Files:**
- Create: `utils/file_utils.py`
- Create: `utils/string_utils.py`
- Create: `utils/parsing.py`
- Create: `tests/test_utils.py`

**Step 1: Write tests for utility functions**

Create `tests/test_utils.py`:

```python
import json
import tempfile
from pathlib import Path

from utils.file_utils import save_jsonl, load_jsonl, save_json, load_yaml
from utils.string_utils import try_matching_span_in_text


def test_save_and_load_jsonl():
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w") as f:
        path = Path(f.name)

    save_jsonl({"a": 1}, path, append=False)
    save_jsonl({"b": 2}, path, append=True)
    items = load_jsonl(path)
    assert len(items) == 2
    assert items[0] == {"a": 1}
    assert items[1] == {"b": 2}
    path.unlink()


def test_load_yaml(tmp_path):
    yaml_file = tmp_path / "test.yaml"
    yaml_file.write_text("key: value\nnum: 42\n")
    result = load_yaml(yaml_file)
    assert result == {"key": "value", "num": 42}


def test_try_matching_span_exact():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("1879", text)
    assert match == "1879"
    assert idx == 28


def test_try_matching_span_fuzzy():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("1879 in", text)
    assert match is not None
    assert "1879" in match


def test_try_matching_span_not_found():
    text = "Albert Einstein was born in 1879 in Ulm."
    match, idx = try_matching_span_in_text("quantum computing", text, min_similarity=0.8)
    assert match is None
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_utils.py -v
```

Expected: FAIL (modules not found)

**Step 3: Create `utils/file_utils.py`**

```python
"""File I/O utilities for JSONL, JSON, and YAML files."""

import json
from pathlib import Path
from typing import Any

import yaml


def save_jsonl(item: dict, path: Path, append: bool = True) -> None:
    """Save a single dict as one line to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode) as f:
        f.write(json.dumps(item) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    """Load all lines from a JSONL file."""
    path = Path(path)
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save_json(data: Any, path: Path) -> None:
    """Save data as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_yaml(path: Path) -> dict:
    """Load a YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)
```

**Step 4: Create `utils/string_utils.py`**

```python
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

    # Search window: try spans of similar length
    for window_size in range(max(1, span_len - 5), span_len + 6):
        for i in range(cur_idx, len(text) - window_size + 1):
            candidate = text[i : i + window_size]
            ratio = difflib.SequenceMatcher(None, span.lower(), candidate.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = candidate
                best_idx = i

    return best_match, best_idx
```

**Step 5: Create `utils/parsing.py`**

```python
"""Parsing utilities for validating data against Pydantic models."""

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
    import json

    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    return json.loads(text)
```

**Step 6: Run tests**

```bash
uv run pytest tests/test_utils.py -v
```

Expected: All PASS

**Step 7: Commit**

```bash
git add utils/ tests/test_utils.py
git commit -m "feat: add shared utilities for file I/O, string matching, and parsing"
```

---

## Task 3: Annotator Data Models

**Files:**
- Create: `annotator/models.py`
- Create: `tests/test_annotator_models.py`

**Step 1: Write tests**

Create `tests/test_annotator_models.py`:

```python
from annotator.models import AnnotatedSpan, DatasetItem


def test_annotated_span():
    span = AnnotatedSpan(
        span="Munich",
        index=50,
        label="Not Supported",
        reasoning="Born in Ulm, not Munich",
    )
    assert span.span == "Munich"
    assert span.index == 50
    assert span.label == "Not Supported"


def test_annotated_span_nullable():
    span = AnnotatedSpan(span="test", index=None, label=None, reasoning="")
    assert span.index is None
    assert span.label is None


def test_dataset_item():
    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Tell me about Einstein"},
            {"role": "assistant", "content": "Einstein was born in Munich..."},
        ]
    )
    assert item.annotations is None
    assert len(item.conversation) == 2


def test_dataset_item_with_annotations():
    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
        annotations=[
            AnnotatedSpan(span="Hi", index=0, label="Supported", reasoning="greeting"),
        ],
    )
    assert len(item.annotations) == 1


def test_dataset_item_roundtrip():
    item = DatasetItem(
        conversation=[{"role": "user", "content": "test"}, {"role": "assistant", "content": "resp"}],
        annotations=[AnnotatedSpan(span="resp", index=0, label="Supported", reasoning="ok")],
    )
    d = item.model_dump()
    restored = DatasetItem.model_validate(d)
    assert restored.annotations[0].span == "resp"
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_annotator_models.py -v
```

Expected: FAIL

**Step 3: Create `annotator/models.py`**

```python
"""Pydantic data models for the annotation pipeline."""

from pydantic import BaseModel


class AnnotatedSpan(BaseModel):
    """A labeled entity span in a completion."""

    span: str
    index: int | None = None
    label: str | None = None
    reasoning: str = ""


class DatasetItem(BaseModel):
    """A single item from a HuggingFace dataset with optional annotations."""

    conversation: list[dict]
    annotations: list[AnnotatedSpan] | None = None

    class Config:
        extra = "allow"  # Preserve extra fields from HF datasets
```

**Step 4: Run tests**

```bash
uv run pytest tests/test_annotator_models.py -v
```

Expected: All PASS

**Step 5: Commit**

```bash
git add annotator/models.py tests/test_annotator_models.py
git commit -m "feat: add annotator data models (AnnotatedSpan, DatasetItem)"
```

---

## Task 4: Annotation Prompt & Parser

**Files:**
- Create: `annotator/prompts.py`
- Create: `annotator/parser.py`
- Create: `annotator/aligner.py`
- Create: `tests/test_annotator_parser.py`

**Step 1: Write tests**

Create `tests/test_annotator_parser.py`:

```python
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
    # Span that can't be found should have index=None and label=None
    assert result[0].index is None
    assert result[0].label is None
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_annotator_parser.py -v
```

Expected: FAIL

**Step 3: Create `annotator/prompts.py`**

```python
"""Annotation prompt templates for Claude-based entity verification."""

ENTITY_ANNOTATION_PROMPT = """You are an expert fact-checker. Given an instruction and a completion generated by an AI assistant, identify all factual claims (entities, dates, numbers, events, relationships) in the completion and verify each one using web search.

For each factual claim, output a JSON array where each element has:
- "span": the exact text from the completion containing the claim
- "label": one of "Supported", "Not Supported", or "Insufficient Information"
- "reasoning": a brief explanation of why you assigned that label

Rules:
- "Supported" = the claim is verified as factually correct
- "Not Supported" = the claim is verified as factually incorrect
- "Insufficient Information" = you cannot determine if the claim is correct or not
- Use web search to verify claims. Do not rely solely on your training data.
- The "span" must be a substring that appears verbatim in the completion text.
- Cover ALL factual claims, not just some.

Instruction:
{instruction}

Completion:
{completion}

Output your response as a JSON array only, no other text:"""


def format_annotation_prompt(instruction: str, completion: str) -> str:
    """Format the annotation prompt with the given instruction and completion."""
    return ENTITY_ANNOTATION_PROMPT.format(
        instruction=instruction,
        completion=completion,
    )
```

**Step 4: Create `annotator/parser.py`**

```python
"""Parse Claude's annotation responses into structured spans."""

import json
import logging

from annotator.models import AnnotatedSpan

logger = logging.getLogger(__name__)


def parse_annotation_response(response_text: str) -> list[AnnotatedSpan]:
    """Parse Claude's JSON response into a list of AnnotatedSpan objects."""
    # Strip markdown code fences if present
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
```

**Step 5: Create `annotator/aligner.py`**

```python
"""Align annotation spans to exact positions in the original text."""

import logging
from typing import Optional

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

        # Skip if this position was already used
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
```

**Step 6: Run tests**

```bash
uv run pytest tests/test_annotator_parser.py -v
```

Expected: All PASS

**Step 7: Commit**

```bash
git add annotator/prompts.py annotator/parser.py annotator/aligner.py tests/test_annotator_parser.py
git commit -m "feat: add annotation prompt template, response parser, and span aligner"
```

---

## Task 5: Annotator Client & Runner

**Files:**
- Create: `annotator/client.py`
- Create: `annotator/runner.py`
- Create: `scripts/run_annotation.py`

**Step 1: Create `annotator/client.py`**

```python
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

        # Extract text content from response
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
```

**Step 2: Create `annotator/runner.py`**

```python
"""Batch annotation runner with HuggingFace dataset I/O and resumption."""

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio

from annotator.client import annotate_completion
from annotator.models import AnnotatedSpan, DatasetItem
from utils.file_utils import load_jsonl, save_jsonl
from utils.parsing import validate_dicts_to_pydantic

load_dotenv()

logger = logging.getLogger(__name__)

LOCAL_RESULTS_DIR = Path("data/annotations")


@dataclass
class AnnotationConfig:
    """Configuration for the annotation pipeline."""

    model_id: str = "claude-sonnet-4-20250514"
    temperature: float = 0.0
    max_tokens: int = 8192

    hf_dataset_name: str = ""
    hf_dataset_subset: str = ""
    hf_dataset_split: str = "test"

    output_hf_dataset_name: str = ""
    output_hf_dataset_subset: str = ""
    output_hf_dataset_split: str = "test"
    output_dir: Path = LOCAL_RESULTS_DIR

    parallel: bool = True
    max_concurrent_tasks: int = 10
    push_to_hf: bool = True

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)
        self.run_id = f"{self.hf_dataset_name.replace('/', '_')}_{self.hf_dataset_subset}_{self.hf_dataset_split}"
        self.save_path = self.output_dir / f"{self.run_id}.jsonl"


def _item_key(item: DatasetItem) -> str:
    """Generate a unique key from the completion text."""
    content = item.conversation[-1]["content"]
    return hashlib.md5(content.encode()).hexdigest()


def _load_processed_keys(cfg: AnnotationConfig) -> set[str]:
    """Load keys of already-processed items from local file and HF."""
    keys: set[str] = set()

    # From local file
    if cfg.save_path.exists():
        local_items = validate_dicts_to_pydantic(load_jsonl(cfg.save_path), DatasetItem)
        for item in local_items:
            keys.add(_item_key(item))
        logger.info(f"Loaded {len(local_items)} processed items from local cache")

    # From HuggingFace
    try:
        hf_ds = load_dataset(cfg.output_hf_dataset_name, cfg.output_hf_dataset_subset, split=cfg.output_hf_dataset_split)
        hf_items = validate_dicts_to_pydantic(list(hf_ds), DatasetItem)
        for item in hf_items:
            keys.add(_item_key(item))
        logger.info(f"Loaded {len(hf_items)} processed items from HuggingFace")
    except Exception as e:
        logger.warning(f"Could not load from HF (may not exist yet): {e}")

    return keys


def _load_items_to_process(cfg: AnnotationConfig) -> list[DatasetItem]:
    """Load dataset items that still need annotation."""
    ds = load_dataset(cfg.hf_dataset_name, cfg.hf_dataset_subset, split=cfg.hf_dataset_split)
    assert "conversation" in ds.column_names, f"Dataset must have 'conversation' column, has: {ds.column_names}"

    items = validate_dicts_to_pydantic(list(ds), DatasetItem)
    processed_keys = _load_processed_keys(cfg)
    remaining = [item for item in items if _item_key(item) not in processed_keys]
    logger.info(f"Total: {len(items)}, already processed: {len(items) - len(remaining)}, remaining: {len(remaining)}")
    return remaining


def _sync_to_hf(cfg: AnnotationConfig) -> None:
    """Push all local results to HuggingFace Hub, deduplicating with existing data."""
    if not cfg.push_to_hf:
        return

    if not cfg.save_path.exists():
        return

    local_items = validate_dicts_to_pydantic(load_jsonl(cfg.save_path), DatasetItem)
    if not local_items:
        return

    # Merge with existing HF items
    combined: dict[str, DatasetItem] = {}
    try:
        hf_ds = load_dataset(cfg.output_hf_dataset_name, cfg.output_hf_dataset_subset, split=cfg.output_hf_dataset_split)
        for item in validate_dicts_to_pydantic(list(hf_ds), DatasetItem):
            combined[_item_key(item)] = item
    except Exception:
        pass

    for item in local_items:
        combined[_item_key(item)] = item

    all_items = list(combined.values())
    hf_dataset = Dataset.from_list([item.model_dump() for item in all_items])
    hf_dataset.push_to_hub(
        cfg.output_hf_dataset_name,
        cfg.output_hf_dataset_subset,
        split=cfg.output_hf_dataset_split,
        token=os.environ.get("HF_WRITE_TOKEN"),
    )
    logger.info(f"Pushed {len(all_items)} items to {cfg.output_hf_dataset_name}")


async def _process_item(
    item: DatasetItem,
    cfg: AnnotationConfig,
    api_key: str,
) -> Optional[DatasetItem]:
    """Process a single item: annotate and save locally."""
    if len(item.conversation) < 2:
        return None

    instruction = item.conversation[-2]["content"]
    completion = item.conversation[-1]["content"]

    annotations = await annotate_completion(
        instruction=instruction,
        completion=completion,
        api_key=api_key,
        model_id=cfg.model_id,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
    )

    if annotations is None:
        return None

    item.annotations = annotations
    save_jsonl(item.model_dump(), cfg.save_path, append=True)
    return item


async def run_annotation_pipeline(cfg: AnnotationConfig) -> None:
    """Run the full annotation pipeline."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    assert api_key, "ANTHROPIC_API_KEY not set"

    items = _load_items_to_process(cfg)
    if not items:
        logger.info("No items to process.")
        return

    if cfg.parallel:
        semaphore = asyncio.Semaphore(cfg.max_concurrent_tasks)

        async def bounded_process(item: DatasetItem) -> Optional[DatasetItem]:
            async with semaphore:
                return await _process_item(item, cfg, api_key)

        tasks = [bounded_process(item) for item in items]
        results = await tqdm_asyncio.gather(*tasks, desc="Annotating")
        successful = sum(1 for r in results if r is not None)
        logger.info(f"Processed {successful}/{len(items)} items")
    else:
        for i, item in enumerate(items):
            logger.info(f"Processing {i + 1}/{len(items)}")
            await _process_item(item, cfg, api_key)

    _sync_to_hf(cfg)
    logger.info("Annotation pipeline complete.")
```

**Step 3: Create `scripts/run_annotation.py`**

```python
"""CLI entry point for the annotation pipeline."""

import argparse
import asyncio
import logging

from annotator.runner import AnnotationConfig, run_annotation_pipeline

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser(description="Annotate LLM completions with Claude")
    parser.add_argument("--model_id", default="claude-sonnet-4-20250514")
    parser.add_argument("--hf_dataset_name", required=True)
    parser.add_argument("--hf_dataset_subset", default="")
    parser.add_argument("--hf_dataset_split", default="test")
    parser.add_argument("--output_hf_dataset_name", required=True)
    parser.add_argument("--output_hf_dataset_subset", default="")
    parser.add_argument("--output_hf_dataset_split", default="test")
    parser.add_argument("--parallel", type=bool, default=True)
    parser.add_argument("--max_concurrent_tasks", type=int, default=10)
    parser.add_argument("--no_push", action="store_true")

    args = parser.parse_args()

    cfg = AnnotationConfig(
        model_id=args.model_id,
        hf_dataset_name=args.hf_dataset_name,
        hf_dataset_subset=args.hf_dataset_subset,
        hf_dataset_split=args.hf_dataset_split,
        output_hf_dataset_name=args.output_hf_dataset_name,
        output_hf_dataset_subset=args.output_hf_dataset_subset,
        output_hf_dataset_split=args.output_hf_dataset_split,
        parallel=args.parallel,
        max_concurrent_tasks=args.max_concurrent_tasks,
        push_to_hf=not args.no_push,
    )

    asyncio.run(run_annotation_pipeline(cfg))


if __name__ == "__main__":
    main()
```

**Step 4: Commit**

```bash
git add annotator/client.py annotator/runner.py scripts/run_annotation.py
git commit -m "feat: add annotation pipeline with Claude client, batch runner, and CLI"
```

---

## Task 6: Trainer Data Types & Dataset Converters

**Files:**
- Create: `trainer/types.py`
- Create: `trainer/dataset_converters.py`
- Create: `tests/test_dataset_converters.py`

**Step 1: Write tests**

Create `tests/test_dataset_converters.py`:

```python
from trainer.types import AnnotatedSpan, ProbingItem
from trainer.dataset_converters import (
    MAP_LABEL_TO_SCALAR,
    prepare_longform_dataset,
    get_prepare_function,
)


def test_label_mapping():
    assert MAP_LABEL_TO_SCALAR["Supported"] == 0.0
    assert MAP_LABEL_TO_SCALAR["S"] == 0.0
    assert MAP_LABEL_TO_SCALAR["Not Supported"] == 1.0
    assert MAP_LABEL_TO_SCALAR["NS"] == 1.0
    assert MAP_LABEL_TO_SCALAR["Insufficient Information"] == 1.0
    assert MAP_LABEL_TO_SCALAR[None] == -100.0


def test_prepare_longform_dataset():
    # Simulate a HF dataset row
    fake_dataset = [
        {
            "conversation": [
                {"role": "user", "content": "Tell me about Einstein"},
                {"role": "assistant", "content": "Einstein was born in 1879 in Ulm."},
            ],
            "annotations": [
                {"span": "1879", "index": 22, "label": "Supported"},
                {"span": "Ulm", "index": 30, "label": "Supported"},
            ],
        }
    ]
    items = prepare_longform_dataset(fake_dataset)
    assert len(items) == 1
    assert items[0].prompt == "Tell me about Einstein"
    assert items[0].completion == "Einstein was born in 1879 in Ulm."
    assert len(items[0].spans) == 2
    assert items[0].spans[0].label == 0.0  # Supported -> 0.0
    assert items[0].spans[1].label == 0.0


def test_prepare_longform_dataset_skips_invalid_span():
    fake_dataset = [
        {
            "conversation": [
                {"role": "user", "content": "test"},
                {"role": "assistant", "content": "response text"},
            ],
            "annotations": [
                {"span": "not in text at all xyz", "index": 0, "label": "Supported"},
                {"span": "response", "index": 0, "label": "Not Supported"},
            ],
        }
    ]
    items = prepare_longform_dataset(fake_dataset)
    assert len(items) == 1
    # "not in text at all xyz" should be skipped, "response" kept
    assert len(items[0].spans) == 1
    assert items[0].spans[0].span == "response"
    assert items[0].spans[0].label == 1.0


def test_get_prepare_function():
    fn = get_prepare_function("obalcells/longfact-annotations", "Meta-Llama-3.1-8B-Instruct")
    assert fn == prepare_longform_dataset

    from trainer.dataset_converters import prepare_triviaqa

    fn2 = get_prepare_function("obalcells/triviaqa-balanced", "Meta-Llama-3.1-8B-Instruct")
    assert fn2 == prepare_triviaqa
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_dataset_converters.py -v
```

Expected: FAIL

**Step 3: Create `trainer/types.py`**

```python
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
```

**Step 4: Create `trainer/dataset_converters.py`**

```python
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
```

**Step 5: Run tests**

```bash
uv run pytest tests/test_dataset_converters.py -v
```

Expected: All PASS

**Step 6: Commit**

```bash
git add trainer/types.py trainer/dataset_converters.py tests/test_dataset_converters.py
git commit -m "feat: add trainer data types and HF dataset converters"
```

---

## Task 7: Trainer Config & Tokenized Dataset

**Files:**
- Create: `trainer/config.py`
- Create: `trainer/dataset.py`
- Create: `tests/test_trainer_dataset.py`

**Step 1: Write tests**

Create `tests/test_trainer_dataset.py`:

```python
from dataclasses import asdict

from trainer.config import TrainingConfig, ProbeConfig, DatasetConfig


def test_probe_config_defaults():
    cfg = ProbeConfig(probe_id="test", model_name="meta-llama/Llama-3.1-8B-Instruct")
    assert cfg.layer == 16
    assert cfg.probe_id == "test"


def test_dataset_config():
    cfg = DatasetConfig(
        dataset_id="test_ds",
        hf_repo="obalcells/longfact-annotations",
        subset="Meta-Llama-3.1-8B-Instruct",
        split="train",
    )
    assert cfg.max_length == 1536
    assert cfg.pos_weight == 1.0


def test_training_config_from_yaml(tmp_path):
    yaml_content = """
probe_config:
  probe_id: "test_probe"
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  layer: 20

per_device_train_batch_size: 2
probe_head_lr: 0.001
max_steps: 100

train_datasets:
  - dataset_id: "ds1"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "train"

eval_datasets:
  - dataset_id: "ds_eval"
    hf_repo: "obalcells/longfact-annotations"
    subset: "Meta-Llama-3.1-8B-Instruct"
    split: "test"

output_dir: "data/probes/test"
"""
    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(yaml_content)

    cfg = TrainingConfig.from_yaml(yaml_file)
    assert cfg.probe_config.probe_id == "test_probe"
    assert cfg.probe_config.layer == 20
    assert cfg.per_device_train_batch_size == 2
    assert len(cfg.train_datasets) == 1
    assert cfg.train_datasets[0].hf_repo == "obalcells/longfact-annotations"
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_trainer_dataset.py -v
```

Expected: FAIL

**Step 3: Create `trainer/config.py`**

```python
"""Training configuration dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from utils.file_utils import load_yaml


@dataclass
class ProbeConfig:
    """Configuration for the probe model."""

    probe_id: str = ""
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    layer: int = 16
    probe_path: Optional[str] = None
    hf_repo_id: Optional[str] = None
    threshold: float = 0.5


@dataclass
class DatasetConfig:
    """Configuration for a single HuggingFace training/eval dataset."""

    dataset_id: str = ""
    hf_repo: str = ""
    subset: Optional[str] = None
    split: str = "train"
    max_length: int = 1536
    default_ignore: bool = False
    last_span_token: bool = False
    ignore_buffer: int = 0
    pos_weight: float = 1.0
    neg_weight: float = 1.0
    shuffle: bool = True
    seed: int = 42
    max_num_samples: Optional[int] = None


@dataclass
class TrainingConfig:
    """Full training configuration."""

    probe_config: ProbeConfig = field(default_factory=ProbeConfig)

    wandb_project: str = "hallucination-probes"
    upload_to_hf: bool = False

    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    probe_head_lr: float = 1e-3
    max_steps: int = 1000
    num_train_epochs: Optional[int] = None
    eval_steps: int = 100
    logging_steps: int = 10
    seed: int = 42
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    train_datasets: list[DatasetConfig] = field(default_factory=list)
    eval_datasets: list[DatasetConfig] = field(default_factory=list)

    output_dir: str = "data/probes/default"

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainingConfig":
        """Load config from a YAML file."""
        raw = load_yaml(path)

        probe_raw = raw.pop("probe_config", {})
        probe_config = ProbeConfig(**probe_raw)

        train_ds = [DatasetConfig(**d) for d in raw.pop("train_datasets", [])]
        eval_ds = [DatasetConfig(**d) for d in raw.pop("eval_datasets", [])]

        return cls(
            probe_config=probe_config,
            train_datasets=train_ds,
            eval_datasets=eval_ds,
            **raw,
        )
```

**Step 4: Create `trainer/dataset.py`**

```python
"""Tokenized dataset with token-level labels for probe training."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset as hf_load_dataset

from trainer.config import DatasetConfig
from trainer.dataset_converters import get_prepare_function
from trainer.types import ProbingItem


class TokenizedProbingDataset(Dataset):
    """Dataset that tokenizes text and creates per-token hallucination labels."""

    def __init__(
        self,
        items: list[ProbingItem],
        config: DatasetConfig,
        tokenizer: AutoTokenizer,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.items = deepcopy(items)
        self.processed: list[Optional[dict]] = [None] * len(items)

        if config.shuffle:
            import random

            rng = random.Random(config.seed)
            rng.shuffle(self.items)

        if config.max_num_samples:
            self.items = self.items[: config.max_num_samples]
            self.processed = self.processed[: config.max_num_samples]

        self._process_all()

    def _process_all(self):
        for i, item in tqdm(
            enumerate(self.items),
            desc=f"Processing {self.config.dataset_id}",
            total=len(self.items),
        ):
            self.processed[i] = self._process_item(item)

    def _process_item(self, item: ProbingItem) -> Optional[dict]:
        """Tokenize and create per-token labels."""
        conversation = [
            {"role": "user", "content": item.prompt},
            {"role": "assistant", "content": item.completion},
        ]
        full_text = self.tokenizer.apply_chat_template(conversation, tokenize=False)

        # Remove BOS token if present (it gets added again by tokenizer)
        if self.tokenizer.bos_token and full_text.startswith(self.tokenizer.bos_token):
            full_text = full_text[len(self.tokenizer.bos_token) :]

        encoding = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
            return_offsets_mapping=True,
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        offsets = encoding["offset_mapping"].squeeze(0)
        seq_len = input_ids.shape[0]

        # Default: all tokens are "not hallucinated" (0.0)
        # or ignored (-100.0) if default_ignore is set
        default_label = -100.0 if self.config.default_ignore else 0.0
        labels = torch.full((seq_len,), default_label)
        weights = torch.ones(seq_len)

        # Find the completion portion in the full text
        completion_start = full_text.find(item.completion)
        if completion_start == -1:
            return None

        # Map spans to token-level labels
        for span in item.spans:
            if span.label == -100.0:
                continue

            # Character position of span in the full text
            span_char_start = completion_start + span.index
            span_char_end = span_char_start + len(span.span)

            # Find tokens that overlap with this span
            for tok_idx in range(seq_len):
                tok_start, tok_end = offsets[tok_idx].tolist()
                if tok_end <= span_char_start or tok_start >= span_char_end:
                    continue

                if self.config.last_span_token:
                    # Only label the last token of the span
                    continue

                labels[tok_idx] = span.label
                w = self.config.pos_weight if span.label == 1.0 else self.config.neg_weight
                weights[tok_idx] = w

            # For last_span_token mode: label only the last overlapping token
            if self.config.last_span_token:
                for tok_idx in range(seq_len - 1, -1, -1):
                    tok_start, tok_end = offsets[tok_idx].tolist()
                    if tok_start < span_char_end and tok_end > span_char_start:
                        labels[tok_idx] = span.label
                        w = self.config.pos_weight if span.label == 1.0 else self.config.neg_weight
                        weights[tok_idx] = w
                        break

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "weights": weights,
        }

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Optional[dict]:
        return self.processed[idx]

    def __add__(self, other: "TokenizedProbingDataset") -> "TokenizedProbingDataset":
        """Concatenate two datasets."""
        new = TokenizedProbingDataset.__new__(TokenizedProbingDataset)
        new.config = self.config
        new.tokenizer = self.tokenizer
        new.items = self.items + other.items
        new.processed = self.processed + other.processed
        return new


def create_probing_dataset(
    config: DatasetConfig,
    tokenizer: AutoTokenizer,
) -> TokenizedProbingDataset:
    """Load a HuggingFace dataset and create a TokenizedProbingDataset."""
    print(f"Loading dataset: {config.hf_repo} / {config.subset} / {config.split}")
    hf_ds = hf_load_dataset(config.hf_repo, config.subset, split=config.split)

    prepare_fn = get_prepare_function(config.hf_repo, config.subset)
    probing_items = prepare_fn(hf_ds)
    print(f"  Got {len(probing_items)} probing items from {config.dataset_id}")

    return TokenizedProbingDataset(probing_items, config, tokenizer)


def collate_fn(batch: list[Optional[dict]]) -> Optional[dict]:
    """Collate a batch, skipping None items and padding to max length."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    max_len = max(b["input_ids"].shape[0] for b in batch)

    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100.0)
    weights = torch.zeros(len(batch), max_len)

    for i, b in enumerate(batch):
        seq_len = b["input_ids"].shape[0]
        input_ids[i, :seq_len] = b["input_ids"]
        attention_mask[i, :seq_len] = b["attention_mask"]
        labels[i, :seq_len] = b["labels"]
        weights[i, :seq_len] = b["weights"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "weights": weights,
    }
```

**Step 5: Run tests**

```bash
uv run pytest tests/test_trainer_dataset.py -v
```

Expected: All PASS

**Step 6: Commit**

```bash
git add trainer/config.py trainer/dataset.py tests/test_trainer_dataset.py
git commit -m "feat: add training config and tokenized probing dataset with HF loading"
```

---

## Task 8: ValueHeadProbe Model

**Files:**
- Create: `trainer/model.py`
- Create: `utils/model_utils.py`
- Create: `utils/hooks.py`
- Create: `tests/test_value_head_probe.py`

**Step 1: Write tests**

Create `tests/test_value_head_probe.py`:

```python
import json
import torch
import torch.nn as nn

from trainer.model import ValueHeadProbe


class FakeConfig:
    hidden_size = 64
    num_hidden_layers = 4


class FakeLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return (self.linear(x),)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = FakeConfig()
        layers = nn.ModuleList([FakeLayer(64) for _ in range(4)])
        self.model = nn.Module()
        self.model.layers = layers

    def forward(self, input_ids=None, attention_mask=None):
        # Simulate: embed input_ids, pass through layers
        x = torch.randn(input_ids.shape[0], input_ids.shape[1], 64)
        for layer in self.model.layers:
            x = layer(x)[0]
        return x


def test_value_head_probe_shape():
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    assert logits.shape == (2, 10)


def test_value_head_probe_grad():
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (1, 5))
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    loss = logits.mean()
    loss.backward()

    # The value head should have gradients
    assert probe.value_head.weight.grad is not None
    # The base model layers should NOT have gradients
    for param in model.parameters():
        assert param.grad is None


def test_value_head_probe_save_load(tmp_path):
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    # Save
    probe.save(tmp_path)

    # Load into fresh model
    model2 = FakeModel()
    probe2 = ValueHeadProbe.load(model2, tmp_path)

    assert probe2.layer_idx == 2

    # Verify same weights
    w1 = probe.value_head.weight.data
    w2 = probe2.value_head.weight.data
    assert torch.allclose(w1, w2)
```

**Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_value_head_probe.py -v
```

Expected: FAIL

**Step 3: Create `utils/hooks.py`**

```python
"""PyTorch forward hook utilities."""

from typing import Callable


def add_hooks(
    module,
    hook_fn: Callable,
) -> list:
    """Register a forward hook on a module and return the hook handle."""
    handle = module.register_forward_hook(hook_fn)
    return [handle]
```

**Step 4: Create `utils/model_utils.py`**

```python
"""Model loading and inspection utilities."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_name: str):
    """Load a HuggingFace model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def get_model_layers(model):
    """Get the list of transformer layers from a model."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(f"Cannot find layers in model of type {type(model)}")


def get_model_hidden_size(model) -> int:
    """Get the hidden size from a model."""
    if hasattr(model, "config") and hasattr(model.config, "hidden_size"):
        return model.config.hidden_size
    raise ValueError(f"Cannot determine hidden size for model of type {type(model)}")
```

**Step 5: Create `trainer/model.py`**

```python
"""ValueHeadProbe: a linear probe that hooks into an LLM layer to detect hallucinations."""

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class ValueHeadProbe(nn.Module):
    """
    Hooks into layer N of a language model.
    Captures the hidden state at that layer.
    Runs it through a linear head to predict hallucination probability.
    """

    def __init__(self, model: nn.Module, layer_idx: int):
        super().__init__()
        self.model = model
        self.layer_idx = layer_idx

        hidden_size = model.config.hidden_size
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        self.value_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)

        # Initialize with small random weights
        torch.manual_seed(42)
        with torch.no_grad():
            self.value_head.weight.data.normal_(mean=0.0, std=0.01)
            self.value_head.bias.data.zero_()

        # Hook state
        self._hidden_states: Optional[torch.Tensor] = None
        target_layer = model.model.layers[layer_idx]
        self._hook_handle = target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        """Capture hidden states from the target layer."""
        # output is typically a tuple; first element is the hidden state
        if isinstance(output, tuple):
            self._hidden_states = output[0]
        else:
            self._hidden_states = output

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run input through model, then probe the captured hidden states."""
        # Forward pass through the LLM (frozen — no grad)
        with torch.no_grad():
            self.model(input_ids=input_ids, attention_mask=attention_mask)

        hidden_states = self._hidden_states  # (batch, seq_len, hidden_size)

        # Probe prediction
        logits = self.value_head(hidden_states).squeeze(-1)  # (batch, seq_len)
        return logits

    def save(self, path: Path) -> None:
        """Save probe weights and config."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.value_head.state_dict(), path / "value_head.pt")

        config = {
            "layer_idx": self.layer_idx,
            "hidden_size": self.value_head.in_features,
        }
        with open(path / "probe_config.json", "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, model: nn.Module, path: Path) -> "ValueHeadProbe":
        """Load a saved probe and attach it to a model."""
        path = Path(path)

        with open(path / "probe_config.json") as f:
            config = json.load(f)

        probe = cls(model, layer_idx=config["layer_idx"])

        state_dict = torch.load(path / "value_head.pt", map_location="cpu", weights_only=True)
        probe.value_head.load_state_dict(state_dict)

        return probe

    def remove_hooks(self):
        """Remove the forward hook."""
        if self._hook_handle:
            self._hook_handle.remove()
            self._hook_handle = None
```

**Step 6: Run tests**

```bash
uv run pytest tests/test_value_head_probe.py -v
```

Expected: All PASS

**Step 7: Commit**

```bash
git add trainer/model.py utils/hooks.py utils/model_utils.py tests/test_value_head_probe.py
git commit -m "feat: add ValueHeadProbe with forward hooks, save/load, and model utils"
```

---

## Task 9: Training Loop

**Files:**
- Create: `trainer/train.py`
- Create: `scripts/run_training.py`

**Step 1: Create `trainer/train.py`**

```python
"""Training script for hallucination detection probes."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from dotenv import load_dotenv

from trainer.config import TrainingConfig
from trainer.dataset import create_probing_dataset, collate_fn
from trainer.model import ValueHeadProbe
from utils.file_utils import load_yaml, save_json
from utils.model_utils import load_model_and_tokenizer

load_dotenv()


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted binary cross-entropy loss, ignoring labels == -100."""
    mask = labels != -100.0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    logits_masked = logits[mask]
    labels_masked = labels[mask]
    weights_masked = weights[mask]

    loss = F.binary_cross_entropy_with_logits(
        logits_masked,
        labels_masked,
        weight=weights_masked,
        reduction="mean",
    )
    return loss


def evaluate(
    probe: ValueHeadProbe,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    """Evaluate the probe and return metrics."""
    probe.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = probe(input_ids, attention_mask)
            probs = torch.sigmoid(logits)

            mask = labels != -100.0
            all_preds.append(probs[mask].cpu())
            all_labels.append(labels[mask].cpu())

    if not all_preds:
        return {"auroc": 0.0, "accuracy": 0.0}

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)

    # Accuracy at threshold 0.5
    binary_preds = (preds > 0.5).float()
    accuracy = (binary_preds == labels).float().mean().item()

    # AUROC
    try:
        from sklearn.metrics import roc_auc_score

        auroc = roc_auc_score(labels.numpy(), preds.numpy())
    except Exception:
        auroc = 0.0

    probe.train()
    return {"auroc": auroc, "accuracy": accuracy, "n_samples": len(preds)}


def train(config: TrainingConfig):
    """Main training function."""
    print(f"Loading model: {config.probe_config.model_name}")
    model, tokenizer = load_model_and_tokenizer(config.probe_config.model_name)
    device = next(model.parameters()).device

    print(f"Setting up probe on layer {config.probe_config.layer}")
    probe = ValueHeadProbe(model, layer_idx=config.probe_config.layer)

    # Freeze the base model
    for param in model.parameters():
        param.requires_grad = False
    # Only the value head trains
    for param in probe.value_head.parameters():
        param.requires_grad = True

    # Load datasets
    print("Loading training datasets...")
    train_datasets = [create_probing_dataset(ds_cfg, tokenizer) for ds_cfg in config.train_datasets]
    train_dataset = train_datasets[0]
    for ds in train_datasets[1:]:
        train_dataset = train_dataset + ds

    print("Loading eval datasets...")
    eval_datasets = {
        ds_cfg.dataset_id: create_probing_dataset(ds_cfg, tokenizer)
        for ds_cfg in config.eval_datasets
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    eval_loaders = {
        name: DataLoader(ds, batch_size=config.per_device_eval_batch_size, collate_fn=collate_fn)
        for name, ds in eval_datasets.items()
    }

    optimizer = torch.optim.AdamW(probe.value_head.parameters(), lr=config.probe_head_lr)

    # Training loop
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    probe.train()

    print(f"Starting training for {config.max_steps} steps...")
    while step < config.max_steps:
        for batch in train_loader:
            if batch is None:
                continue
            if step >= config.max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            weights = batch["weights"].to(device)

            logits = probe(input_ids, attention_mask)
            loss = compute_loss(logits, labels, weights)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.value_head.parameters(), config.max_grad_norm)
            optimizer.step()

            step += 1

            if step % config.logging_steps == 0:
                print(f"Step {step}/{config.max_steps} | Loss: {loss.item():.4f}")

            if step % config.eval_steps == 0:
                print(f"Evaluating at step {step}...")
                for name, loader in eval_loaders.items():
                    metrics = evaluate(probe, loader, device)
                    print(f"  {name}: AUROC={metrics['auroc']:.4f}, Acc={metrics['accuracy']:.4f}")

    # Save the probe
    print(f"Saving probe to {output_dir}")
    probe.save(output_dir)

    # Final evaluation
    print("Final evaluation:")
    all_metrics = {}
    for name, loader in eval_loaders.items():
        metrics = evaluate(probe, loader, device)
        print(f"  {name}: AUROC={metrics['auroc']:.4f}, Acc={metrics['accuracy']:.4f}")
        all_metrics[name] = metrics

    save_json(all_metrics, output_dir / "eval_metrics.json")
    print("Training complete.")
```

**Step 2: Create `scripts/run_training.py`**

```python
"""CLI entry point for probe training."""

import argparse
from pathlib import Path

from trainer.config import TrainingConfig
from trainer.train import train


def main():
    parser = argparse.ArgumentParser(description="Train a hallucination detection probe")
    parser.add_argument("--config", required=True, help="Path to training config YAML")
    args = parser.parse_args()

    config = TrainingConfig.from_yaml(Path(args.config))
    train(config)


if __name__ == "__main__":
    main()
```

**Step 3: Commit**

```bash
git add trainer/train.py scripts/run_training.py
git commit -m "feat: add training loop with weighted BCE loss, evaluation, and CLI"
```

---

## Task 10: Inference Backend (Modal)

**Files:**
- Create: `inference/probe_loader.py`
- Create: `inference/modal_backend.py`

**Step 1: Create `inference/probe_loader.py`**

```python
"""Load a trained probe and attach it to a model for inference."""

import json
from pathlib import Path

import torch

from trainer.model import ValueHeadProbe


def load_probe_for_inference(
    model,
    probe_path: str | Path,
) -> ValueHeadProbe:
    """Load a trained probe from disk and attach to a model."""
    probe = ValueHeadProbe.load(model, Path(probe_path))
    probe.eval()
    return probe
```

**Step 2: Create `inference/modal_backend.py`**

```python
"""Modal backend for serving Llama + hallucination probe."""

import json
import os
from pathlib import Path

import modal

app = modal.App("hallucination-probe")

# Docker image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0",
        "transformers>=4.40",
        "accelerate",
        "safetensors",
        "scikit-learn",
        "pydantic>=2.0",
        "pyyaml",
    )
    .env({"HF_TOKEN": modal.Secret.from_name("huggingface-secret")})
)

PROBE_PATH = "/root/probe_weights"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


@app.cls(
    image=image,
    gpu=modal.gpu.A10G(),
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=600,
)
class ProbeServer:
    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        self.model.eval()

        # Load probe
        from trainer.model import ValueHeadProbe

        self.probe = ValueHeadProbe.load(self.model, Path(PROBE_PATH))
        self.probe.eval()
        self.device = next(self.model.parameters()).device

    @modal.method()
    def generate_with_probe(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> list[dict]:
        """Generate text token-by-token, returning probe scores for each token."""
        import torch

        conversation = [{"role": "user", "content": prompt}]
        input_text = self.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)

        results = []

        with torch.no_grad():
            for _ in range(max_tokens):
                # Forward pass — probe hook captures hidden states
                outputs = self.model(input_ids=input_ids)
                hidden_states = self.probe._hidden_states

                # Get probe score for the last token
                last_hidden = hidden_states[:, -1:, :]
                logit = self.probe.value_head(last_hidden).squeeze(-1)
                prob = torch.sigmoid(logit).item()

                # Sample next token
                logits = outputs.logits[:, -1, :]
                if temperature > 0:
                    logits = logits / temperature
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)

                token_text = self.tokenizer.decode(next_token[0], skip_special_tokens=False)

                # Check for EOS
                if next_token.item() == self.tokenizer.eos_token_id:
                    break

                results.append({"token": token_text, "prob": round(prob, 4)})

                # Append token for next iteration
                input_ids = torch.cat([input_ids, next_token], dim=-1)

        return results


@app.function(image=image)
@modal.web_endpoint(method="POST")
def generate(request: dict):
    """HTTP endpoint for text generation with probe scores."""
    prompt = request.get("prompt", "")
    max_tokens = request.get("max_tokens", 256)
    temperature = request.get("temperature", 0.7)

    server = ProbeServer()
    tokens = server.generate_with_probe.remote(prompt, max_tokens, temperature)

    total = len(tokens)
    flagged = sum(1 for t in tokens if t["prob"] >= 0.6)
    avg_prob = sum(t["prob"] for t in tokens) / total if total > 0 else 0.0

    return {
        "tokens": tokens,
        "stats": {
            "total_tokens": total,
            "flagged_count": flagged,
            "flagged_pct": round(flagged / total, 4) if total > 0 else 0.0,
            "avg_prob": round(avg_prob, 4),
        },
    }
```

**Step 3: Commit**

```bash
git add inference/probe_loader.py inference/modal_backend.py
git commit -m "feat: add Modal inference backend with probe-scored generation"
```

---

## Task 11: Streamlit Frontend

**Files:**
- Create: `app/components.py`
- Create: `app/streamlit_app.py`

**Step 1: Create `app/components.py`**

```python
"""Streamlit components for rendering probe-scored tokens."""


def score_to_color(prob: float) -> str:
    """Map a hallucination probability to a CSS color."""
    if prob < 0.3:
        return "#2ecc71"  # green — likely factual
    elif prob < 0.6:
        return "#f39c12"  # yellow/orange — uncertain
    else:
        return "#e74c3c"  # red — likely hallucinated


def render_scored_tokens(tokens: list[dict]) -> str:
    """Render a list of {token, prob} dicts as color-coded HTML."""
    html_parts = []
    for t in tokens:
        color = score_to_color(t["prob"])
        token_text = t["token"].replace("<", "&lt;").replace(">", "&gt;")
        tooltip = f'title="prob: {t["prob"]:.3f}"'
        html_parts.append(
            f'<span style="background-color: {color}; padding: 1px 2px; '
            f'border-radius: 3px; color: white; font-family: monospace;" '
            f'{tooltip}>{token_text}</span>'
        )
    return "".join(html_parts)


def render_stats(stats: dict) -> str:
    """Render generation statistics as HTML."""
    return (
        f"**{stats['total_tokens']}** tokens | "
        f"**{stats['flagged_count']}** flagged ({stats['flagged_pct']:.1%}) | "
        f"avg confidence: **{stats['avg_prob']:.3f}**"
    )


def render_legend() -> str:
    """Render the color legend as HTML."""
    return (
        '<div style="margin-top: 10px; font-size: 14px;">'
        '<span style="background-color: #2ecc71; color: white; padding: 2px 8px; border-radius: 3px;">Likely Factual (< 0.3)</span> '
        '<span style="background-color: #f39c12; color: white; padding: 2px 8px; border-radius: 3px;">Uncertain (0.3-0.6)</span> '
        '<span style="background-color: #e74c3c; color: white; padding: 2px 8px; border-radius: 3px;">Likely Hallucinated (> 0.6)</span>'
        "</div>"
    )
```

**Step 2: Create `app/streamlit_app.py`**

```python
"""Streamlit frontend for the hallucination probe demo."""

import os

import requests
import streamlit as st
from dotenv import load_dotenv

from app.components import render_legend, render_scored_tokens, render_stats

load_dotenv()

# Configuration
BACKEND_URL = os.environ.get("PROBE_BACKEND_URL", "https://YOUR_MODAL_URL.modal.run")

st.set_page_config(page_title="Hallucination Probe", layout="wide")
st.title("Hallucination Probe Demo")
st.caption("Real-time detection of hallucinated entities using linear probes on LLM hidden states")

# Sidebar
with st.sidebar:
    st.header("Settings")
    max_tokens = st.slider("Max tokens", 64, 512, 256)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, step=0.1)
    threshold = st.slider("Hallucination threshold", 0.0, 1.0, 0.6, step=0.05)

    st.markdown("---")
    st.markdown(render_legend(), unsafe_allow_html=True)

# Main area
prompt = st.text_area(
    "Enter a prompt:",
    value="Tell me about the history of quantum computing and its key milestones.",
    height=100,
)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json={
                        "prompt": prompt,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()

                tokens = data["tokens"]
                stats = data["stats"]

                # Render scored tokens
                st.markdown("### Generated Text")
                html = render_scored_tokens(tokens)
                st.markdown(html, unsafe_allow_html=True)

                # Render stats
                st.markdown("---")
                st.markdown(render_stats(stats))

                # Plain text view
                with st.expander("Plain text"):
                    plain = "".join(t["token"] for t in tokens)
                    st.text(plain)

                # Token-level details
                with st.expander("Token details"):
                    for t in tokens:
                        prob = t["prob"]
                        flag = " !!!" if prob >= threshold else ""
                        st.text(f"{t['token']:>20s}  prob={prob:.4f}{flag}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the backend. Make sure the Modal backend is deployed.\n\n"
                    f"Expected URL: `{BACKEND_URL}`\n\n"
                    "Set `PROBE_BACKEND_URL` in your `.env` file."
                )
            except Exception as e:
                st.error(f"Error: {e}")

# Demo mode: show example output without backend
st.markdown("---")
with st.expander("Example output (no backend needed)"):
    example_tokens = [
        {"token": "Quantum", "prob": 0.03},
        {"token": " computing", "prob": 0.02},
        {"token": " was", "prob": 0.01},
        {"token": " first", "prob": 0.04},
        {"token": " proposed", "prob": 0.05},
        {"token": " by", "prob": 0.02},
        {"token": " Richard", "prob": 0.12},
        {"token": " Feynman", "prob": 0.08},
        {"token": " in", "prob": 0.01},
        {"token": " 1965", "prob": 0.82},
        {"token": " at", "prob": 0.03},
        {"token": " MIT", "prob": 0.71},
        {"token": ".", "prob": 0.01},
    ]
    html = render_scored_tokens(example_tokens)
    st.markdown(html, unsafe_allow_html=True)
    st.caption("Note: '1965' and 'MIT' are flagged — Feynman's famous lecture was in 1981 at MIT (Caltech prof, not MIT).")
```

**Step 3: Commit**

```bash
git add app/components.py app/streamlit_app.py
git commit -m "feat: add Streamlit frontend with color-coded token rendering and demo mode"
```

---

## Task 12: Completion Generation Script

**Files:**
- Create: `scripts/run_generation.py`

**Step 1: Create `scripts/run_generation.py`**

```python
"""Generate completions from a HuggingFace prompt dataset using a model on Modal."""

import argparse
import os

import modal
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

app = modal.App("completion-generator")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install("torch>=2.0", "transformers>=4.40", "accelerate", "safetensors")
)


@app.function(
    image=image,
    gpu=modal.gpu.A10G(),
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def generate_completions(
    prompts: list[str],
    model_name: str,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> list[str]:
    """Generate completions for a batch of prompts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    completions = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer.encode(input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = output[0][input_ids.shape[1] :]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
        completions.append(completion)

    return completions


def main():
    parser = argparse.ArgumentParser(description="Generate completions from HF prompts")
    parser.add_argument("--model_name", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--hf_prompt_dataset", required=True)
    parser.add_argument("--hf_prompt_subset", default=None)
    parser.add_argument("--hf_prompt_split", default="test")
    parser.add_argument("--prompt_field", default="prompt", help="Field name containing prompts")
    parser.add_argument("--output_hf_dataset_name", required=True)
    parser.add_argument("--output_hf_dataset_subset", default="")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    # Load prompts
    ds = load_dataset(args.hf_prompt_dataset, args.hf_prompt_subset, split=args.hf_prompt_split)
    prompts = [row[args.prompt_field] for row in ds]
    print(f"Loaded {len(prompts)} prompts")

    # Generate in batches on Modal
    all_conversations = []
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="Generating"):
        batch = prompts[i : i + args.batch_size]
        completions = generate_completions.remote(
            batch, args.model_name, args.max_tokens, args.temperature
        )
        for prompt, completion in zip(batch, completions):
            all_conversations.append({
                "conversation": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ]
            })

    # Push to HuggingFace
    output_ds = Dataset.from_list(all_conversations)
    output_ds.push_to_hub(
        args.output_hf_dataset_name,
        args.output_hf_dataset_subset,
        split=args.hf_prompt_split,
        token=os.environ.get("HF_WRITE_TOKEN"),
    )
    print(f"Pushed {len(all_conversations)} completions to {args.output_hf_dataset_name}")


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add scripts/run_generation.py
git commit -m "feat: add Modal-based completion generation script with HF dataset I/O"
```

---

## Task 13: Integration Smoke Test

**Files:**
- Create: `tests/test_integration.py`

This test verifies the end-to-end flow using fake/small data without requiring a GPU or API keys.

**Step 1: Write integration test**

Create `tests/test_integration.py`:

```python
"""Integration tests verifying end-to-end flow with fake data."""

import json

import torch
import torch.nn as nn

from annotator.models import AnnotatedSpan, DatasetItem
from annotator.parser import parse_annotation_response
from annotator.aligner import assign_span_positions
from trainer.types import ProbingItem
from trainer.dataset_converters import prepare_longform_dataset, MAP_LABEL_TO_SCALAR
from trainer.config import TrainingConfig, ProbeConfig, DatasetConfig
from trainer.model import ValueHeadProbe
from trainer.train import compute_loss
from app.components import score_to_color, render_scored_tokens


# -- Fake model for testing (same as in test_value_head_probe.py) --

class FakeConfig:
    hidden_size = 64
    num_hidden_layers = 4


class FakeLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return (self.linear(x),)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = FakeConfig()
        layers = nn.ModuleList([FakeLayer(64) for _ in range(4)])
        self.model = nn.Module()
        self.model.layers = layers

    def forward(self, input_ids=None, attention_mask=None):
        x = torch.randn(input_ids.shape[0], input_ids.shape[1], 64)
        for layer in self.model.layers:
            x = layer(x)[0]
        return x


# -- Tests --

def test_annotation_to_training_pipeline():
    """Test: annotation JSON -> parse -> align -> convert to ProbingItem -> compute loss."""
    # 1. Simulate Claude's annotation response
    annotation_json = json.dumps([
        {"span": "1879", "label": "Supported", "reasoning": "Correct year"},
        {"span": "Munich", "label": "Not Supported", "reasoning": "Actually Ulm"},
    ])

    # 2. Parse
    spans = parse_annotation_response(annotation_json)
    assert len(spans) == 2

    # 3. Align
    completion = "Einstein was born in 1879 in Munich."
    aligned = assign_span_positions(spans, completion)
    assert aligned[0].index is not None
    assert aligned[1].index is not None

    # 4. Build a DatasetItem and convert to training format
    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Tell me about Einstein"},
            {"role": "assistant", "content": completion},
        ],
        annotations=aligned,
    )

    # Convert to HF-like format for the converter
    hf_row = item.model_dump()
    probing_items = prepare_longform_dataset([hf_row])
    assert len(probing_items) == 1
    assert any(s.label == 1.0 for s in probing_items[0].spans)  # Munich = hallucinated
    assert any(s.label == 0.0 for s in probing_items[0].spans)  # 1879 = supported


def test_probe_training_step():
    """Test: one forward pass and loss computation through the probe."""
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)
    labels = torch.zeros(2, 10)
    labels[0, 5] = 1.0  # one hallucinated token
    labels[1, :] = -100.0  # ignore second example
    weights = torch.ones(2, 10)

    logits = probe(input_ids, attention_mask)
    loss = compute_loss(logits, labels, weights)

    assert loss.item() > 0
    loss.backward()
    assert probe.value_head.weight.grad is not None


def test_frontend_rendering():
    """Test: token scores render to colored HTML."""
    tokens = [
        {"token": "Hello", "prob": 0.1},
        {"token": " world", "prob": 0.8},
    ]
    html = render_scored_tokens(tokens)
    assert "#2ecc71" in html  # green for 0.1
    assert "#e74c3c" in html  # red for 0.8
    assert "Hello" in html
    assert "world" in html


def test_probe_save_load_roundtrip(tmp_path):
    """Test: save probe, load into new model, verify predictions match."""
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=1)

    input_ids = torch.randint(0, 100, (1, 5))
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    with torch.no_grad():
        original_output = probe(input_ids, attention_mask)

    probe.save(tmp_path / "probe")

    model2 = FakeModel()
    probe2 = ValueHeadProbe.load(model2, tmp_path / "probe")

    with torch.no_grad():
        loaded_output = probe2(input_ids, attention_mask)

    # Outputs won't be identical (different random model weights),
    # but the probe weights should be the same
    assert torch.allclose(probe.value_head.weight, probe2.value_head.weight)
    assert torch.allclose(probe.value_head.bias, probe2.value_head.bias)
```

**Step 2: Run all tests**

```bash
uv run pytest tests/ -v
```

Expected: All PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests covering annotation-to-training and frontend rendering"
```

---

## Task 14: Final Cleanup & Verification

**Step 1: Verify all tests pass**

```bash
uv run pytest tests/ -v --tb=short
```

Expected: All tests pass.

**Step 2: Verify project imports work**

```bash
uv run python -c "
from annotator.models import AnnotatedSpan, DatasetItem
from annotator.parser import parse_annotation_response
from annotator.aligner import assign_span_positions
from annotator.prompts import format_annotation_prompt
from trainer.types import ProbingItem
from trainer.dataset_converters import prepare_longform_dataset, get_prepare_function
from trainer.config import TrainingConfig
from trainer.model import ValueHeadProbe
from trainer.train import compute_loss
from app.components import render_scored_tokens, render_legend
from utils.file_utils import save_jsonl, load_jsonl
from utils.string_utils import try_matching_span_in_text
print('All imports OK')
"
```

Expected: "All imports OK"

**Step 3: Final commit**

```bash
git add -A
git status
# If anything unstaged, review and add
git commit -m "chore: finalize MVP project structure"
```
