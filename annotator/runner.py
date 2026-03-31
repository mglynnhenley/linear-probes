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
from annotator.models import DatasetItem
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
    _file_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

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

    if cfg.save_path.exists():
        local_items = validate_dicts_to_pydantic(load_jsonl(cfg.save_path), DatasetItem)
        for item in local_items:
            keys.add(_item_key(item))
        logger.info(f"Loaded {len(local_items)} processed items from local cache")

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
    async with cfg._file_lock:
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
