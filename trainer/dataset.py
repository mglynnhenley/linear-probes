"""Tokenized dataset with token-level labels for probe training."""

from copy import deepcopy
from typing import Optional

import torch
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

        default_label = -100.0 if self.config.default_ignore else 0.0
        labels = torch.full((seq_len,), default_label)
        weights = torch.ones(seq_len)

        completion_start = full_text.find(item.completion)
        if completion_start == -1:
            return None

        for span in item.spans:
            if span.label == -100.0:
                continue

            span_char_start = completion_start + span.index
            span_char_end = span_char_start + len(span.span)

            for tok_idx in range(seq_len):
                tok_start, tok_end = offsets[tok_idx].tolist()
                if tok_end <= span_char_start or tok_start >= span_char_end:
                    continue

                if self.config.last_span_token:
                    continue

                labels[tok_idx] = span.label
                w = self.config.pos_weight if span.label == 1.0 else self.config.neg_weight
                weights[tok_idx] = w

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
