"""Dataset for loading pre-extracted hidden states from .pt files."""

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset


class ActivationDataset(Dataset):
    """Loads pre-extracted hidden states from per-sample .pt files."""

    def __init__(self, base_path: str, split: str, layer_idx: int):
        self.layer_idx = layer_idx
        self.split_dir = Path(base_path) / split
        self.files = sorted(self.split_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {self.split_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int) -> Optional[dict]:
        data = torch.load(self.files[idx], map_location="cpu", weights_only=True)
        key = f"hidden_states_{self.layer_idx}"
        if key not in data:
            raise KeyError(f"{key} not found in {self.files[idx]}. Available: {list(data.keys())}")
        return {
            "hidden_states": data[key],
            "labels": data["labels"],
            "weights": data["weights"],
            "attention_mask": data["attention_mask"],
        }


def activation_collate_fn(batch: list[Optional[dict]]) -> Optional[dict]:
    """Collate activation samples, padding to max length in the batch."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    max_len = max(b["hidden_states"].shape[0] for b in batch)
    hidden_size = batch[0]["hidden_states"].shape[1]
    dtype = batch[0]["hidden_states"].dtype

    hidden_states = torch.zeros(len(batch), max_len, hidden_size, dtype=dtype)
    labels = torch.full((len(batch), max_len), -100.0)
    weights = torch.zeros(len(batch), max_len)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, b in enumerate(batch):
        seq_len = b["hidden_states"].shape[0]
        hidden_states[i, :seq_len] = b["hidden_states"]
        labels[i, :seq_len] = b["labels"]
        weights[i, :seq_len] = b["weights"]
        attention_mask[i, :seq_len] = b["attention_mask"]

    return {
        "hidden_states": hidden_states,
        "labels": labels,
        "weights": weights,
        "attention_mask": attention_mask,
    }
