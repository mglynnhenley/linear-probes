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
