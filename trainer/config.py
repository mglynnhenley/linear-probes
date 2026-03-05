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
