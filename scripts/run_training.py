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
