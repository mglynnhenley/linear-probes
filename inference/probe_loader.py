"""Load a trained probe and attach it to a model for inference."""

from pathlib import Path

from trainer.model import ValueHeadProbe


def load_probe_for_inference(
    model,
    probe_path: str | Path,
) -> ValueHeadProbe:
    """Load a trained probe from disk and attach to a model."""
    probe = ValueHeadProbe.load(model, Path(probe_path))
    probe.eval()
    return probe
