"""Load a trained probe and attach it to a model for inference."""

from pathlib import Path

from trainer.model import LoRAProbe, ValueHeadProbe


def load_probe_for_inference(
    model,
    probe_path: str | Path,
) -> ValueHeadProbe:
    """Load a trained probe from disk and attach to a model."""
    probe = ValueHeadProbe.load(model, Path(probe_path))
    probe.eval()
    return probe


def load_lora_probe_from_hub(
    model,
    repo_id: str = "obalcells/hallucination-probes",
    variant: str = "llama3_3_70b_lora_lambda_kl_0_05",
    cache_dir: str | Path | None = None,
) -> LoRAProbe:
    """Download a LoRA probe from HuggingFace Hub and attach to model.

    Returns a LoRAProbe with the base model wrapped by PeftModel and
    the pretrained probe head loaded.
    """
    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(
        repo_id,
        allow_patterns=[f"{variant}/*"],
        cache_dir=cache_dir,
    )
    probe_dir = Path(snapshot_path) / variant

    probe = LoRAProbe.load(model, probe_dir)
    probe.eval()
    return probe
