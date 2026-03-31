"""Extract hidden states from Llama on Modal and save to a Modal Volume."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import modal
from dotenv import load_dotenv

load_dotenv()
modal.enable_output()

app = modal.App("activation-extractor")

volume = modal.Volume.from_name("probe-activations", create_if_missing=True)
VOLUME_PATH = "/vol/activations"

project_root = Path(__file__).resolve().parent.parent
trainer_mount = modal.Mount.from_local_dir(
    str(project_root / "trainer"), remote_path="/root/project/trainer"
)
utils_mount = modal.Mount.from_local_dir(
    str(project_root / "utils"), remote_path="/root/project/utils"
)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0",
        "transformers>=4.40",
        "accelerate",
        "safetensors",
        "datasets",
        "pyyaml",
        "tqdm",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={VOLUME_PATH: volume},
    mounts=[trainer_mount, utils_mount],
    timeout=7200,
)
def extract_activations(
    model_name: str,
    layers: list[int],
    max_length: int,
    run_id: str,
    splits_config: list[dict],
):
    """Extract hidden states from all splits and save to volume."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root/project")
    from trainer.config import DatasetConfig
    from trainer.dataset import create_probing_dataset

    # Load tokenizer
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    device = next(model.parameters()).device

    # Register hooks on all target layers
    captured = {}
    handles = []
    for layer_idx in layers:
        def make_hook(idx):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    captured[idx] = output[0].detach()
                else:
                    captured[idx] = output.detach()
            return hook_fn

        handle = model.model.layers[layer_idx].register_forward_hook(make_hook(layer_idx))
        handles.append(handle)

    # Process each split
    split_counts = {}
    for sc in splits_config:
        split = sc["split"]
        ds_config = DatasetConfig(
            dataset_id=f"{sc['subset']}_{split}",
            hf_repo=sc["hf_repo"],
            subset=sc["subset"],
            split=split,
            max_length=sc.get("max_length", max_length),
            pos_weight=sc.get("pos_weight", 10.0),
            neg_weight=sc.get("neg_weight", 10.0),
            default_ignore=sc.get("default_ignore", False),
            last_span_token=sc.get("last_span_token", False),
            seed=sc.get("seed", 42),
            shuffle=False,
        )

        dataset = create_probing_dataset(ds_config, tokenizer)
        print(f"Processing {split}: {len(dataset)} samples")

        out_dir = Path(VOLUME_PATH) / run_id / split
        out_dir.mkdir(parents=True, exist_ok=True)

        saved = 0
        for i in tqdm(range(len(dataset)), desc=f"Extracting {split}"):
            sample = dataset[i]
            if sample is None:
                continue

            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            attention_mask = sample["attention_mask"].unsqueeze(0).to(device)

            captured.clear()
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attention_mask)

            save_dict = {
                "labels": sample["labels"],
                "weights": sample["weights"],
                "attention_mask": sample["attention_mask"],
            }
            for layer_idx in layers:
                save_dict[f"hidden_states_{layer_idx}"] = captured[layer_idx].squeeze(0).cpu()

            torch.save(save_dict, out_dir / f"{i:04d}.pt")
            saved += 1

        split_counts[split] = saved
        print(f"Saved {saved} samples for {split}")

    # Cleanup hooks
    for h in handles:
        h.remove()

    # Write metadata
    hidden_size = model.config.hidden_size
    metadata = {
        "model_name": model_name,
        "layers": layers,
        "hidden_size": hidden_size,
        "max_length": max_length,
        "splits": split_counts,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = Path(VOLUME_PATH) / run_id / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    volume.commit()
    print(f"Extraction complete. Metadata written to {meta_path}")
    return split_counts


def main():
    parser = argparse.ArgumentParser(description="Extract activations on Modal")
    parser.add_argument("--config", default="configs/extraction_config.yaml")
    parser.add_argument("--run_id", default=None)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from trainer.config import ExtractionConfig

    config = ExtractionConfig.from_yaml(Path(args.config))
    run_id = args.run_id or config.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Build flat list of (split, dataset_config) for the remote function
    splits_config = []
    for ds_cfg in config.datasets:
        for split in ds_cfg.splits:
            splits_config.append({
                "hf_repo": ds_cfg.hf_repo,
                "subset": ds_cfg.subset,
                "split": split,
                "pos_weight": ds_cfg.pos_weight,
                "neg_weight": ds_cfg.neg_weight,
                "default_ignore": ds_cfg.default_ignore,
                "last_span_token": ds_cfg.last_span_token,
                "max_length": ds_cfg.max_length,
                "seed": ds_cfg.seed,
            })

    print(f"Run ID: {run_id}")
    print(f"Layers: {config.layers}")
    print(f"Splits: {[sc['split'] for sc in splits_config]}")

    with app.run():
        split_counts = extract_activations.remote(
            model_name=config.model_name,
            layers=config.layers,
            max_length=config.max_length,
            run_id=run_id,
            splits_config=splits_config,
        )

    print(f"\nExtraction complete. Run ID: {run_id}")
    for split, count in split_counts.items():
        print(f"  {split}: {count} samples")


if __name__ == "__main__":
    main()
