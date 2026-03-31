"""Train a linear probe on pre-extracted activations using Modal."""

import argparse
import json
import sys
from pathlib import Path

import modal
from dotenv import load_dotenv

load_dotenv()
modal.enable_output()

app = modal.App("probe-trainer")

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
        "scikit-learn",
        "tqdm",
        "pyyaml",
    )
)


@app.function(
    image=image,
    gpu="T4",
    volumes={VOLUME_PATH: volume},
    mounts=[trainer_mount, utils_mount],
    timeout=3600,
)
def train_probe(
    run_id: str,
    layer: int,
    lr: float = 1e-3,
    batch_size: int = 16,
    max_steps: int = 1000,
    eval_steps: int = 100,
    logging_steps: int = 10,
    max_grad_norm: float = 1.0,
    seed: int = 42,
):
    """Train a linear probe on pre-extracted activations."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    sys.path.insert(0, "/root/project")
    from trainer.activation_dataset import ActivationDataset, activation_collate_fn

    torch.manual_seed(seed)

    base_path = Path(VOLUME_PATH) / run_id

    # Load metadata
    with open(base_path / "metadata.json") as f:
        metadata = json.load(f)

    hidden_size = metadata["hidden_size"]
    available_layers = metadata["layers"]
    if layer not in available_layers:
        raise ValueError(f"Layer {layer} not available. Extracted layers: {available_layers}")

    print(f"Training probe on layer {layer} (hidden_size={hidden_size})")
    print(f"Config: lr={lr}, batch_size={batch_size}, max_steps={max_steps}")

    # Load datasets
    train_dataset = ActivationDataset(str(base_path), "train", layer)
    print(f"Train samples: {len(train_dataset)}")

    splits = metadata["splits"]
    eval_datasets = {}
    for split_name in splits:
        if split_name != "train":
            eval_datasets[split_name] = ActivationDataset(str(base_path), split_name, layer)
            print(f"Eval samples ({split_name}): {len(eval_datasets[split_name])}")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=activation_collate_fn
    )
    eval_loaders = {
        name: DataLoader(ds, batch_size=batch_size, collate_fn=activation_collate_fn)
        for name, ds in eval_datasets.items()
    }

    # Create probe head
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    value_head = nn.Linear(hidden_size, 1, dtype=torch.float16, device=device)
    with torch.no_grad():
        value_head.weight.data.normal_(mean=0.0, std=0.01)
        value_head.bias.data.zero_()

    optimizer = torch.optim.AdamW(value_head.parameters(), lr=lr)

    # Training loop
    step = 0
    value_head.train()
    print(f"Starting training for {max_steps} steps...")

    while step < max_steps:
        for batch in train_loader:
            if batch is None:
                continue
            if step >= max_steps:
                break

            hidden_states = batch["hidden_states"].to(device)
            labels = batch["labels"].to(device)
            weights = batch["weights"].to(device)

            logits = value_head(hidden_states).squeeze(-1)

            # Weighted BCE loss, ignoring labels == -100
            mask = labels != -100.0
            if mask.sum() == 0:
                continue

            loss = F.binary_cross_entropy_with_logits(
                logits[mask], labels[mask], weight=weights[mask], reduction="mean"
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(value_head.parameters(), max_grad_norm)
            optimizer.step()

            step += 1

            if step % logging_steps == 0:
                print(f"Step {step}/{max_steps} | Loss: {loss.item():.4f}")

            if step % eval_steps == 0:
                _run_eval(value_head, eval_loaders, device, step, max_steps)

    # Final eval
    print("Final evaluation:")
    all_metrics = _run_eval(value_head, eval_loaders, device, step, max_steps)

    # Save probe weights in ValueHeadProbe-compatible format
    output_dir = base_path / "probes" / f"layer_{layer}"
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(value_head.state_dict(), output_dir / "value_head.pt")
    probe_config = {
        "layer_idx": layer,
        "hidden_size": hidden_size,
    }
    with open(output_dir / "probe_config.json", "w") as f:
        json.dump(probe_config, f, indent=2)

    if all_metrics:
        with open(output_dir / "eval_metrics.json", "w") as f:
            json.dump(all_metrics, f, indent=2)

    volume.commit()
    print(f"Probe saved to {output_dir}")
    return all_metrics


def _run_eval(
    value_head,
    eval_loaders: dict,
    device,
    step: int,
    max_steps: int,
) -> dict:
    """Evaluate the probe on all eval splits."""
    import torch
    from sklearn.metrics import roc_auc_score

    value_head.eval()
    all_metrics = {}

    for name, loader in eval_loaders.items():
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in loader:
                if batch is None:
                    continue
                hidden_states = batch["hidden_states"].to(device)
                labels = batch["labels"].to(device)

                logits = value_head(hidden_states).squeeze(-1)
                probs = torch.sigmoid(logits)

                mask = labels != -100.0
                all_preds.append(probs[mask].cpu())
                all_labels.append(labels[mask].cpu())

        if not all_preds:
            all_metrics[name] = {"auroc": 0.0, "accuracy": 0.0}
            continue

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)

        binary_preds = (preds > 0.5).float()
        accuracy = (binary_preds == labels).float().mean().item()

        try:
            auroc = roc_auc_score(labels.numpy(), preds.numpy())
        except Exception:
            auroc = 0.0

        all_metrics[name] = {
            "auroc": round(auroc, 4),
            "accuracy": round(accuracy, 4),
            "n_samples": len(preds),
        }
        print(f"  [{step}/{max_steps}] {name}: AUROC={auroc:.4f}, Acc={accuracy:.4f}")

    value_head.train()
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Train probe on pre-extracted activations")
    parser.add_argument("--run_id", required=True, help="Extraction run ID")
    parser.add_argument("--layer", type=int, required=True, help="Layer to train on")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with app.run():
        metrics = train_probe.remote(
            run_id=args.run_id,
            layer=args.layer,
            lr=args.lr,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            logging_steps=args.logging_steps,
            seed=args.seed,
        )

    print(f"\nTraining complete. Final metrics:")
    for name, m in metrics.items():
        print(f"  {name}: AUROC={m['auroc']}, Acc={m['accuracy']}")


if __name__ == "__main__":
    main()
