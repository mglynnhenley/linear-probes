"""Training script for hallucination detection probes."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from dotenv import load_dotenv

from trainer.config import TrainingConfig
from trainer.dataset import create_probing_dataset, collate_fn
from trainer.model import ValueHeadProbe
from utils.file_utils import save_json
from utils.model_utils import load_model_and_tokenizer

load_dotenv()


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weighted binary cross-entropy loss, ignoring labels == -100."""
    mask = labels != -100.0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)

    logits_masked = logits[mask]
    labels_masked = labels[mask]
    weights_masked = weights[mask]

    loss = F.binary_cross_entropy_with_logits(
        logits_masked,
        labels_masked,
        weight=weights_masked,
        reduction="mean",
    )
    return loss


def evaluate(
    probe: ValueHeadProbe,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    """Evaluate the probe and return metrics."""
    probe.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = probe(input_ids, attention_mask)
            probs = torch.sigmoid(logits)

            mask = labels != -100.0
            all_preds.append(probs[mask].cpu())
            all_labels.append(labels[mask].cpu())

    if not all_preds:
        return {"auroc": 0.0, "accuracy": 0.0}

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)

    binary_preds = (preds > 0.5).float()
    accuracy = (binary_preds == labels).float().mean().item()

    try:
        from sklearn.metrics import roc_auc_score

        auroc = roc_auc_score(labels.numpy(), preds.numpy())
    except Exception:
        auroc = 0.0

    probe.train()
    return {"auroc": auroc, "accuracy": accuracy, "n_samples": len(preds)}


def train(config: TrainingConfig):
    """Main training function."""
    print(f"Loading model: {config.probe_config.model_name}")
    model, tokenizer = load_model_and_tokenizer(config.probe_config.model_name)
    device = next(model.parameters()).device

    print(f"Setting up probe on layer {config.probe_config.layer}")
    probe = ValueHeadProbe(model, layer_idx=config.probe_config.layer)

    for param in model.parameters():
        param.requires_grad = False
    for param in probe.value_head.parameters():
        param.requires_grad = True

    print("Loading training datasets...")
    train_datasets = [create_probing_dataset(ds_cfg, tokenizer) for ds_cfg in config.train_datasets]
    train_dataset = train_datasets[0]
    for ds in train_datasets[1:]:
        train_dataset = train_dataset + ds

    print("Loading eval datasets...")
    eval_datasets = {
        ds_cfg.dataset_id: create_probing_dataset(ds_cfg, tokenizer)
        for ds_cfg in config.eval_datasets
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    eval_loaders = {
        name: DataLoader(ds, batch_size=config.per_device_eval_batch_size, collate_fn=collate_fn)
        for name, ds in eval_datasets.items()
    }

    optimizer = torch.optim.AdamW(probe.value_head.parameters(), lr=config.probe_head_lr)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    probe.train()

    print(f"Starting training for {config.max_steps} steps...")
    while step < config.max_steps:
        for batch in train_loader:
            if batch is None:
                continue
            if step >= config.max_steps:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            weights = batch["weights"].to(device)

            logits = probe(input_ids, attention_mask)
            loss = compute_loss(logits, labels, weights)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.value_head.parameters(), config.max_grad_norm)
            optimizer.step()

            step += 1

            if step % config.logging_steps == 0:
                print(f"Step {step}/{config.max_steps} | Loss: {loss.item():.4f}")

            if step % config.eval_steps == 0:
                print(f"Evaluating at step {step}...")
                for name, loader in eval_loaders.items():
                    metrics = evaluate(probe, loader, device)
                    print(f"  {name}: AUROC={metrics['auroc']:.4f}, Acc={metrics['accuracy']:.4f}")

    print(f"Saving probe to {output_dir}")
    probe.save(output_dir)

    print("Final evaluation:")
    all_metrics = {}
    for name, loader in eval_loaders.items():
        metrics = evaluate(probe, loader, device)
        print(f"  {name}: AUROC={metrics['auroc']:.4f}, Acc={metrics['accuracy']:.4f}")
        all_metrics[name] = metrics

    save_json(all_metrics, output_dir / "eval_metrics.json")
    print("Training complete.")
