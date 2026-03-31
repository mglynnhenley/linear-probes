"""ValueHeadProbe: a linear probe that hooks into an LLM layer to detect hallucinations."""

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class ValueHeadProbe(nn.Module):
    """
    Hooks into layer N of a language model.
    Captures the hidden state at that layer.
    Runs it through a linear head to predict hallucination probability.
    """

    def __init__(self, model: nn.Module, layer_idx: int):
        super().__init__()
        self.model = model
        self.layer_idx = layer_idx

        hidden_size = model.config.hidden_size
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        self.value_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)

        # Initialize with small random weights
        torch.manual_seed(42)
        with torch.no_grad():
            self.value_head.weight.data.normal_(mean=0.0, std=0.01)
            self.value_head.bias.data.zero_()

        # Hook state
        self._hidden_states: Optional[torch.Tensor] = None
        target_layer = model.model.layers[layer_idx]
        self._hook_handle = target_layer.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        """Capture hidden states from the target layer."""
        if isinstance(output, tuple):
            self._hidden_states = output[0]
        else:
            self._hidden_states = output

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run input through model, then probe the captured hidden states."""
        with torch.no_grad():
            self.model(input_ids=input_ids, attention_mask=attention_mask)

        hidden_states = self._hidden_states
        logits = self.value_head(hidden_states).squeeze(-1)
        return logits

    def save(self, path: Path) -> None:
        """Save probe weights and config."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        torch.save(self.value_head.state_dict(), path / "value_head.pt")

        config = {
            "layer_idx": self.layer_idx,
            "hidden_size": self.value_head.in_features,
        }
        with open(path / "probe_config.json", "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, model: nn.Module, path: Path) -> "ValueHeadProbe":
        """Load a saved probe and attach it to a model."""
        path = Path(path)

        with open(path / "probe_config.json") as f:
            config = json.load(f)

        probe = cls(model, layer_idx=config["layer_idx"])

        state_dict = torch.load(path / "value_head.pt", map_location="cpu", weights_only=True)
        probe.value_head.load_state_dict(state_dict)

        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        probe.value_head.to(device=device, dtype=dtype)

        return probe

    def remove_hooks(self):
        """Remove the forward hook."""
        if self._hook_handle:
            self._hook_handle.remove()
            self._hook_handle = None
