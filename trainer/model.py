"""Probes that hook into LLM layers to detect hallucinations.

ValueHeadProbe: simple linear probe on frozen model hidden states.
LoRAProbe: LoRA-adapted model + linear probe head (pretrained from obalcells/hallucination-probes).
"""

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


class LoRAProbe(nn.Module):
    """
    LoRA-adapted probe: wraps a base model with a PEFT LoRA adapter and
    attaches a linear classification head to a target decoder layer.

    Used with pretrained probes from obalcells/hallucination-probes.
    The LoRA adapter modifies hidden states to be more informative for
    hallucination detection. The linear head then classifies per-token.
    """

    def __init__(self, model: nn.Module, layer_idx: int, hidden_size: int):
        super().__init__()
        self.model = model
        self.layer_idx = layer_idx

        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        self.value_head = nn.Linear(hidden_size, 1, device=device, dtype=dtype)

        self._hidden_states: Optional[torch.Tensor] = None
        target_layer = self._get_target_layer(model, layer_idx)
        self._hook_handle = target_layer.register_forward_hook(self._hook_fn)

    @staticmethod
    def _get_target_layer(model: nn.Module, layer_idx: int) -> nn.Module:
        """Find decoder layer, handling PeftModel wrapping.

        PeftModel modifies sub-modules (q_proj, etc.) within each layer but
        the layer objects themselves are unchanged. So hooks fire correctly
        regardless of access path.
        """
        # PeftModel.get_base_model() returns the unwrapped model (e.g. LlamaForCausalLM)
        if hasattr(model, "get_base_model"):
            inner = model.get_base_model()
        else:
            inner = model
        return inner.model.layers[layer_idx]

    def _hook_fn(self, module, input, output):
        if isinstance(output, tuple):
            self._hidden_states = output[0]
        else:
            self._hidden_states = output

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run input through LoRA-adapted model, probe captured hidden states."""
        with torch.no_grad():
            self.model(input_ids=input_ids, attention_mask=attention_mask)

        assert self._hidden_states is not None, (
            f"Hook did not capture hidden states at layer {self.layer_idx}. "
            f"Check that the hook is registered on the correct layer path. "
            f"Model type: {type(self.model).__name__}"
        )

        hidden_states = self._hidden_states
        logits = self.value_head(hidden_states).squeeze(-1)
        return logits

    @classmethod
    def load(cls, model: nn.Module, probe_dir: str | Path) -> "LoRAProbe":
        """Load a LoRA probe from a directory with adapter weights and probe head.

        The directory should contain:
        - adapter_config.json + adapter_model.safetensors (PEFT LoRA adapter)
        - probe_config.json (layer_idx, hidden_size)
        - probe_head.bin (linear head state_dict)
        """
        from peft import PeftModel as PeftModelClass

        probe_dir = Path(probe_dir)

        with open(probe_dir / "probe_config.json") as f:
            config = json.load(f)

        layer_idx = config["layer_idx"]
        hidden_size = config["hidden_size"]

        # Wrap base model with LoRA adapter
        peft_model = PeftModelClass.from_pretrained(model, str(probe_dir))
        peft_model.eval()

        # Create probe on the wrapped model
        probe = cls(peft_model, layer_idx, hidden_size)

        # Load pretrained probe head weights
        head_state = torch.load(
            probe_dir / "probe_head.bin", map_location="cpu", weights_only=True
        )
        probe.value_head.load_state_dict(head_state)

        device = next(peft_model.parameters()).device
        dtype = next(peft_model.parameters()).dtype
        probe.value_head.to(device=device, dtype=dtype)

        return probe

    def remove_hooks(self):
        """Remove the forward hook."""
        if self._hook_handle:
            self._hook_handle.remove()
            self._hook_handle = None
