"""Tests for LoRAProbe class."""

import json
from unittest.mock import patch, MagicMock

import torch
import torch.nn as nn

from tests.conftest import FakeModel
from trainer.model import LoRAProbe


def test_lora_probe_init():
    """LoRAProbe registers hook on correct layer and creates value_head."""
    model = FakeModel()
    probe = LoRAProbe(model, layer_idx=2, hidden_size=64)

    assert probe.layer_idx == 2
    assert probe.value_head.in_features == 64
    assert probe.value_head.out_features == 1
    assert probe._hook_handle is not None

    probe.remove_hooks()


def test_lora_probe_forward_shape():
    """LoRAProbe.forward() returns (batch, seq_len) logits."""
    model = FakeModel()
    probe = LoRAProbe(model, layer_idx=2, hidden_size=64)

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    assert logits.shape == (2, 10)

    probe.remove_hooks()


def test_lora_probe_forward_grad():
    """Gradients flow to value_head but not the base model."""
    model = FakeModel()
    probe = LoRAProbe(model, layer_idx=2, hidden_size=64)

    input_ids = torch.randint(0, 100, (1, 5))
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    loss = logits.mean()
    loss.backward()

    assert probe.value_head.weight.grad is not None
    for param in model.parameters():
        assert param.grad is None

    probe.remove_hooks()


def test_lora_probe_hidden_states_assertion():
    """LoRAProbe raises AssertionError if hook doesn't fire."""
    model = FakeModel()
    probe = LoRAProbe(model, layer_idx=2, hidden_size=64)

    # Remove hook so it won't fire
    probe.remove_hooks()

    input_ids = torch.randint(0, 100, (1, 5))
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    try:
        probe(input_ids, attention_mask)
        assert False, "Should have raised AssertionError"
    except AssertionError as e:
        assert "Hook did not capture hidden states" in str(e)


def test_lora_probe_load_roundtrip(tmp_path):
    """LoRAProbe.load() loads probe_config.json and probe_head.bin."""
    model = FakeModel()

    # Create fake probe directory
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()

    config = {"layer_idx": 2, "hidden_size": 64}
    with open(probe_dir / "probe_config.json", "w") as f:
        json.dump(config, f)

    # Create fake probe head weights
    head = nn.Linear(64, 1)
    torch.save(head.state_dict(), probe_dir / "probe_head.bin")

    # Create minimal adapter config (PeftModel.from_pretrained will be mocked)
    adapter_config = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "target_modules": ["linear"],
        "base_model_name_or_path": "fake",
    }
    with open(probe_dir / "adapter_config.json", "w") as f:
        json.dump(adapter_config, f)

    # Mock PeftModel.from_pretrained to return the model unchanged
    with patch("trainer.model.PeftModelClass", create=True) as mock_peft:
        # We need to mock the import inside LoRAProbe.load
        mock_peft_model = MagicMock(wraps=model)
        mock_peft_model.parameters = model.parameters
        mock_peft_model.eval = MagicMock(return_value=mock_peft_model)

        # Mock so get_base_model returns the fake model
        mock_peft_model.get_base_model = MagicMock(return_value=model)

        with patch("peft.PeftModel.from_pretrained", return_value=mock_peft_model):
            probe = LoRAProbe.load(model, probe_dir)

    assert probe.layer_idx == 2
    assert probe.value_head.in_features == 64

    # Verify weights loaded (not random init)
    w_loaded = probe.value_head.weight.data
    w_expected = head.weight.data
    assert torch.allclose(w_loaded, w_expected)


def test_load_lora_probe_from_hub_mock():
    """load_lora_probe_from_hub downloads from HF and returns LoRAProbe."""
    from unittest.mock import patch
    import tempfile
    import os

    model = FakeModel()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create fake probe files in expected structure
        variant_dir = os.path.join(tmpdir, "llama3_3_70b_lora_lambda_kl_0_05")
        os.makedirs(variant_dir)

        config = {"layer_idx": 2, "hidden_size": 64}
        with open(os.path.join(variant_dir, "probe_config.json"), "w") as f:
            json.dump(config, f)

        head = nn.Linear(64, 1)
        torch.save(head.state_dict(), os.path.join(variant_dir, "probe_head.bin"))

        adapter_config = {
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 8,
            "target_modules": ["linear"],
            "base_model_name_or_path": "fake",
        }
        with open(os.path.join(variant_dir, "adapter_config.json"), "w") as f:
            json.dump(adapter_config, f)

        mock_peft_model = MagicMock(wraps=model)
        mock_peft_model.parameters = model.parameters
        mock_peft_model.eval = MagicMock(return_value=mock_peft_model)
        mock_peft_model.get_base_model = MagicMock(return_value=model)

        with patch("huggingface_hub.snapshot_download", return_value=tmpdir), \
             patch("peft.PeftModel.from_pretrained", return_value=mock_peft_model):
            from inference.probe_loader import load_lora_probe_from_hub
            probe = load_lora_probe_from_hub(model)

        assert isinstance(probe, LoRAProbe)
        assert probe.layer_idx == 2
