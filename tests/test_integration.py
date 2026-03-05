"""Integration tests verifying end-to-end flow with fake data."""

import json

import torch
import torch.nn as nn

from annotator.models import AnnotatedSpan, DatasetItem
from annotator.parser import parse_annotation_response
from annotator.aligner import assign_span_positions
from trainer.dataset_converters import prepare_longform_dataset
from trainer.model import ValueHeadProbe
from trainer.train import compute_loss
from app.components import score_to_color, render_scored_tokens


class FakeConfig:
    hidden_size = 64
    num_hidden_layers = 4


class FakeLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        return (self.linear(x),)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = FakeConfig()
        layers = nn.ModuleList([FakeLayer(64) for _ in range(4)])
        self.model = nn.Module()
        self.model.layers = layers

    def forward(self, input_ids=None, attention_mask=None):
        x = torch.randn(input_ids.shape[0], input_ids.shape[1], 64)
        for layer in self.model.layers:
            x = layer(x)[0]
        return x


def test_annotation_to_training_pipeline():
    """Test: annotation JSON -> parse -> align -> convert to ProbingItem -> check labels."""
    annotation_json = json.dumps([
        {"span": "1879", "label": "Supported", "reasoning": "Correct year"},
        {"span": "Munich", "label": "Not Supported", "reasoning": "Actually Ulm"},
    ])

    spans = parse_annotation_response(annotation_json)
    assert len(spans) == 2

    completion = "Einstein was born in 1879 in Munich."
    aligned = assign_span_positions(spans, completion)
    assert aligned[0].index is not None
    assert aligned[1].index is not None

    item = DatasetItem(
        conversation=[
            {"role": "user", "content": "Tell me about Einstein"},
            {"role": "assistant", "content": completion},
        ],
        annotations=aligned,
    )

    hf_row = item.model_dump()
    probing_items = prepare_longform_dataset([hf_row])
    assert len(probing_items) == 1
    assert any(s.label == 1.0 for s in probing_items[0].spans)  # Munich = hallucinated
    assert any(s.label == 0.0 for s in probing_items[0].spans)  # 1879 = supported


def test_probe_training_step():
    """Test: one forward pass and loss computation through the probe."""
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)
    labels = torch.zeros(2, 10)
    labels[0, 5] = 1.0
    labels[1, :] = -100.0
    weights = torch.ones(2, 10)

    logits = probe(input_ids, attention_mask)
    loss = compute_loss(logits, labels, weights)

    assert loss.item() > 0
    loss.backward()
    assert probe.value_head.weight.grad is not None


def test_frontend_rendering():
    """Test: token scores render to colored HTML."""
    tokens = [
        {"token": "Hello", "prob": 0.1},
        {"token": " world", "prob": 0.8},
    ]
    html = render_scored_tokens(tokens)
    assert "#2ecc71" in html
    assert "#e74c3c" in html
    assert "Hello" in html
    assert "world" in html


def test_probe_save_load_roundtrip(tmp_path):
    """Test: save probe, load into new model, verify weights match."""
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=1)

    probe.save(tmp_path / "probe")

    model2 = FakeModel()
    probe2 = ValueHeadProbe.load(model2, tmp_path / "probe")

    assert torch.allclose(probe.value_head.weight, probe2.value_head.weight)
    assert torch.allclose(probe.value_head.bias, probe2.value_head.bias)
