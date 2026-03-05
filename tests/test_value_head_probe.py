import torch
import torch.nn as nn

from trainer.model import ValueHeadProbe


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


def test_value_head_probe_shape():
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    assert logits.shape == (2, 10)


def test_value_head_probe_grad():
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    input_ids = torch.randint(0, 100, (1, 5))
    attention_mask = torch.ones(1, 5, dtype=torch.long)

    logits = probe(input_ids, attention_mask)
    loss = logits.mean()
    loss.backward()

    assert probe.value_head.weight.grad is not None
    for param in model.parameters():
        assert param.grad is None


def test_value_head_probe_save_load(tmp_path):
    model = FakeModel()
    probe = ValueHeadProbe(model, layer_idx=2)

    probe.save(tmp_path)

    model2 = FakeModel()
    probe2 = ValueHeadProbe.load(model2, tmp_path)

    assert probe2.layer_idx == 2

    w1 = probe.value_head.weight.data
    w2 = probe2.value_head.weight.data
    assert torch.allclose(w1, w2)
