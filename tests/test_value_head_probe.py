import torch

from tests.conftest import FakeModel
from trainer.model import ValueHeadProbe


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
