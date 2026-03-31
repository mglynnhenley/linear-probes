"""Shared test fixtures for hallucination probe tests."""

import pytest
import torch
import torch.nn as nn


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


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def sample_inputs():
    input_ids = torch.randint(0, 100, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.long)
    return input_ids, attention_mask
