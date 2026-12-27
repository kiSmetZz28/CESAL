import numpy as np
import pytest
import torch
import torch.nn as nn

from cesal_core.utils.energy import (block_scores, compute_energy_batch, energy_temperature, group_max,
                                     my_kl_loss, split_blocks)


class _TinyModel(nn.Module):
    """Minimal EM-AT stub: returns (output, [series], [prior], None)."""

    def __init__(self, win_size: int, n_features: int):
        super().__init__()
        self.win_size = win_size
        self.n_features = n_features
        self.linear = nn.Linear(n_features, n_features)

    def forward(self, x):
        B, W, F = x.shape
        output = self.linear(x)
        attn = torch.softmax(torch.randn(B, 1, W, W), dim=-1)
        return output, [attn], [attn], None


@pytest.fixture
def tiny_model():
    m = _TinyModel(win_size=10, n_features=4)
    m.eval()
    return m


def test_my_kl_loss_nonnegative():
    p = torch.softmax(torch.randn(2, 3, 5), dim=-1)
    q = torch.softmax(torch.randn(2, 3, 5), dim=-1)
    loss = my_kl_loss(p, q)
    assert (loss >= 0).all()


def test_my_kl_loss_shape():
    p = torch.softmax(torch.randn(4, 3, 8), dim=-1)
    q = torch.softmax(torch.randn(4, 3, 8), dim=-1)
    loss = my_kl_loss(p, q)
    assert loss.shape == (4,)


def test_compute_energy_batch_shape(tiny_model):
    # One energy per position: [B, win_size]; block_scores turns it into one score per input.
    x = torch.randn(6, 10, 4)
    energy = compute_energy_batch(tiny_model, x, win_size=10, temperature=energy_temperature(3))
    assert energy.shape == (6, 10)


def test_compute_energy_batch_nonnegative(tiny_model):
    x = torch.randn(3, 10, 4)
    energy = compute_energy_batch(tiny_model, x, win_size=10, temperature=energy_temperature(3))
    assert (energy >= 0).all()


def test_compute_energy_batch_dtype(tiny_model):
    x = torch.randn(2, 10, 4)
    energy = compute_energy_batch(tiny_model, x, win_size=10, temperature=energy_temperature(3))
    assert isinstance(energy, np.ndarray)


def test_temperature_averages_the_layer_terms():
    assert energy_temperature(3) == pytest.approx(1 / 3) and energy_temperature(8) == pytest.approx(1 / 8)


def test_block_score_is_the_highest_real_event_energy():
    energy = np.array([[0.2, 0.9, 5.0], [0.4, 0.1, 0.3]])
    real = np.array([[True, True, False], [True, True, True]])   # position 2 of block 0 is padding
    np.testing.assert_array_equal(block_scores(energy, real), [0.9, 0.4])


def test_group_max_merges_the_inputs_of_a_split_block():
    groups = np.array([0, 1, 1, 2])
    assert split_blocks(groups) and not split_blocks(np.arange(4)) and not split_blocks(None)
    np.testing.assert_array_equal(group_max(np.array([1., 5., 2., 3.]), groups), [1., 5., 3.])
    two = group_max(np.array([[1., 0.], [2., 9.], [3., 1.], [0., 0.]]), groups)
    np.testing.assert_array_equal(two, [[1., 0.], [3., 9.], [0., 0.]])
    same = np.array([4., 2.])
    assert group_max(same, np.arange(2)) is same
