import math

import pytest
import torch

from src.model import build_model
from src.pruning import (
    prune_tensor,
    prune_model,
    sparsity,
    layer_sparsity,
)


@pytest.mark.parametrize("amount", [0.0, 0.25, 0.5, 0.8, 0.9, 1.0])
def test_prune_tensor_achieves_requested_sparsity(amount):
    torch.manual_seed(7)
    w = torch.randn(40, 50)
    mask = prune_tensor(w, amount)
    dropped = int((~mask).sum().item())
    expected = int(round(amount * w.numel()))
    assert dropped == expected


def test_prune_tensor_drops_smallest_magnitudes():
    w = torch.tensor([[0.1, -5.0, 0.2, 4.0, -0.05, 3.0]])
    mask = prune_tensor(w, amount=0.5)
    # Half of six is three weights dropped. The three smallest magnitudes are
    # 0.05, 0.1 and 0.2, so those positions must be masked out.
    kept_vals = w[mask].abs().tolist()
    dropped_vals = sorted(w[~mask].abs().tolist())
    assert dropped_vals == pytest.approx([0.05, 0.1, 0.2], abs=1e-5)
    assert min(kept_vals) > max(dropped_vals)


def test_prune_model_per_layer_sparsity_is_exact():
    model = build_model(seed=1)
    amount = 0.7
    prune_model(model, amount, global_prune=False)
    per_layer = layer_sparsity(model)
    assert len(per_layer) == 3
    for name, frac in per_layer.items():
        # Each layer reaches the requested sparsity up to integer rounding.
        # Tolerance accounts for one weight of rounding on small tensors.
        assert abs(frac - amount) < 0.01, (name, frac)


def test_prune_model_global_overall_sparsity_is_exact():
    model = build_model(seed=2)
    amount = 0.6
    prune_model(model, amount, global_prune=True)
    achieved = sparsity(model)
    assert abs(achieved - amount) < 1e-3


def test_global_pruning_uses_shared_threshold():
    # With a global threshold the per layer sparsities are allowed to differ,
    # but the overall sparsity must match the request. A layer with large
    # weights should keep more of them than a layer with small weights.
    model = build_model(seed=3)
    with torch.no_grad():
        model.fc1.weight.mul_(0.01)  # tiny weights, should be pruned heavily
        model.fc3.weight.mul_(100.0)  # large weights, should be kept
    prune_model(model, amount=0.5, global_prune=True)
    per_layer = layer_sparsity(model)
    assert per_layer["fc1"] > per_layer["fc3"]
    assert abs(sparsity(model) - 0.5) < 1e-3


def test_pruned_weights_are_actually_zero():
    model = build_model(seed=4)
    prune_model(model, amount=0.5, global_prune=False)
    zeros = int((model.fc1.weight == 0).sum().item())
    assert zeros > 0


def test_prune_tensor_rejects_bad_amount():
    w = torch.randn(4, 4)
    with pytest.raises(ValueError):
        prune_tensor(w, amount=1.5)
    with pytest.raises(ValueError):
        prune_tensor(w, amount=-0.1)


def test_pruning_preserves_output_when_amount_zero():
    model = build_model(seed=5)
    x = torch.randn(8, 64)
    with torch.no_grad():
        before = model(x).clone()
    prune_model(model, amount=0.0, global_prune=False)
    with torch.no_grad():
        after = model(x)
    assert torch.allclose(before, after)
