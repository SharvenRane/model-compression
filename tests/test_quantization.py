import torch

from src.model import build_model
from src.pruning import prune_model
from src.quantization import (
    quantize_dynamic,
    count_quantized_linears,
    max_abs_output_diff,
)


def test_quantize_converts_linear_layers():
    model = build_model(seed=10)
    qmodel = quantize_dynamic(model)
    # The SmallMLP has three Linear layers, all of which should convert.
    assert count_quantized_linears(qmodel) == 3


def test_quantize_leaves_original_untouched():
    model = build_model(seed=11)
    original_weight = model.fc1.weight.detach().clone()
    quantize_dynamic(model)
    assert torch.equal(model.fc1.weight.detach(), original_weight)


def test_quantized_output_close_to_original():
    model = build_model(seed=12)
    qmodel = quantize_dynamic(model)
    x = torch.randn(16, 64)
    diff = max_abs_output_diff(model, qmodel, x)
    # int8 dynamic quantization introduces small rounding error. On this tiny
    # network with unit scale inputs the deviation stays well under this bound.
    assert diff < 0.1, diff


def test_quantized_output_shape_matches():
    model = build_model(seed=13)
    qmodel = quantize_dynamic(model)
    x = torch.randn(4, 64)
    with torch.no_grad():
        out = qmodel(x)
    assert out.shape == (4, 10)


def test_prune_then_quantize_pipeline():
    # The full compression pipeline: prune to a target sparsity, then apply
    # dynamic quantization. The compressed model should still track the pruned
    # baseline closely on random input.
    model = build_model(seed=14)
    prune_model(model, amount=0.5, global_prune=True)
    qmodel = quantize_dynamic(model)
    x = torch.randn(16, 64)
    diff = max_abs_output_diff(model, qmodel, x)
    assert diff < 0.1, diff
    assert count_quantized_linears(qmodel) == 3


def test_quantized_model_is_deterministic():
    model = build_model(seed=15)
    qmodel = quantize_dynamic(model)
    x = torch.randn(8, 64)
    with torch.no_grad():
        a = qmodel(x)
        b = qmodel(x)
    assert torch.equal(a, b)
