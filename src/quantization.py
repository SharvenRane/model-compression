"""Post training dynamic quantization for PyTorch models.

Dynamic quantization stores Linear weights as int8 and quantizes activations on
the fly at inference time. It needs no calibration data, which makes it a good
fit for a quick post training compression step on CPU.
"""

import copy

import torch
import torch.nn as nn


def quantize_dynamic(model, dtype=torch.qint8):
    """Return a dynamically quantized copy of ``model``.

    The original model is left untouched. Linear layers are converted to their
    dynamic int8 counterparts. The returned model runs on CPU.
    """
    model_cpu = copy.deepcopy(model).cpu().eval()
    quantized = torch.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=dtype
    )
    return quantized


def count_quantized_linears(model):
    """Count how many Linear layers became dynamic quantized modules."""
    from torch.nn.quantized.dynamic import Linear as DynamicLinear

    count = 0
    for module in model.modules():
        if isinstance(module, DynamicLinear):
            count += 1
    return count


def max_abs_output_diff(model_a, model_b, sample):
    """Return the maximum absolute difference between two models on a sample."""
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(sample)
        out_b = model_b(sample)
    return float((out_a - out_b).abs().max().item())
