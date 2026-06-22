"""Magnitude based weight pruning for PyTorch models.

The functions here implement unstructured magnitude pruning. Weights with the
smallest absolute value are zeroed until a target fraction of weights is sparse.
Two scopes are supported: per layer pruning, where each weight tensor reaches
the requested sparsity on its own, and global pruning, where a single threshold
is computed across every prunable weight in the model.
"""

import torch
import torch.nn as nn


def _prunable_modules(model):
    """Yield (name, module) pairs whose weight tensors can be pruned."""
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            yield name, module


def prune_tensor(weight, amount):
    """Return a boolean keep mask for a single weight tensor.

    Entries set to True are kept. The smallest ``amount`` fraction of weights by
    absolute value are dropped (mask value False).
    """
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be between 0 and 1")

    numel = weight.numel()
    n_prune = int(round(amount * numel))
    if n_prune == 0:
        return torch.ones_like(weight, dtype=torch.bool)
    if n_prune >= numel:
        return torch.zeros_like(weight, dtype=torch.bool)

    flat = weight.detach().abs().flatten()
    # The threshold is the magnitude of the largest weight that gets pruned.
    # kthvalue returns the k-th smallest value (1 indexed).
    threshold = torch.kthvalue(flat, n_prune).values
    mask = weight.detach().abs() > threshold

    # Ties at exactly the threshold can leave more weights alive than requested.
    # Trim the surplus deterministically so the achieved sparsity is exact.
    kept = int(mask.sum().item())
    target_kept = numel - n_prune
    if kept > target_kept:
        surplus = kept - target_kept
        at_threshold = (weight.detach().abs() == threshold) & mask
        idx = torch.nonzero(at_threshold.flatten(), as_tuple=False).flatten()
        drop = idx[:surplus]
        flat_mask = mask.flatten()
        flat_mask[drop] = False
        mask = flat_mask.reshape(weight.shape)
    return mask


def prune_model(model, amount, global_prune=False):
    """Apply magnitude pruning to every Linear and Conv2d weight in ``model``.

    The model is modified in place and also returned for convenience. The masks
    are applied directly to the weights so the zeros persist and can later be
    measured. A dictionary mapping module name to its keep mask is returned so
    callers can re apply or inspect the masks.
    """
    modules = list(_prunable_modules(model))
    if not modules:
        raise ValueError("model has no prunable Linear or Conv2d layers")

    masks = {}
    if global_prune:
        masks = _global_masks(modules, amount)
    else:
        for name, module in modules:
            masks[name] = prune_tensor(module.weight, amount)

    with torch.no_grad():
        for name, module in modules:
            module.weight.mul_(masks[name].to(module.weight.dtype))
    return model, masks


def _global_masks(modules, amount):
    """Compute keep masks using one threshold shared across all weights."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be between 0 and 1")

    all_abs = torch.cat([m.weight.detach().abs().flatten() for _, m in modules])
    total = all_abs.numel()
    n_prune = int(round(amount * total))

    if n_prune == 0:
        return {name: torch.ones_like(m.weight, dtype=torch.bool) for name, m in modules}
    if n_prune >= total:
        return {name: torch.zeros_like(m.weight, dtype=torch.bool) for name, m in modules}

    threshold = torch.kthvalue(all_abs, n_prune).values
    masks = {name: (m.weight.detach().abs() > threshold) for name, m in modules}

    # Trim ties so the global achieved sparsity is exact.
    kept = sum(int(mask.sum().item()) for mask in masks.values())
    target_kept = total - n_prune
    surplus = kept - target_kept
    if surplus > 0:
        for name, module in modules:
            if surplus <= 0:
                break
            mask = masks[name]
            at_threshold = (module.weight.detach().abs() == threshold) & mask
            idx = torch.nonzero(at_threshold.flatten(), as_tuple=False).flatten()
            drop = idx[:surplus]
            flat_mask = mask.flatten()
            flat_mask[drop] = False
            masks[name] = flat_mask.reshape(mask.shape)
            surplus -= drop.numel()
    return masks


def sparsity(model):
    """Return the overall fraction of zeroed weights across prunable layers."""
    total = 0
    zeros = 0
    for _, module in _prunable_modules(model):
        w = module.weight.detach()
        total += w.numel()
        zeros += int((w == 0).sum().item())
    if total == 0:
        return 0.0
    return zeros / total


def layer_sparsity(model):
    """Return a dict of per layer zero fraction for prunable layers."""
    out = {}
    for name, module in _prunable_modules(model):
        w = module.weight.detach()
        out[name] = int((w == 0).sum().item()) / w.numel()
    return out
