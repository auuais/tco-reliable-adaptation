"""Balance source-view coverage without changing the ten view-rendering calls."""
from contextlib import contextmanager
from functools import wraps
from random import Random
from unittest.mock import patch


def balanced_sources(seed):
    rng = Random(0x54434F + seed)
    return rng.sample(range(5), 5) + rng.sample(range(5), 5)


def set_source(order, source):
    """Swap view labels so the chosen source leads, preserving the other random target order."""
    import torch
    chosen = order.new_tensor(source)
    old = order[0]
    return torch.where(order == chosen, old, torch.where(order == old, chosen, order))


@contextmanager
def balanced_renderer(torch, tco_module, seed):
    """Keep the original CUDA RNG draws and let the existing worker record the actual returned orders."""
    native_perm, native_loss = torch.randperm, tco_module.compute_tco_losses
    sources = []
    used = []
    in_loss = False

    @wraps(native_perm)
    def draw(*args, **kwargs):
        value = native_perm(*args, **kwargs)
        if not in_loss:
            return value
        if not sources:
            sources.extend(balanced_sources(seed))
        if value.ndim != 1 or value.numel() != 5 or len(used) >= len(sources):
            raise ValueError("Unexpected renderer random permutation")
        desired = sources[len(used)]
        used.append(desired)
        return set_source(value, desired)

    @wraps(native_loss)
    def loss(*args, **kwargs):
        nonlocal in_loss
        if in_loss:
            raise ValueError("Nested rendering loss")
        in_loss = True
        count = len(used)
        try:
            result = native_loss(*args, **kwargs)
        finally:
            in_loss = False
        if len(used) != count + 1:
            raise ValueError("Expected a single source draw per update")
        return result

    with patch.object(torch, "randperm", draw), patch.object(tco_module, "compute_tco_losses", loss):
        yield used
    if len(used) != 10 or used != sources:
        raise ValueError("Did not complete the registered two source cycles")
