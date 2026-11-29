"""Preserve a frozen five-view depth forward and replay only views that receive a depth derivative."""
import torch
from torch.autograd.function import once_differentiable
from tco_full40_recompute import TAPS


def active_views(derivatives, images):
    """The view axis is one for both depth [B,S,H,W,1] and confidence [B,S,H,W]."""
    views = images.size(1)
    mask = torch.zeros(views, device=images.device, dtype=torch.bool)
    for g in derivatives:
        if g is not None:
            mask |= g.reshape(views, -1).ne(0).any(dim=1)
    return mask.nonzero(as_tuple=True)[0].tolist()


def tap_list(taps):
    arrays = [None] * (TAPS[-1] + 1)
    for ix, tap in zip(TAPS, taps):
        arrays[ix] = tap
    return arrays


class SupportedDepthVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, native, observe, patch_start, images, *taps):
        ctx.native = native
        ctx.observe = observe
        ctx.patch_start = patch_start
        ctx.device_type = images.device.type
        ctx.amp = torch.is_autocast_enabled(ctx.device_type)
        ctx.dtype = torch.get_autocast_dtype(ctx.device_type)
        ctx.cache = torch.is_autocast_cache_enabled()
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(images, *taps)
        return tuple(native(tap_list(taps), images, patch_start))

    @staticmethod
    @once_differentiable
    def backward(ctx, g_depth, g_conf):
        images, *taps = ctx.saved_tensors
        gradients = (g_depth, g_conf)
        supported = active_views(gradients, images)
        selection = slice(supported[0], supported[0] + 1) if len(supported) == 1 else slice(None)
        needs = ctx.needs_input_grad[4:]
        if ctx.observe is not None:
            ctx.observe(supported)
        if not supported:
            return (None,) * 4 + tuple(torch.zeros_like(t) if n else None for t,n in zip(taps, needs))
        with torch.enable_grad(), torch.autocast(ctx.device_type, enabled=ctx.amp, dtype=ctx.dtype,
                                                  cache_enabled=ctx.cache):
            inputs = [t[:, selection].detach().requires_grad_(n) for t,n in zip(taps, needs)]
            outputs = ctx.native(tap_list(inputs), images[:, selection], ctx.patch_start)
            pairs = [(out, g[:, selection]) for out,g in zip(outputs, gradients) if g is not None]
            grads = iter(torch.autograd.grad([v[0] for v in pairs], [t for t in inputs if t.requires_grad],
                                             grad_outputs=[v[1] for v in pairs]))
        result = []
        for tap, required in zip(taps, needs):
            if not required:
                result.append(None)
                continue
            grad = next(grads)
            if len(supported) == 1:
                full = torch.zeros_like(tap)
                full[:, selection] = grad
                grad = full
            result.append(grad)
        return (None,) * 4 + tuple(result)


def install_supported_backward(head, observe=None):
    """Use only for the pinned per-view eval head, frozen at the point of a gradient-bearing call."""
    if (type(head).__name__ != "DPTHead" or type(head).__module__ != "vggt.heads.dpt_head"
            or tuple(head.intermediate_layer_idx) != TAPS or head.feature_only):
        raise ValueError("Expected the pinned four-tap VGGT depth-and-confidence DPT head")
    native = head.forward

    def forward(aggregated_tokens_list, images, patch_start_idx, frames_chunk_size=8):
        taps = tuple(aggregated_tokens_list[ix] for ix in TAPS)
        if (not torch.is_grad_enabled() or head.training or images.requires_grad or images.shape[:2] != (1,5)
                or frames_chunk_size != 8 or not any(t.requires_grad for t in taps)
                or any(p.requires_grad for p in head.parameters())):
            return native(aggregated_tokens_list, images, patch_start_idx, frames_chunk_size)
        return SupportedDepthVjp.apply(native, observe, patch_start_idx, images, *taps)

    head.forward = forward
