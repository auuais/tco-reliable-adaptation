"""Use public camera priors as the actual source and target cameras in TCO's renderer."""
import hashlib

import torch

from tco_one_percent_geometry import scene_scale


FIXED = {"Fixed10", "Fixed10FrozenScale", "Fixed10FrozenScaleAux"}
STEPS = {"ZERO": 0, "Full4": 4, "Full5": 5, "Full10": 10, "Cache10": 10,
         **dict.fromkeys(FIXED, 10)}


def homogeneous(matrix):
    if matrix.shape[-2:] == (4, 4):
        return matrix
    if matrix.shape[-2:] != (3, 4):
        raise ValueError("Expected 3x4 or 4x4 W2C")
    bottom = matrix.new_zeros((*matrix.shape[:-2], 1, 4))
    bottom[..., 0, 3] = 1
    return torch.cat((matrix, bottom), dim=-2)


def gauge(supplied, predicted):
    with torch.no_grad(), torch.autocast(supplied.device.type, enabled=False):
        scale, report = scene_scale(supplied[0].float(), predicted[0].float())
    if scale is None:
        raise ValueError(f"Unobservable camera scale ({report['pairs']} valid baselines)")
    return scale.detach(), report


class FixedRig:
    def __init__(self, w2c, K, learned_scale):
        self.w2c = homogeneous(w2c.detach().float())
        self.K = K.detach().float()
        with torch.autocast(self.w2c.device.type, enabled=False):
            self.c2w = torch.linalg.inv(self.w2c)
        self.a = torch.nn.Parameter(self.w2c.new_zeros(()), requires_grad=learned_scale)
        self.s0 = self.scale_report = None
        self.trajectory = [self.a.detach().clone()]
        self.scalar_gradients = []
        self.calls = 0

    def initialize(self, native_w2c):
        if self.s0 is not None:
            raise RuntimeError("The initial gauge must be estimated exactly once")
        self.s0, self.scale_report = gauge(self.w2c, native_w2c)

    def metric(self, raw_depth):
        with torch.autocast(raw_depth.device.type, enabled=False):
            return (self.s0 * self.a.exp()) * raw_depth.float()

    def renderer(self, native):
        def fixed(**kwargs):
            self.calls += 1
            return native(**{**kwargs, "depth": self.metric(kwargs["depth"]),
                             "camera_poses": self.c2w, "intrinsics": self.K})
        return fixed

    def attach_scale(self, optimizer):
        if self.a.requires_grad:
            # Keep the upstream clip over precisely its original LoRA parameter list.
            optimizer.add_param_group(dict(params=[self.a], lr=0.0003, weight_decay=0))

        def after(_optimizer, _args, _kwargs):
            self.trajectory.append(self.a.detach().clone())
            if self.a.requires_grad:
                if self.a.grad is None:
                    raise ValueError("Missing log-scale gradient")
                self.scalar_gradients.append(self.a.grad.detach().clone())
        optimizer.register_step_post_hook(after)


def prefix_digest(model):
    """Hash actual immutable weights on either side of engineering runs (outside timing)."""
    digest = hashlib.sha256()
    for kind in ("frame_blocks", "global_blocks"):
        blocks = getattr(model.aggregator, kind)
        for i in range(12):
            for name, p in blocks[i].named_parameters():
                if name.endswith((".lora_A", ".lora_B")):
                    raise ValueError("Unexpected prefix adapter")
                digest.update(f"{kind}.{i}.{name}:{p.dtype}:{tuple(p.shape)}".encode())
                raw = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                digest.update(memoryview(raw))
    return digest.hexdigest()


def visibility_observer(native, depth_fn, order_fn, rows):
    """Engineering only; mirror native ED visibility in target permutation order."""
    def raster(*args, **kwargs):
        outputs = native(*args, **kwargs)
        if kwargs.get("render_mode") == "ED":
            with torch.no_grad():
                order = order_fn()
                z = depth_fn().detach()[0, order]
                if z.ndim == 4:
                    z = z[..., 0]
                ed, alpha = outputs[0][..., 0].detach(), outputs[1][..., 0].detach()
                visible = ed <= z + z.mean() * 0.0001
                weight = alpha * visible
                undo = torch.argsort(order)
                rows.append(torch.stack(((weight > 0).float().mean((-2, -1)),
                                         weight.float().mean((-2, -1)),
                                         (z > 0).float().mean((-2, -1))))[:, undo])
        return outputs
    return raster
