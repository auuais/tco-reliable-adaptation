"""Observe native 7-Scenes loss, reconstruction and adapter tensors without drawing RNG."""
import hashlib
from itertools import combinations

import numpy as np
import torch


VIEW_OUTPUTS = ("pose_enc", "extrinsics", "intrinsics", "camera_poses", "depth", "depth_conf")


def cpu_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()


def fingerprint(tensor):
    if tensor is None:
        return None
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=hashlib.sha256(cpu_bytes(tensor)).hexdigest())


def factors_sha256(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        if tensor is None:
            raise ValueError("Missing adapter tensor in the native Adam trace")
        digest.update(cpu_bytes(tensor))
    return digest.hexdigest()


def copy_native_views(output, phase, snapshots):
    for key in VIEW_OUTPUTS:
        snapshots[f"{phase}_{key}"] = output[key].detach().cpu().to(torch.float32).numpy()


def capture_loss(result, predictions, step):
    loss, terms = result
    return dict(step=step + 1, total=float(loss.detach()),
                losses={key: float(value) for key, value in terms.items()},
                output_fingerprints={key: fingerprint(predictions[key])
                                     for key in ("depth", "camera_poses", "intrinsics")})


def differences(first, second):
    first = first.astype(np.float64).ravel()
    second = second.astype(np.float64).ravel()
    delta = second - first
    first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
    active = (first != 0) & (second != 0)
    opposite = active & (np.signbit(first) != np.signbit(second))
    return dict(relative_l2=float(np.linalg.norm(delta) / first_norm) if first_norm else None,
                cosine=float(np.dot(first, second) / (first_norm * second_norm)) if first_norm and second_norm else None,
                mean_signed_delta=float(delta.mean()),
                fraction_opposite=float(opposite.mean()), jointly_nonzero=int(active.sum()),
                fraction_unchanged=float((delta == 0).mean()),
                l2_first=float(first_norm), l2_second=float(second_norm))


def replay_gradients(loss, tensors):
    repeats = [torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True) for _ in range(3)]
    result = []
    for gradients in zip(*repeats):
        hashes = [fingerprint(gradient) for gradient in gradients]
        arrays = [gradient.detach().cpu().to(torch.float32).numpy() if gradient is not None else None
                  for gradient in gradients]
        result.append(dict(gradients=hashes, comparisons=[dict(
            first=i, second=j, **differences(arrays[i], arrays[j])) for i, j in combinations(range(3), 2)
            if arrays[i] is not None and arrays[j] is not None]))
    return result


def first_step_replay(rendered, native_loss, loss_kwargs, permutation):
    """Backpropagate through the exact first render graph three times before native Adam."""
    cuda_rng = torch.cuda.get_rng_state()
    cpu_rng = torch.get_rng_state()
    render_loss, render_inputs = rendered
    keys = ("depth", "camera_poses", "intrinsics")
    tensors = [render_inputs[key] for key in keys]
    if not all(tensor.requires_grad for tensor in tensors):
        raise ValueError("Expected differentiable first-step render operands")
    control_loss, _ = native_loss(**dict(loss_kwargs, lambda_mv_consistency=0, lambda_depth=0,
                                         lambda_redundancy=0))
    control_tensors = [loss_kwargs["predictions"][key] for key in keys[1:]]
    render_gradients = replay_gradients(render_loss, tensors)
    control_gradients = replay_gradients(control_loss, control_tensors)
    if not torch.equal(cuda_rng, torch.cuda.get_rng_state()) or not torch.equal(cpu_rng, torch.get_rng_state()):
        raise ValueError("Gradient replay changed native RNG")
    return dict(method="three VJPs per branch on the same retained native step-one graph",
                permutation=permutation.cpu().tolist(),
                source_view=int(permutation[0]),
                render_input_hashes={key: fingerprint(render_inputs[key])
                                     for key in (*keys, "depth_conf", "rgb_images")},
                camera_prior_hashes={key: fingerprint(loss_kwargs[key]) for key in ("gt_extrinsics", "gt_intrinsics")},
                native_render_loss=float(render_loss.detach()), camera_only_loss=float(control_loss.detach()),
                render_gradients=dict(zip(keys, render_gradients)),
                camera_only_gradients=dict(zip(keys[1:], control_gradients)))
