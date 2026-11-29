"""Capture signed cotangents where the fixed-camera RGB loss meets the network."""
import json

import numpy as np
import torch
from tco_final_ln_protocol import sha


FIELDS = ("depth", "depth_conf", "a")


def tensor_array(value):
    return value.detach().float().cpu().numpy().copy()


class RendererVjp:
    def __init__(self, job, path=None):
        self.mode = job["gradient_fixture_mode"]
        if (self.mode not in ("capture", "replay") or (path is not None) != (self.mode == "replay")
                or job["arm"] != "Fixed10" or job["steps"] != 2 or job["profile"] != "engineering"):
            raise ValueError("Renderer VJPs are restricted to the signed two-update Fixed10 qualification")
        self.meta = {key:job[key] for key in ("room", "frames", "seed", "steps", "input_file_sha256", "input_sha256")}
        self.expected = {f"grad/{s}/{key}" for s in (1, 2) for key in FIELDS}
        self.grad = {}
        self.boundaries = {}
        self.digest = None
        if self.mode == "replay":
            self.digest = sha(path)
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != self.expected | {"metadata"} or json.loads(saved["metadata"].tobytes()) != self.meta:
                    raise ValueError("Replay camera scene, window, seed or gradient inventory differs")
                self.grad = {key:saved[key] for key in self.expected}
            self.validate()

    def validate(self):
        if set(self.grad) != self.expected:
            raise ValueError("Missing signed renderer cotangent")
        for key, array in self.grad.items():
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Invalid signed renderer cotangent " + key)

    def observe(self, step, predictions, a):
        raw = {"depth":predictions["depth"], "depth_conf":predictions["depth_conf"], "a":a}
        for key, tensor in raw.items():
            self.boundaries[f"value/{step}/{key}"] = tensor_array(tensor)
            if not tensor.requires_grad:
                raise ValueError("Registered renderer boundary has no gradient: " + key)
            # a is one shared leaf across steps, so its two gradients are read
            # from the optimizer audit, without installing overlapping hooks.
            if self.mode == "capture" and key != "a":
                target = f"grad/{step}/{key}"

                def capture(gradient, name=target):
                    self.grad[name] = tensor_array(gradient)

                tensor.register_hook(capture)
        for key in ("pose_enc", "extrinsics", "intrinsics"):
            if key in predictions:
                self.boundaries[f"value/{step}/{key}"] = tensor_array(predictions[key])
        return raw

    def surrogate(self, step, value, raw):
        # The linear form is zero in the forward pass and has exactly the recorded
        # VJP at raw depth, confidence and log-scale. No renderer backward runs.
        result = value.detach()
        for key in FIELDS:
            tensor = raw[key]
            array = self.grad[f"grad/{step}/{key}"]
            if tuple(tensor.shape) != array.shape:
                raise ValueError("Renderer replay shape differs at " + key)
            cotangent = torch.from_numpy(array).to(tensor.device)
            fp32 = tensor.float()
            result = result + ((fp32 - fp32.detach()) * cotangent).sum()
        return result

    def finish(self, out, scalar_gradients):
        if len(scalar_gradients) != 2:
            raise ValueError("Missing scalar updates at renderer boundary")
        if self.mode == "capture":
            for step, value in enumerate(scalar_gradients, 1):
                self.grad[f"grad/{step}/a"] = tensor_array(value)
            self.validate()
            path = out/"renderer_signed_gradients.npz"
            encoded = np.frombuffer(json.dumps(self.meta, sort_keys=True).encode(), dtype=np.uint8)
            np.savez_compressed(path, metadata=encoded, **self.grad)
            self.digest = sha(path)
        else:
            for step, actual in enumerate(scalar_gradients, 1):
                if not np.array_equal(tensor_array(actual), self.grad[f"grad/{step}/a"]):
                    raise ValueError("Applied scalar cotangent differs from captured fixture")
        boundary_file = out/"renderer_boundary.npz"
        if not all(np.isfinite(v).all() for v in self.boundaries.values()):
            raise ValueError("Nonfinite pre-render prediction")
        np.savez_compressed(boundary_file, **self.boundaries)
        return dict(renderer_signed_gradients_sha256=self.digest,
                    renderer_boundary_sha256=sha(boundary_file))
