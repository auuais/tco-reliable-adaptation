"""Explain the exposed pilot's ray-check exclusions using the inverse of its emitted point-map transform.

The producer unprojects row vectors as X=(x-t)R; its exact inverse is x=X inv(R)+t.
The usual x=X R.T+t assumes an exactly orthogonal R. Reapply the original diagnostic
to all 15 exposed cases with the exact inverse, keeping its original pixel thresholds.
Verify recovered predicted z independently against saved network depth times the
recorded model-only scale at EVERY scored pixel (maximum tolerance 0.1 mm).
This separate implementation check does not alter the primary aligned surface
endpoints, the original depth audit, nomination or the fresh protocol.
"""
import numpy as np

from audit_tco_frontier_metric_depth import PACKETS, PRIVATE, PUBLIC, metric, pairs
from tco_final_ln_protocol import read, seal, sha


def exact_pose(pose):
    result = pose.astype(np.float64).copy()
    rotation = result[:, :3, :3]
    rotation[:] = np.linalg.inv(rotation).transpose(0, 2, 1)
    return result


def main():
    primary = PUBLIC / "metric_depth/pilot.json"
    families = {"Full10": "stage1_gpu", "PackedDirect10": "projection", "PackedStorage10": "depth_storage"}
    rows = []
    for old in read(primary)["rows"]:
        directory = PRIVATE / families[old["arm"]] / "cases" / old["id"]
        folder = sorted(directory.glob("attempt[0-9][0-9]"))[-1]
        job = read(folder / "job.json")
        root = folder / "model"
        receipt = read(root / "complete.json")
        stem = job["slug"] + ".npz"
        model = PACKETS / "model" / stem
        truth = PACKETS / "reference" / stem
        if (sha(root / "complete.json") != old["receipt_sha256"] or sha(root / "readouts.npz") != old["readouts_sha256"]
                or sha(root / "prediction.npz") != receipt["predictions_sha256"] or sha(model) != old["input_sha256"]
                or sha(truth) != old["reference_sha256"]):
            raise ValueError("Depth or camera inputs changed")
        with (np.load(model, allow_pickle=False) as m, np.load(truth, allow_pickle=False) as t,
              np.load(root / "readouts.npz", allow_pickle=False) as maps, np.load(root / "prediction.npz", allow_pickle=False) as original):
            pose, mask = m["extrs"], t["valid_mask"]
            exact = exact_pose(pose)
            points = maps["canonical_supplied"]
            scale = receipt["final_predicted_scale"]["scale"]
            saved = original["depth"][0, :, :, :, 0] * np.float32(scale)
            disagreement = []
            for i in range(5):
                z = points[i][mask[i]].astype(np.float64) @ exact[i, 2, :3] + exact[i, 2, 3]
                disagreement.append(float(np.max(np.abs(z - saved[i][mask[i]]))) * 1000)
            result = metric(points, t["pointclouds"], mask, exact, m["intrs"])
            if max(disagreement) > .1:
                result.update(valid=False, reason="Reconstructed depth differs from saved network output by over 0.1 mm")
            orthogonality = [float(np.linalg.norm(r @ r.T - np.eye(3))) for r in pose[:, :3, :3].astype(float)]
        keys = ("id", "arm", "dataset", "room", "seed", "input_sha256", "reference_sha256", "receipt_sha256", "readouts_sha256")
        rows.append(dict(**{k: old[k] for k in keys}, saved_depth_roundtrip_max_mm=disagreement,
                         rotation_orthogonality_frobenius=orthogonality, **result))
    comparisons = {arm: pairs(rows, arm) for arm in ("PackedDirect10", "PackedStorage10")}
    seal(PUBLIC / "metric_depth/roundtrip.json", dict(original_audit_sha256=sha(primary), worker_sha256=sha(__file__),
         upstream_projection="TCO 65387333877723cf99086f7f29089379dd50c59a utils/geometry.py unproject_depth_to_world_points_torch",
         rows=rows, comparisons=comparisons, rental_compute_usd=0))
    for arm, comp in comparisons.items():
        print(arm, comp["equal_room_ratios"])


if __name__ == "__main__":
    main()
