"""Replay a reference-free relative-depth correction on the registered forty-update cases."""
import argparse
import sys
from pathlib import Path

from audit_tco_frontier_forty_axial_depth import quiet_cpu

if __name__ == "__main__":
    quiet_cpu()

import numpy as np

from audit_tco_frontier_forty_axial_depth import reference_pixels
from audit_tco_frontier_scale_choice import INVENTORY
from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_stage1_gpu import PACKETS, PUBLIC

DESIGN = ROOT / "docs/TCO_FORTY_DEPTH_ANCHOR_OUTLIERS.md"
PRIVATE = ROOT / "reports/tco_frontier_v1/forty_step/cases"
ARCHIVE = PUBLIC / "forty_step"
DEST = ARCHIVE / "frozen_depth_anchor"
ERRORS = ("accuracy_mm", "completeness_mm")


def relative_factors(before, after):
    if before.shape != after.shape or before.shape[:2] != (1,5) or before.shape[-1] != 1:
        raise ValueError("Expected matched five-view axial depths")
    ratios = []
    for x, y in zip(before[0,:,4::8,4::8,0], after[0,:,4::8,4::8,0]):
        valid = np.isfinite(x) & np.isfinite(y) & (x>0) & (y>0)
        if not valid.any():
            raise ValueError("A view supplied no valid model-only depth pairs")
        ratios.append(np.median(np.log(x[valid].astype(float))-np.log(y[valid].astype(float))))
    return np.exp(np.asarray(ratios)-np.median(ratios))


def frozen_depth(inventory, room):
    rows = [r for r in inventory["rows"] if r["room"] == room["room"] and r["arm"] == "ZERO"
            and r["registry"].startswith("historical")]
    if len(rows) != 3 or any(r["input_sha256"] != room["input_sha256"] or r["frames"] != room["frames"]
                            or r["steps"] != 0 or r["status"] != "completed" for r in rows):
        raise ValueError("Frozen control is not matched to the registered stimuli")
    hashes = sorted({r["source_file_sha256"] for r in rows})
    depth = None
    for digest in hashes:
        path = PACKETS.parent/"sources"/(digest+".npz")
        if sha(path) != digest:
            raise ValueError("Frozen source archive changed")
        with np.load(path, allow_pickle=False) as f:
            value = f["depth"]
        if depth is not None and not np.array_equal(depth,value):
            raise ValueError("Frozen predictions differ by seed")
        depth = value
    return depth, hashes


def surface_errors(points, target, mask):
    import open3d as o3d
    sys.path.insert(0,str(ROOT/"third_party/TCO"))
    try:
        from evaluation.mv_recon.utils import umeyama
    finally:
        sys.path.pop(0)
    target_points = target[mask]
    scale, rotation, shift = umeyama(points[mask].T,target_points.T)
    aligned = scale*np.einsum("nhwj,ij->nhwi",points,rotation)+shift.T
    recon = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(aligned[mask]))
    gt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
    reg = o3d.pipelines.registration
    icp = reg.registration_icp(recon,gt,.1,np.eye(4),reg.TransformationEstimationPointToPoint())
    recon.transform(icp.transformation)
    return dict(accuracy_mm=1000*float(np.mean(recon.compute_point_cloud_distance(gt))),
                completeness_mm=1000*float(np.mean(gt.compute_point_cloud_distance(recon))))


def run(n, mode):
    release = ARCHIVE/f"pairs_{n:02d}.json"
    report = read(ARCHIVE/f"reports_{n:02d}.json")
    if sha(release) != report["gpu_rows_sha256"] or report["scored_pairs"] != n:
        raise ValueError("Unmatched model release")
    inventory = read(INVENTORY)
    packed = [r for r in read(release)["rows"] if r["arm"] == "PackedStorage40"
              and (r["readout"] == "supplied" or r["status"] != "completed")]
    if mode == "surface":
        packed = [r for r in packed if r["room"] in ("courtyard","electro")]
    rows = []
    for row in packed:
        result = {k:row[k] for k in ("id","dataset","room","arm","seed","status")}
        rows.append(result)
        if row["status"] != "completed":
            continue
        room, = [r for r in inventory["rooms"] if r["room"] == row["room"]]
        if (room["model_file_sha256"] != row["input_file_sha256"] or
                room["reference_file_sha256"] != row["reference_file_sha256"]):
            raise ValueError("Mismatched frozen and final input or reference")
        model, = (PRIVATE/row["id"]).glob("attempt*/model")
        receipt, prediction = model/"complete.json", model/"prediction.npz"
        record = read(receipt)
        if sha(receipt) != row["model_receipt_sha256"] or sha(prediction) != record["predictions_sha256"]:
            raise ValueError("Model output changed")
        frozen, hashes = frozen_depth(inventory,room)
        with np.load(prediction,allow_pickle=False) as f:
            depth = f["depth"]
        gains = relative_factors(frozen, depth)
        result.update(factors=gains.tolist(), frozen_source_sha256=hashes,
                      prediction_sha256=record["predictions_sha256"], model_receipt_sha256=sha(receipt))
        if mode == "axial":
            support = reference_pixels(room)
            dz, corrected = [], []
            for i,(y,x,truth,_) in enumerate(support):
                z = depth[0,i,y,x,0].astype(float)*record["final_predicted_scale"]["scale"]
                dz.append(float(np.abs(z-truth).mean()*1000))
                corrected.append(float(np.abs(z*gains[i]-truth).mean()*1000))
            result.update(original_mae_mm=float(np.mean(dz)), corrected_mae_mm=float(np.mean(corrected)),
                          original_per_view_mm=dz, corrected_per_view_mm=corrected)
        else:
            readouts = model/"readouts.npz"
            model_packet = PACKETS/"model"/(room["slug"]+".npz")
            ref_packet = PACKETS/"reference"/(room["slug"]+".npz")
            if sha(readouts) != row["readouts_sha256"] or sha(model_packet) != room["model_file_sha256"] or sha(ref_packet) != room["reference_file_sha256"]:
                raise ValueError("Changed readout or scoring support")
            with np.load(readouts,allow_pickle=False) as f:
                points = f["canonical_supplied"]
            with np.load(model_packet,allow_pickle=False) as f:
                p = f["extrs"].astype(np.float32)
            with np.load(ref_packet,allow_pickle=False) as f:
                target,mask = f["pointclouds"],f["valid_mask"]
            # cloud() emits X = (camera_point - t) R, so depth zero is -t R.
            centres = -np.einsum("vi,vij->vj",p[:,:3,3],p[:,:3,:3])[:,None,None,:]
            corrected = (centres + (points-centres)*gains[:,None,None,None]).astype(np.float32)
            base = surface_errors(points,target,mask)
            if any(abs(base[k]-row[k])>.02 for k in ERRORS) or int(mask.sum()) != row["valid_points"]:
                raise ValueError(f"Full-support unchanged surface failed 0.02 mm replication: {row['id']}, {base}")
            result.update(original=base, corrected=surface_errors(corrected,target,mask),
                          published_original={k:row[k] for k in ERRORS},valid_points=int(mask.sum()))
        print(result["room"], result["seed"], result.get("original_mae_mm",result.get("original")),
              result.get("corrected_mae_mm",result.get("corrected")), flush=True)
    seal(DEST/f"{mode}_{n:02d}.json",dict(mode=mode, rows=rows, milestone=n, release_sha256=sha(release),
         design_sha256=sha(DESIGN), replay_sha256=sha(Path(__file__)), inventory_sha256=sha(INVENTORY),
         rental_compute_usd=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("axial","surface"))
    parser.add_argument("--pairs",type=int,choices=range(1,16),required=True)
    args = parser.parse_args()
    if args.mode == "surface":
        from run_profiled_d1_local import host_lock
        with host_lock():
            run(args.pairs,args.mode)
    else:
        run(args.pairs,args.mode)
