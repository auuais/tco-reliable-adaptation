"""Independently match signed fresh packet geometry to native sources. Runs on CPU."""
import argparse
import io
import zipfile

import cv2
import numpy as np
from PIL import Image

from lock_tco_final_ln_replication import discover, number
from prepare_tco_frontier_fresh import PREP, PUB, READY, SOURCE, WINDOWS, read, seal, sha
from prepare_tco_frontier_hypersim import BRIDGE, CACHE, POLICY, hdf, metadata, roster


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def audit_arkit():
    rows = {r["visit"]:r for r in read(READY)["rooms"]}
    registered = read(WINDOWS)
    _, metadata_rows, laser, _, _ = discover()
    clusters = {number(row["visit_id"]):row["laser_scanner_point_clouds_id"] for row in laser}
    official = {number(row["video_id"]):row for row in metadata_rows}
    records = []
    for w in registered["windows"]:
        row = rows[w["visit"]]
        stem = row["slug"]+".npz"
        directory = SOURCE/str(w["video"])
        poses = {int(round(float(x[0])*1000)):x[1:] for x in np.loadtxt(directory/"lowres_wide.traj")}
        detailed = read(PUB/f'fresh_arkit_{w["visit"]}.json')["scene"]
        validated, fractions = [], []
        with (np.load(PREP/"model"/stem) as model, np.load(PREP/"reference"/stem) as ref,
              zipfile.ZipFile(directory/"lowres_depth.zip") as depths,
              zipfile.ZipFile(directory/"lowres_wide_intrinsics.zip") as calib):
            for f, t in enumerate(w["frames"]):
                depth_file = w["members"]["lowres_depth.zip"][f]
                with Image.open(io.BytesIO(depths.read(depth_file))) as d:
                    mm = np.array(d)
                params = np.loadtxt(io.BytesIO(calib.read(w["members"]["lowres_wide_intrinsics.zip"][f])))
                width,height,fx,fy,cx,cy = params
                check(mm.shape==(int(height),int(width)), "Native RGB/LiDAR calibration size")
                out_h,out_w = row["raster"]
                sx,sy = out_w/width,out_h/height
                K = np.array([[fx*sx,0,(cx+.5)*sx-.5],[0,fy*sy,(cy+.5)*sy-.5],[0,0,1.]])
                check(np.allclose(K,model["intrs"][f],rtol=0,atol=4e-5),"Resized RGB calibration mismatch")
                matched = min(poses,key=lambda v:(abs(v-t),v))
                check(abs(matched-t)<5,"Pose outside synchronized timestamp rule")
                rotvec,translation = poses[matched][:3],poses[matched][3:]
                rotation = cv2.Rodrigues(rotvec)[0]
                check(np.allclose(np.column_stack((rotation,translation)),model["extrs"][f],rtol=0,atol=1e-5),"Independent W2C mismatch")
                yy,xx = np.nonzero((mm>=200)&(mm<=10000))
                x = np.rint((xx+.5)*sx-.5).astype(int)
                y = np.rint((yy+.5)*sy-.5).astype(int)
                mask = ref["valid_mask"][f]
                check(int(mask.sum())==len(xx) and mask[y,x].all(),"Projected sensor support mismatch")
                z = .001 * mm[yy,xx]
                cam = np.column_stack((z*(xx-cx)/fx,z*(yy-cy)/fy,z))
                expected = (cam-translation) @ rotation
                difference = np.linalg.norm(expected-ref["pointclouds"][f,y,x],axis=1)
                check(difference.max()<1e-5,"Mobile source geometry disagrees with packed points")
                validated.append(dict(timestamp_ms=t,valid_pixels=len(z),max_native_world_delta_m=float(difference.max())))
                fractions.append(float(mask.mean()))
        desc = official[w["video"]]
        records.append(dict(room=row["room"],visit=row["visit"],site_group=row["site_group"],baseline_m=w["baseline_m"],
              publisher_static_laser_flag=desc["has_laser_scanner_point_clouds"],mapped_laser_scan=clusters.get(row["visit"]),
              adjacent_overlap_at_50mm=detailed["adjacent_native_overlap_at_50mm"],all_frames=validated,
              min_valid_fraction=min(fractions)))
    seal(PUB/"fresh_arkit_geometry_audit.json",dict(roster_sha256=sha(WINDOWS),packets_sha256=sha(READY),
         identity_basis="Six different published visits; shared published site and laser-scan IDs were excluded. Apple metadata supplies no building or property identifier for these visits, and physical building independence is unknown.",
         benchmark="Synchronized mobile LiDAR depth. These visits lack reported stationary laser scans. Pixel-support and projection checks verify transport and camera conventions, not external sensor accuracy.",
         origin="Baruch et al., ARKitScenes (2021), https://github.com/apple-aiml-research/ARKitScenes",
         terms="https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/LICENSE",
         room_count=len(records),rooms=records,model_scores_opened=False,rental_compute_usd=0))


def audit_hypersim():
    ready = PUB/"fresh_hypersim_packets.json"
    rows = {v["publisher_scene"]:v for v in read(ready)["rooms"]}
    cameras = metadata(read(POLICY),CACHE/"metadata")[0]
    records = []
    for r in read(roster("test"))["scenes"]:
        scene, track = r["scene"], r["trajectory"]
        row = rows[scene]
        c = cameras[scene]
        source = CACHE/"members"/scene/"_detail"/track
        ids = hdf((source/"camera_keyframe_frame_indices.hdf5").read_bytes()).tolist()
        centers = hdf((source/"camera_keyframe_positions.hdf5").read_bytes())*r["asset_to_m"]
        rotations = hdf((source/"camera_keyframe_orientations.hdf5").read_bytes())
        projection = np.array([[float(c[f"M_proj_{i}{j}"]) for j in range(4)] for i in range(4)])
        inverse = np.linalg.inv(projection)
        width,height = [int(float(c["settings_output_img_"+dim])) for dim in ("width","height")]
        stem = row["slug"]+".npz"
        counts = []
        with np.load(PREP/"model"/stem) as m, np.load(PREP/"reference"/stem) as g:
            for f, uid in enumerate(r["frames"]):
                idx = ids.index(uid)
                origin, axes = centers[idx], rotations[idx]
                extr = m["extrs"][f].astype(float)
                kg = m["intrs"][f].astype(float)
                check(np.linalg.norm(-extr[:,:3].T@extr[:,3]-origin)<1e-4,"Camera centre mismatch")
                mask = g["valid_mask"][f]
                yy,xx = np.nonzero(mask)
                # Take a regular sample of scoreable output points. Avoid the
                # native half-pixel ties at which float32 packed K can change rounding.
                ix = np.linspace(0,len(xx)-1,min(len(xx),1024),dtype=int)
                xy1 = np.column_stack((xx[ix],yy[ix],np.ones(len(ix))))
                ray_gl = xy1 @ np.linalg.inv(kg).T * [1.,-1.,-1.]
                clip = np.column_stack((ray_gl,np.ones(len(ix)))) @ projection.T
                uv = clip[:,:2]/clip[:,3:]
                native = np.column_stack(((uv[:,0]+1)*width/2-.5,(1-uv[:,1])*height/2-.5))
                stable = (np.abs((native % 1)-.5)>.001).all(axis=1)
                check(stable.sum()>=128,"Too few independent reference probes")
                u,v = np.floor(native[stable]+.5).astype(int).T
                src = r["members"][str(uid)]["range"]
                ranges = hdf((CACHE/"members"/src).read_bytes())[v,u].astype(float)
                ndc = np.column_stack((2*(u+.5)/width-1,1-2*(v+.5)/height,np.zeros(len(u)),np.ones(len(u))))
                ray = ndc @ inverse.T
                xyz = ray[:,:3]/ray[:,3:]
                xyz /= np.linalg.norm(xyz,axis=1,keepdims=True)
                expected = (xyz*ranges[:,None]) @ axes.T+origin
                actual = g["pointclouds"][f,yy[ix[stable]],xx[ix[stable]]]
                delta = np.linalg.norm(expected-actual,axis=1)
                check(np.all(np.isfinite(delta)) and delta.max()<1e-4,"Independent clip-inverse geometry mismatch")
                counts.append(dict(frame=uid,valid_mask_points=len(yy),independent_native_positions=len(u),
                                   max_native_world_delta_m=float(delta.max())))
        records.append(dict(room=row["room"],publisher_scene=scene,publisher_prefix_group=r["group"],frames=counts))
    seal(PUB/"fresh_hypersim_geometry_audit.json",dict(input_roster_sha256=sha(ready),bridge_sha256=sha(BRIDGE),
         identity_basis="Six separate released synthetic scenes in six distinct ai_NNN publisher prefix groups, disjoint from the training bridge. These are virtual environments.",
         origin="Roberts et al., Hypersim (ICCV 2021), https://github.com/apple-aiml-research/ml-hypersim",
         dataset_license="Creative Commons Attribution-ShareAlike 3.0 Unported",
         room_count=len(records),rooms=records,model_scores_opened=False,rental_compute_usd=0))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=("arkit","hypersim"))
    args = p.parse_args()
    (audit_arkit if args.dataset=="arkit" else audit_hypersim)()
