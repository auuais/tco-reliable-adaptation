"""Measure scene distances on the same deterministic valid source pixels as the camera audit."""
from pathlib import Path

import audit_tco_reference_camera_consistency as audit
import numpy as np
from tco_final_ln_protocol import read,seal,sha


def summary(values):
    return dict(median_m=audit.quant(values,.5),p10_m=audit.quant(values,.1),p90_m=audit.quant(values,.9),n=len(values))


def ranges():
    evidence=read(audit.DEST)
    design=read(audit.POLICY)
    inv=read(audit.INVENTORY)["rooms"]
    rooms={}
    for room,record in evidence["rooms"].items():
        entry,=[r for r in inv if r["room"]==room]
        name=entry["slug"]+".npz"
        model,ref=audit.PACKETS/"model"/name,audit.PACKETS/"reference"/name
        if sha(model)!=record["model_packet_sha256"] or sha(ref)!=record["reference_packet_sha256"]:
            raise ValueError("Different camera packet or surface")
        with np.load(model,allow_pickle=False) as q,np.load(ref,allow_pickle=False) as p:
            e=q["extrs"];points,mask=p["pointclouds"],p["valid_mask"]
        h,w=mask.shape[1:]; depths=[]; distances=[]; frames=[]
        for a,(E,valid) in enumerate(zip(e,mask)):
            candidates=np.flatnonzero(valid)
            idx=np.random.default_rng(design["sampling_seed"]+a).choice(candidates,size=min(design["source_pixels_per_frame"],len(candidates)),replace=False)
            y,x=np.divmod(idx,w)
            # Invert the actual archived unprojection even for rounded Kinect rotations.
            camera=points[a,y,x].astype(np.float64)@np.linalg.inv(E[:,:3].astype(np.float64))+E[:,3]
            z=camera[:,2];distance=np.linalg.norm(camera,axis=1)
            depths.append(z);distances.append(distance)
            frames.append(dict(frame=record["frames"][a],depth=summary(z),euclidean_range=summary(distance)))
        totals=record["depth"]["pooled"]
        rooms[room]=dict(source_axial_depth=summary(np.concatenate(depths)),source_euclidean_range=summary(np.concatenate(distances)),
            per_view=frames,projected_source_trials=totals["sampled"],front_of_target=totals["in_front"],
            inside_target_image=totals["in_bounds"],inside_with_valid_target_depth=totals["n"],
            valid_target_fraction_of_all_source_trials=totals["n"]/totals["sampled"],
            valid_target_fraction_of_in_image_trials=totals["n"]/totals["in_bounds"] if totals["in_bounds"] else None)
    return dict(reference_camera_audit_sha256=sha(audit.DEST),registration_sha256=sha(audit.POLICY),script_sha256=sha(Path(__file__)),
        rooms=rooms,depth_units="metres",definition="7500 valid source pixels per room, 1500 per view. Axial depth is camera z. Euclidean range is distance from the optical centre. Each source pixel contributes to four other-view target trials for overlap, once to its scene depth distribution.")


if __name__=="__main__":
    data=ranges()
    seal(audit.DEST.with_name("ranges.json"),data)
    for room,row in data["rooms"].items():
        print(room,row["source_axial_depth"],row["source_euclidean_range"],row["valid_target_fraction_of_in_image_trials"])
