"""Import and score the two standard RTX 3090 Office timeout recoveries on isolated CPU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
from uuid import uuid4

from run_tco_frontier_portability import ALLOCATOR, KERNEL, WEIGHTS, WRAPPERS
from tco_final_ln_protocol import ROOT, IMAGE, read, seal, sha


NAMESPACE = "rtx3090_timeout"
DEVICE = "NVIDIA GeForce RTX 3090"
IDS = ("g_office__seq-02_117_Full10", "g_office__seq-02_1017_Full10")
LEDGER = ROOT / "manifests/tco_frontier_v1_stage1_gpu.json"
RESCUE = ROOT / "manifests/tco_frontier_completion_triggered_v1.json"
BASE = ROOT / "results/tco_frontier_v1"
PRIVATE = ROOT / "reports/tco_frontier_v1" / NAMESPACE
PUBLIC = BASE / NAMESPACE
CAP = 20480 * 2**20
ENDS = ("native","supplied")
ERRORS = ("accuracy_mm","completeness_mm")


def require(test, message):
    if not test:
        raise ValueError(message)


def jobs(ledger):
    selected = {j["id"]:j for j in ledger["jobs"] if j["id"] in IDS}
    require(set(selected) == set(IDS) and all(j["room"] == "office/seq-02" and j["dataset"] == "7scenes"
            and j["arm"] == "Full10" and j["steps"] == 10 for j in selected.values()), "Wrong original Office jobs")
    return selected


def retained_members(archive):
    allowed = {"terminal.json","start.json","complete.json","prediction.npz","readouts.npz","worker.log"}
    members = {}
    for m in archive:
        if m.isdir() and m.name in (".","./"):
            continue
        key = m.name.removeprefix("./")
        require(m.isfile() and key in allowed and key not in members, "Unexpected or duplicate archive member")
        members[key] = m
    return members


def receive_case(path, meta, job, transfer, extracted):
    require(meta["case"] == job["id"] and path.stat().st_size == meta["bytes"] and sha(path) == meta["archive_sha256"],
            "Returned archive hash or size differs")
    with tarfile.open(path, mode="r:*") as archive:
        members = retained_members(archive)
        def record(name):
            data = archive.extractfile(members[name]).read()
            return json.loads(data), hashlib.sha256(data).hexdigest()
        start, start_sha = record("start.json")
        terminal, terminal_sha = record("terminal.json")
        require(terminal == meta["terminal"] and start["id"] == terminal["id"] == job["id"]
            and start["cases_sha256"] == transfer["cases_sha256"] and start["files_sha256"] == transfer["files_sha256"]
            and start["hardware_namespace"] == NAMESPACE and start["local_timeout_only"] is True
            and start["cap_mib"] == terminal["cap_mib"] == 20480 and 0 < start["timeout_seconds"] <= 600
            and start["timeout_seconds"] == terminal["timeout_seconds"]
            and math.isfinite(terminal["elapsed_wall_seconds"]) and terminal["elapsed_wall_seconds"] > 0,
            "Cloud attempt is outside its signed packet, watchdog, device namespace or primary cap")
        status = terminal["status"]
        row = dict(id=job["id"], room=job["room"], seed=job["seed"], status=status, archive_sha256=meta["archive_sha256"],
                   start_sha256=start_sha, terminal_sha256=terminal_sha, watchdog_seconds=start["timeout_seconds"],
                   occupied_wall_seconds=terminal["elapsed_wall_seconds"])
        if status != "completed":
            require(status in ("timeout","failed") and terminal["complete_sha256"] is None, "Invalid failed attempt")
            return row
        rec, receipt_sha = record("complete.json")
        runtime = rec["runtime"]
        require(terminal["complete_sha256"] == receipt_sha and terminal["returncode"] == 0
            and all(rec.get(k) == v for k,v in job.items()) and runtime["gpu"] == DEVICE
            and runtime["gsplat_sha256"] == rec["compiled_renderer_sha256"] == KERNEL
            and rec["checkpoint_sha256"] == WEIGHTS and rec["gsplat_python_sha256"] == WRAPPERS
            and runtime["torch"] == "2.7.1+cu128" and runtime["cuda"] == "12.8" and runtime["allocator"] == ALLOCATOR
            and rec["hardware_namespace"] == NAMESPACE and rec["local_timeout_registration"] == transfer["cases_sha256"]
            and rec["cap_mib"] == 20480 and rec["cap_bytes"] == CAP and 23*2**30 < rec["cuda_device_total"] <= 25*2**30
            and abs(runtime["fraction"] * rec["cuda_device_total"] - CAP) <= 2048
            and rec["completed_adam_updates"] == 10 and rec["active_counts"] == [384]*10
            and rec["camera_head_calls"] == 12 and rec["rank"] == 4 and rec["alpha"] == 16
            and rec["lora_lr"] == .0003 and rec["rental_compute_usd"] is None
            and len(rec["view_permutations"]) == 10 and all(sorted(p) == list(range(5)) for p in rec["view_permutations"]),
            "Wrong cloud optimizer, renderer, cap, device or checkpoint")
        extracted.mkdir(parents=True,exist_ok=True)
        saved = {"complete.json":receipt_sha,"prediction.npz":rec["predictions_sha256"],"readouts.npz":rec["readouts_sha256"]}
        for name, expected in saved.items():
            # Use fixed file names only, with no archive-supplied paths or archive extraction.
            buf = archive.extractfile(members[name]).read()
            require(hashlib.sha256(buf).hexdigest() == expected, "Returned model bytes changed")
            dest = extracted/name
            if dest.exists():
                require(sha(dest) == expected, "Existing imported model bytes differ")
            else:
                with NamedTemporaryFile(dir=extracted,delete=False) as out:
                    staged=Path(out.name)
                    try:
                        out.write(buf)
                    except BaseException:
                        out.close()
                        staged.unlink(missing_ok=True)
                        raise
                try:
                    os.replace(staged,dest)
                finally:
                    staged.unlink(missing_ok=True)
        row.update(device=DEVICE, model_receipt_sha256=receipt_sha, predictions_sha256=rec["predictions_sha256"],
                   readouts_sha256=rec["readouts_sha256"])
    return row


def transfer_receipt(session):
    matches = [(p,read(p)) for p in PRIVATE.glob("*/transfer.json")]
    choices = [(p,v) for p,v in matches if v["archive_sha256"] == session["transfer_sha256"]]
    require(len(choices) == 1,"No unique local transport receipt corresponding to this rental")
    path, transfer = choices[0]
    require(transfer["cases"] == session["requested_case_ids"] and all(i in transfer["cases"] for i in IDS)
            and transfer["exact_model_sha256"] == WEIGHTS and transfer["renderer"] == KERNEL, "Changed model transport identity")
    with tarfile.open(path.parent/"model_only.tar.gz") as archive:
        for name in ("cases","files"):
            raw = archive.extractfile(name+".json").read()
            require(hashlib.sha256(raw).hexdigest() == transfer[name+"_sha256"],"Transport ledger differs")
            if name == "cases":
                reg=json.loads(raw)
    local=jobs(read(LEDGER))
    selected={r["job"]["id"]:r for r in reg["cases"] if r["job"]["id"] in IDS}
    require(sha(path.parent/"model_only.tar.gz")==transfer["archive_sha256"] and set(selected)==set(IDS)
            and all(row["job"] == local[i] and row["original_registry_sha256"] == sha(LEDGER)
                    and len(row["original_timeout_attempts"]) == 2
                    and all(a["deadline_seconds"] == 1200 for a in row["original_timeout_attempts"])
                    for i,row in selected.items()),"Cloud case identities differ from the original fixed 3080 study")
    return dict(transfer, transfer_receipt_sha256=sha(path)),local,selected


def import_session(tag, destination):
    from run_tco_two_track_a_local import committed
    from tco_frontier_score_snapshot import snapshot
    session_dir = PRIVATE/"sessions"/tag
    session_file = session_dir/"session.json"
    session = read(session_file)
    transfer, local, selected = transfer_receipt(session)
    anchor=BASE/"four_arm_pareto/comparison.json"
    published=BASE/"stage1_gpu/gpu_rows.json"
    committed(anchor)
    original,original_sha=snapshot(published,read(anchor)["sources"][published.relative_to(ROOT).as_posix()])
    fixed={r["id"]:r for r in original["rows"] if r["id"] in IDS}
    require(set(fixed)==set(IDS) and all(r["status"]=="timeout" and r["attempt"]==2
            and selected[i]["original_timeout_attempts"][-1]["terminal_sha256"]==r["terminal_sha256"]
            for i,r in fixed.items()),"Rental inputs do not correspond to published original timeout receipts")
    observed = {r["case"]:r for r in session["collected"]}
    require(len(observed) == len(session["collected"]) and set(observed) <= set(transfer["cases"]),
            "Unknown or duplicate returned case")
    cases=[]
    for i in IDS:
        if i in observed:
            require(read(session_dir/(i+".json"))==observed[i], "Separate case and session receipts differ")
            row=receive_case(session_dir/(i+".tar"),observed[i],local[i],transfer,session_dir/"imported"/i)
        else:
            row=dict(id=i,room=local[i]["room"],seed=local[i]["seed"],status="no_collected_terminal")
        row["original_timeout_attempts"]=selected[i]["original_timeout_attempts"]
        cases.append(row)
    seal(destination/"returned.json",dict(study=NAMESPACE,session_sha256=sha(session_file),cases=cases,
        transfer_receipt_sha256=transfer["transfer_receipt_sha256"], transfer_archive_sha256=transfer["archive_sha256"],
        original_registry_sha256=sha(LEDGER),original_fixed_score_release_sha256=original_sha,
        cases_sha256=transfer["cases_sha256"], files_sha256=transfer["files_sha256"]))


def score(sealed,packet_root,imported,ledger,dest):
    import numpy as np
    import torch
    from run_tco_frozen_prefix import signature
    from score_tco_fixed_camera import metric
    require(not torch.cuda.is_available(),"Scoring requires an isolated CPU")
    evidence = read(sealed)
    require(sha(ledger)==evidence["original_registry_sha256"],"Original registration changed")
    roster=jobs(read(ledger))
    rows=[]
    for case in evidence["cases"]:
        job=roster[case["id"]]
        row=dict(id=case["id"],room=job["room"],dataset=job["dataset"],seed=job["seed"],
                 arm=job["arm"],frames=job["frames"],input_sha256=job["input_sha256"],reference_sha256=job["reference_sha256"],
                 status=case["status"],readouts={})
        rows.append(row)
        if case["status"] != "completed":
            continue
        folder=imported/case["id"]
        rec=read(folder/"complete.json")
        for file,key in (("complete.json","model_receipt_sha256"),("prediction.npz","predictions_sha256"),
                         ("readouts.npz","readouts_sha256")):
            require(sha(folder/file)==case[key],"Imported model changed")
        row.update(model_receipt_sha256=case["model_receipt_sha256"], view_permutations=rec["view_permutations"],
                   cap_mib=rec["cap_mib"], device=rec["runtime"]["gpu"])
        model=packet_root/"model"/(job["slug"]+".npz")
        reference=packet_root/"reference"/model.name
        require(sha(model)==job["input_file_sha256"] and sha(reference)==job["reference_file_sha256"], "Prepared packet changed")
        with np.load(model,allow_pickle=False) as packet, np.load(reference,allow_pickle=False) as truth:
            images,surface,mask=packet["images"],truth["pointclouds"],truth["valid_mask"]
            require(signature(dict(rgb=images,poses=packet["extrs"],intrinsics=packet["intrs"]))==job["input_sha256"]
                    and signature(dict(surface=surface,mask=mask))==job["reference_sha256"]
                    and mask.dtype==np.bool_ and mask.shape==surface.shape[:-1] and np.isfinite(surface[mask]).all()
                    and mask.reshape(5,-1).any(axis=1).all() and images.shape==(5,3,*job["raster"]), "Decoded scoring support changed")
        with np.load(folder/"prediction.npz",allow_pickle=False) as primary,np.load(folder/"readouts.npz",allow_pickle=False) as output:
            require(signature(dict(primary))==rec["output_sha256"] and signature(dict(output))==rec["readouts_array_sha256"]
                    and np.array_equal(primary["canonical"],output["canonical_native"]),"Decoded predictions changed")
            for end in ENDS:
                result=metric(output["canonical_"+end],images,surface,mask,job["seed"])
                del result["scoring_seconds"]
                prefix="supplied_" if end=="supplied" else ""
                live,reserved,seconds=(rec[prefix+k] for k in ("peak_allocated","peak_reserved","scene_seconds"))
                require(0<live<=CAP and live<=reserved and math.isfinite(seconds) and seconds>0,"Invalid within-device resources")
                row["readouts"][end]=dict(result,scene_seconds=seconds,peak_allocated_bytes=live,peak_reserved_bytes=reserved)
    seal(dest,dict(study=NAMESPACE,returned_sha256=sha(sealed),rows=rows,scorer_sha256=sha(Path(__file__)),
        upstream_metric_sha256=sha(ROOT/"scripts/score_tco_fixed_camera.py"),upstream_evaluate_sha256=sha(ROOT/"scripts/run_experiment.py"),
        scope="Ordinary 3090 geometry and within-device measurements at 20 GiB. Each original 3080 case remains a timeout."))


def launch(tag, destination):
    from run_profiled_d0_local import DOCKER
    from run_profiled_d1_local import host_lock
    from run_tco_final_ln_local import docker_base,mount
    from tco_frontier_depth_storage_clean import quiescent
    from tco_frontier_stage1_gpu import PACKETS
    name="tco-office3090-cpu-"+uuid4().hex[:12]
    data=PRIVATE/"sessions"/tag/"imported"
    data.mkdir(parents=True,exist_ok=True)
    cmd=docker_base(name)
    cmd[cmd.index("create")]="run"
    cmd.insert(cmd.index("run")+1,"--rm")
    cmd[cmd.index("--label")+1]="tco.study=office3090_cpu"
    cmd+=mount(data,"/imported")+mount(PACKETS,"/prepared")+mount(LEDGER,"/registry.json")+mount(destination,"/scores",True)
    with host_lock():
        quiescent()
        try:
            subprocess.run(cmd+[IMAGE,"python","-B","scripts/score_tco_frontier_3090_office.py","inside"],check=True,timeout=1800)
        finally:
            subprocess.run(DOCKER+["rm","-f",name],timeout=30,capture_output=True)


def paired_surfaces(remote, roster, local_rows):
    local={j["seed"]:j for j in roster["jobs"] if j["id"].startswith("long_office__seq-02_") and j["arm"]=="Full10"}
    require(set(local)=={117,1017},"Malformed two-seed long-deadline control registry")
    paired=[]
    for r in remote:
        j=local[r["seed"]]
        require(r["id"] in IDS and all(j[k]==r[k] for k in ("room","dataset","arm","seed","frames","input_sha256","reference_sha256")),
                "Matched local recovery packet differs")
        observations=[a for a in local_rows if a["id"]==j["id"] and a["readout"] in ENDS]
        row=dict(seed=r["seed"],remote_id=r["id"],local_id=j["id"],remote_status=r["status"],
                 local_status="no_published_recovery" if not observations else observations[0]["status"],endpoint_residuals={})
        paired.append(row)
        if observations:
            require(all(a["status"]==row["local_status"] and all(a[k]==j[k] for k in
                    ("room","dataset","arm","seed","frames","input_sha256","reference_sha256","steps")) for a in observations),
                    "Local output and longer-deadline registry differ")
        if row["local_status"]!="completed" or row["remote_status"]!="completed":
            continue
        require(len(observations)==2 and {a["readout"] for a in observations}==set(ENDS),"Missing local surface readout")
        for a in observations:
            b=r["readouts"][a["readout"]]
            require(a["view_permutations"]==r["view_permutations"] and all(a[k]==b[k] for k in ("valid_points","emitted_points","protocol")),
                    "Cross-device renderer order, evaluation mask or protocol differs")
            require(all(math.isfinite(q[k]) and q[k]>0 for k in ERRORS for q in (a,b)),"Undefined surface distance")
            row["endpoint_residuals"][a["readout"]]=dict(
                local_model_receipt_sha256=a["model_receipt_sha256"],local_score_sha256=a["score_sha256"],
                remote_model_receipt_sha256=r["model_receipt_sha256"],
                **{f:dict(local_3080_mm=a[f],remote_3090_mm=b[f],remote_minus_local_mm=b[f]-a[f],
                          relative_change_percent=100*(b[f]/a[f]-1)) for f in ERRORS},
                peak_allocated_bytes=dict(local_3080=a["peak_allocated_bytes"],remote_3090=b["peak_allocated_bytes"],
                                          remote_minus_local=b["peak_allocated_bytes"]-a["peak_allocated_bytes"]))
    return paired


def compare(destination):
    from run_tco_two_track_a_local import committed
    surface=destination/"surface.json"
    committed(surface,RESCUE,Path(__file__))
    rows=BASE/"completion_sensitivity/gpu_rows.json"
    local_rows=[]
    digest=None
    if rows.is_file():
        committed(rows)
        source=read(rows)
        require(source["registration_sha256"]==sha(RESCUE) and source["rental_compute_usd"]==0,"Wrong local recovery score release")
        local_rows=source["rows"]
        digest=sha(rows)
    record=dict(study=NAMESPACE,surface_sha256=sha(surface),longer_local_registry_sha256=sha(RESCUE),
                local_recovery_scores_sha256=digest,comparisons=paired_surfaces(read(surface)["rows"],read(RESCUE),local_rows),
                limits="Same standard method, seed, support and readout across two GPUs and different allocator ceilings. Residuals measure reproducibility across those conditions. Both original 3080 fixed-deadline predictions remain missing. No cross-device speedup is estimated.")
    seal(destination/("comparison_"+(digest[:16] if digest else "awaiting_local_scores")+".json"),record)


def main():
    from run_tco_two_track_a_local import committed
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("import","score","compare","inside"))
    parser.add_argument("--session",help="The collector's 32-character lowercase hexadecimal session tag")
    args=parser.parse_args()
    if args.action=="inside":
        score(Path("/scores/returned.json"),Path("/prepared"),Path("/imported"),Path("/registry.json"),Path("/scores/surface.json"))
        return
    require(re.fullmatch(r"[0-9a-f]{32}",args.session or ""), "Expected the specific collector session tag")
    destination=PUBLIC/args.session
    committed(LEDGER,Path(__file__))
    if args.action=="import":
        from run_profiled_d1_local import host_lock
        from tco_frontier_depth_storage_clean import quiescent
        with host_lock():
            quiescent()
            import_session(args.session,destination)
    elif args.action=="score":
        committed(destination/"returned.json",ROOT/"scripts/score_tco_fixed_camera.py",ROOT/"scripts/run_experiment.py")
        launch(args.session,destination)
    else:
        compare(destination)


if __name__=="__main__":
    main()
