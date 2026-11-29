"""Synthetic checks of the rented Office return and matched surface comparison."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import score_tco_frontier_3090_office as office


def original(seed):
    return dict(id=f"g_office__seq-02_{seed}_Full10",room="office/seq-02",dataset="7scenes",seed=seed,arm="Full10",
        frames=[1,2,3,4,5],steps=10,input_sha256="input",reference_sha256="reference")


def archive(path,job,change=None):
    def digest(data):
        return hashlib.sha256(data).hexdigest()
    def encoded(obj):
        return json.dumps(obj).encode()
    raw={"prediction.npz":b"signed synthetic primary bytes","readouts.npz":b"signed synthetic diagnostic bytes"}
    model=dict(job,hardware_namespace=office.NAMESPACE,cap_mib=20480,cap_bytes=office.CAP,cuda_device_total=24*2**30,
               runtime=dict(gpu=office.DEVICE,torch="2.7.1+cu128",cuda="12.8",allocator=office.ALLOCATOR,
                            fraction=20/24,gsplat_sha256=office.KERNEL),
               compiled_renderer_sha256=office.KERNEL,checkpoint_sha256=office.WEIGHTS,
               gsplat_python_sha256=office.WRAPPERS,local_timeout_registration="test-cases",rental_compute_usd=None,
               rank=4,alpha=16,lora_lr=.0003,active_counts=[384]*10,completed_adam_updates=10,
               camera_head_calls=12,view_permutations=[list(range(5))]*10,predictions_sha256=digest(raw["prediction.npz"]),
               readouts_sha256=digest(raw["readouts.npz"]))
    if change:
        change(raw,model)
    raw["complete.json"]=encoded(model)
    start=dict(id=job["id"],cap_mib=20480,cases_sha256="test-cases",files_sha256="test-files",
               hardware_namespace=office.NAMESPACE,local_timeout_only=True,timeout_seconds=300)
    terminal=dict(id=job["id"],cap_mib=20480,status="completed",returncode=0,elapsed_wall_seconds=13.,
                  timeout_seconds=300,complete_sha256=digest(raw["complete.json"]))
    raw.update({"start.json":encoded(start),"terminal.json":encoded(terminal),"worker.log":b""})
    with tarfile.open(path,"w") as bundle:
        for n,buf in raw.items():
            member=tarfile.TarInfo("./"+n)
            member.size=len(buf)
            bundle.addfile(member,io.BytesIO(buf))
    return dict(case=job["id"],terminal=terminal,archive_sha256=office.sha(path),bytes=path.stat().st_size)


class TestOfficeRecovery(unittest.TestCase):
    def test_signed_import_and_rejections(self):
        job=original(117)
        transfer=dict(cases_sha256="test-cases",files_sha256="test-files")
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            p=out/"sample.tar"
            meta=archive(p,job)
            row=office.receive_case(p,meta,job,transfer,out/"imported")
            self.assertEqual(row["status"],"completed")
            self.assertNotIn("worker.log",[n.name for n in (out/"imported").iterdir()])
            for change in (lambda raw,model: raw.update({"prediction.npz":b"changed"}),
                           lambda raw,model: model.update(cap_bytes=8960*2**20),
                           lambda raw,model: raw.update({"../other":b"reject"})):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    office.receive_case(p,archive(p,job,change),job,transfer,out/"second")

    def test_only_same_seed_and_nonmissing_geometry_gets_residuals(self):
        registered=[dict(original(s),id=f"long_office__seq-02_{s}_Full10") for s in (117,1017)]
        readings=dict(accuracy_mm=2.,completeness_mm=4.,peak_allocated_bytes=10,valid_points=75,emitted_points=100,protocol="synthetic")
        cloud=dict(original(117),status="completed",model_receipt_sha256="remote",view_permutations=[list(range(5))]*10,
                   readouts={e:deepcopy(readings) for e in office.ENDS})
        records=[cloud,dict(original(1017),status="no_collected_terminal",readouts={})]
        local=[dict(registered[0],**{**readings,"accuracy_mm":1.,"peak_allocated_bytes":6},readout=e,
                    model_receipt_sha256="local",score_sha256="geom",status="completed",view_permutations=cloud["view_permutations"]) for e in office.ENDS]
        results=office.paired_surfaces(records,{"jobs":registered},local)
        delta=results[0]["endpoint_residuals"]["supplied"]
        self.assertEqual(delta["accuracy_mm"]["relative_change_percent"],100.)
        self.assertEqual(delta["peak_allocated_bytes"]["remote_minus_local"],4)
        self.assertNotIn("speedup",str(results))
        self.assertFalse(results[1]["endpoint_residuals"])
        local[0]["valid_points"]+=1
        with self.assertRaises(ValueError):
            office.paired_surfaces(records,{"jobs":registered},local)


if __name__=="__main__":
    unittest.main()
