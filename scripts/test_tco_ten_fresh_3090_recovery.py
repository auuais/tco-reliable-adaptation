import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import score_tco_ten_fresh_rtx3090_recovery as recovery


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class RecoveryTest(unittest.TestCase):
    def model_receipt(self, gpu, total=24 * 2**30):
        case = dict(steps=10, arm="Full10", id="synthetic")
        transfer = dict(cases_sha256="synthetic cases")
        cap = recovery.CAP_MIB * 2**20
        model = dict(case, hardware_namespace=gpu.namespace, cuda_device_total=total, cap_bytes=cap,
                     cap_mib=recovery.CAP_MIB, local_timeout_registration=transfer["cases_sha256"],
                     rental_compute_usd=None, compiled_renderer_sha256=recovery.KERNEL,
                     gsplat_python_sha256=recovery.WRAPPERS, checkpoint_sha256=recovery.WEIGHTS,
                     completed_adam_updates=10, active_counts=[384]*10, losses=[1.0]*10,
                     adam_state_counts={"prefix_10":192,"suffix_10":192}, camera_head_calls=12,
                     provided_renderer_calls=0, diagnostic_camera_calls=0, rank=4, alpha=16, lora_lr=.0003,
                     view_permutations=[list(range(5))]*10, initial_scale={"scale":1.}, final_predicted_scale={"scale":1.},
                     runtime=dict(gpu=gpu.device, compute_capability=list(gpu.compute_capability),
                                  fraction=cap/total, torch="2.7.1+cu128", cuda="12.8",
                                  allocator=recovery.ALLOCATOR, gsplat_sha256=recovery.KERNEL))
        return model, case, transfer

    def archive(self, root, status="completed", occupied=204.0, corrupt=False, gpu=recovery.RTX3090):
        job = {"id": "synthetic"}
        transfer = {"cases_sha256": "cases", "files_sha256": "files"}
        limits = dict(id=job["id"], cap_mib=20480, timeout_seconds=200, hard_deadline_seconds=210)
        start = dict(limits, hardware_namespace=gpu.namespace, local_timeout_only=True, **transfer)
        prediction, readouts = b"prediction", b"readouts"
        model = dict(predictions_sha256=digest(prediction), readouts_sha256=digest(readouts))
        model_bytes = json.dumps(model).encode()
        end = dict(limits, status=status, returncode=0 if status == "completed" else None,
                   occupied_seconds=occupied, overrun_seconds=max(0, occupied - 210), elapsed_wall_seconds=190,
                   complete_sha256=digest(model_bytes) if status == "completed" else None)
        members = {"start.json": json.dumps(start).encode(), "terminal.json": json.dumps(end).encode(),
                   "complete.json": model_bytes, "prediction.npz": prediction, "readouts.npz": readouts}
        if corrupt:
            members["readouts.npz"] += b"changed"
        archive = root / "case.tar"
        with tarfile.open(archive, "w") as writer:
            for name, raw in members.items():
                member = tarfile.TarInfo(name)
                member.size = len(raw)
                writer.addfile(member, io.BytesIO(raw))
        metadata = dict(case=job["id"], archive_sha256=recovery.sha(archive), bytes=archive.stat().st_size, terminal=end)
        return archive, metadata, job, transfer

    def test_successful_return_binds_receipt_and_arrays(self):
        with TemporaryDirectory() as temporary, patch.object(recovery, "validate_model") as model:
            root = Path(temporary)
            inputs = self.archive(root)
            outcome = recovery.receive(*inputs, root / "imported")
            model.assert_called_once()
            self.assertEqual(outcome["status"], "completed")
            self.assertEqual(recovery.sha(root / "imported/readouts.npz"), outcome["files_sha256"]["readouts.npz"])

    def test_ti_archive_and_runtime_stay_in_distinct_profile(self):
        with TemporaryDirectory() as temporary, patch.object(recovery, "validate_model"):
            root = Path(temporary)
            inputs = self.archive(root, gpu=recovery.RTX3090TI)
            with self.assertRaisesRegex(ValueError, "Returned start"):
                recovery.receive(*inputs, root / "ordinary")
            record = recovery.receive(*inputs, root / "ti", recovery.RTX3090TI)
            self.assertEqual(record["status"], "completed")
        ti = recovery.RTX3090TI
        inputs = self.model_receipt(ti)
        with self.assertRaisesRegex(ValueError, "device-specific"):
            recovery.validate_model(*inputs, recovery.RTX3090)
        recovery.validate_model(*inputs, ti)

    def test_other_gpu_requires_signed_device_and_enough_memory(self):
        gpu = recovery.bind_gpu(recovery.CUDA, "NVIDIA A40", [8, 6])
        recovery.validate_model(*self.model_receipt(gpu, total=48*2**30), gpu)
        with self.assertRaisesRegex(ValueError, "less than 24 GB"):
            recovery.validate_model(*self.model_receipt(gpu, total=20*2**30), gpu)
        model, job, transfer = self.model_receipt(gpu, total=48*2**30)
        model["runtime"]["compute_capability"] = [8, 9]
        with self.assertRaisesRegex(ValueError, "capability"):
            recovery.validate_model(model, job, transfer, gpu)

    def test_corrupt_member_cannot_publish_an_import(self):
        with TemporaryDirectory() as temporary, patch.object(recovery, "validate_model"):
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "checksum"):
                recovery.receive(*self.archive(root, corrupt=True), root / "imported")
            self.assertFalse((root / "imported").exists())

    def test_timeout_archive_can_hold_but_never_import_late_bytes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            outcome = recovery.receive(*self.archive(root, status="timeout", occupied=211), root / "imported")
            self.assertEqual(outcome["status"], "timeout")
            self.assertFalse((root / "imported").exists())
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "deadline"):
                recovery.receive(*self.archive(root, occupied=211), root / "imported")

    def test_relative_reduction_averages_site_ratios(self):
        def geometry(mm):
            return dict(accuracy_mm=mm, completeness_mm=mm)

        points = [({"site_group": site}, geometry(full), geometry(packed))
                  for site, full, packed in (("a", 2, 1), ("a", 4, 2), ("b", 20, 30))]
        result = recovery.summarize(points)
        self.assertEqual((result["sites"], result["paired_blocks"]), (2, 3))
        self.assertEqual(result["errors"]["accuracy_mm"], dict(full_mm=11.5, packed_mm=15.75, ratio=1.0))


if __name__ == "__main__":
    unittest.main()
