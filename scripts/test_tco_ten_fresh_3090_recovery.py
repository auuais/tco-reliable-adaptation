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
        with patch.object(recovery, "validate_legacy_model") as common:
            ti = recovery.RTX3090TI
            model = dict(runtime=dict(gpu=ti.device), hardware_namespace=ti.namespace)
            with self.assertRaisesRegex(ValueError, "device-specific"):
                recovery.validate_model(model, {}, {}, recovery.RTX3090)
            recovery.validate_model(model, {}, {}, ti)
            common.assert_called_once()
            self.assertEqual(model["runtime"]["gpu"], ti.device)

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
