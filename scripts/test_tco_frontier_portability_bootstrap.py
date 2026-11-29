import tempfile
import unittest
from pathlib import Path

from bootstrap_tco_frontier_portability import CONFIG, MODELS, PLAN, WEIGHTS, check_bundle, digest, verified


class BundleInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.bundle = Path(self.temporary.name)
        self.code = self.bundle / "entry.py"
        self.code.write_bytes(b"sealed code")
        self.manifest = {"protocol_sha256": PLAN, "checkpoint_sha256": WEIGHTS,
                         "files": {"entry.py": digest(self.code), **{name: CONFIG for name in MODELS}}}

    def test_rehearsal_physically_excludes_rooms(self):
        check_bundle(self.bundle, self.manifest, True)
        folder = self.bundle / "model"
        folder.mkdir()
        (folder / "courtyard.npz").write_bytes(b"unexpected room data")
        with self.assertRaises(ValueError):
            check_bundle(self.bundle, self.manifest, True)

    def test_rental_requires_model_packets_and_matching_hashes(self):
        with self.assertRaises(ValueError):
            check_bundle(self.bundle, self.manifest, False)
        for name in MODELS:
            path = self.bundle / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(name.encode())
            self.manifest["files"][name] = digest(path)
        check_bundle(self.bundle, self.manifest, False)
        self.code.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            check_bundle(self.bundle, self.manifest, False)

    def test_receipt_and_exact_pilot_identity(self):
        with self.assertRaises(ValueError):
            verified(self.code, "unverified")
        with self.assertRaises(ValueError):
            check_bundle(self.bundle, {**self.manifest, "protocol_sha256": "0" * 64}, True)


if __name__ == "__main__":
    unittest.main()
