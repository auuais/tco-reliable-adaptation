"""Exercise pairing, attempt accounting and weighting without invoking CUDA."""

from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_tco_six120_forty import independent_effect
from report_tco_six120_forty import (DATASETS, GEOMETRY, METHODS, NATIVE, PACKED, account, effect, index, load_study,
                                    values)
from tco_final_ln_protocol import seal, sha


def row(window, dataset, method, phase, position, *, status="completed", ordinal=1):
    slug = window["slug"]
    return dict(window, dataset=dataset, deployment=method, within_block_position=position, window_ordinal=ordinal,
                seed=42, pass_name=phase, id=f"six120forty_{dataset}_{slug}_{method}_{phase}",
                status=status, occupied_seconds=120 if status == "completed" else 185,
                readout_update=40, completed_adam_updates=40, view_permutations=list(range(40)))


def seal_rows(register, results, dataset, phase, attempts):
    seal(register.with_suffix("") / phase / f"{dataset}.json", {})
    output = results / ("retry" if phase == "retry" else "") / dataset
    metadata = dict(study_sha256=sha(register), dataset=dataset,
                    dataset_manifest_sha256=sha(register.with_suffix("") / phase / f"{dataset}.json"))
    seal(output / "predictions.json", dict(**metadata, rows=attempts))
    scored = [dict(attempt, score_status="scored" if attempt["status"] == "completed" else "prediction_missing")
              for attempt in attempts]
    path = output / "rows.json"
    seal(path, dict(**metadata, predictions_sha256=sha(output / "predictions.json"), rows=scored))
    return sha(path)


class FortyReportTests(unittest.TestCase):
    def test_recording_then_site_then_dataset_weighting(self):
        groups = [
            [("w1", "A", "rec1", 10, 20), ("w2", "A", "rec1", 10, 20), ("w3", "A", "rec2", 10, 5),
             ("w4", "B", "rec3", 10, 10)],
            [("w5", "C", "rec4", 10, 20), ("w6", "D", "rec5", 10, 20)],
        ]
        result = effect(groups, detailed=False, geometry=True)
        self.assertEqual((result["pairs"], result["physical_sites"], result["recordings"]), (6, 4, 5))
        self.assertAlmostEqual(result["paired_geometric_percent"], 100 * (2**.5 - 1))
        self.assertAlmostEqual(result["upper95_percent"], result["paired_geometric_percent"])
        self.assertFalse(result["upper95_at_or_below_five_percent"])
        blocks = [{slug: {method: dict(site_group=site, recording=rec, score_status="scored",
                                      geometry={"native": {"accuracy_mm": error}})
                          for method, error in zip(METHODS, (native, packed), strict=True)}
                   for slug, site, rec, native, packed in group} for group in groups]
        self.assertAlmostEqual(independent_effect(blocks, "native_accuracy_mm"), result["paired_geometric_percent"])
        self.assertIsNone(effect([groups[0], []], detailed=False, geometry=True))
        self.assertIsNone(effect([groups[1][:1]], detailed=True, geometry=True)["upper95_percent"])

    def test_same_pass_selection_and_failed_occupancy(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            manifest = root / "manifest.json"
            groups = {}
            for dataset in DATASETS:
                schedule = [[dict(slug=f"w{i}", site_group=f"site{i}"), list(METHODS)] for i in range(20)]
                original = root / f"old_{dataset}.json"
                seal(original, dict(schedule=schedule))
                groups[dataset] = dict(schedule=schedule, original_shard=dict(path=str(original), sha256=sha(original)))
            seal(manifest, dict(groups=groups, seed=42))
            eligibility = {}
            for dataset, group in groups.items():
                first, retry = [], []
                for ordinal, (window, _) in enumerate(group["schedule"], 1):
                    for position, method in enumerate(METHODS, 1):
                        status = "timeout" if ordinal in (1, 2) and method == NATIVE else "completed"
                        first.append(row(window, dataset, method, "first", position, status=status, ordinal=ordinal))
                    if ordinal in (1, 2):
                        for position, method in enumerate(reversed(METHODS), 1):
                            status = "timeout" if ordinal == 1 and method == PACKED else "completed"
                            retry.append(row(window, dataset, method, "retry", position, status=status, ordinal=ordinal))
                first_sha = seal_rows(manifest, results, dataset, "first", first)
                seal_rows(manifest, results, dataset, "retry", retry)
                eligibility[dataset] = dict(first_rows=dict(sha256=first_sha), timeout_arms={"w0": [NATIVE], "w1": [NATIVE]})
            seal(results / "retry" / "eligibility.json", dict(study_sha256=sha(manifest), groups=eligibility))
            _, data, _ = load_study(manifest, results, partial=False)
            group = data[DATASETS[0]]
            self.assertNotIn("w0", group["final"])
            self.assertEqual(group["accepted_retries"], ["w1"])
            self.assertEqual(group["final"]["w1"][NATIVE]["pass_name"], "retry")
            self.assertEqual(group["final"]["w2"][NATIVE]["pass_name"], "first")
            self.assertEqual(len(group["final"]), 19)
            attempts = account(group["retry_schedule"], group["retry"])
            self.assertEqual(attempts[PACKED]["summed_occupied_seconds"], 305)
            self.assertEqual(attempts[PACKED]["failed_attempt_occupied_seconds"], 185)
            self.assertEqual(attempts[NATIVE]["summed_occupied_seconds"], 240)

    def test_reject_order_and_horizon_mismatch(self):
        dataset, window = DATASETS[0], dict(slug="spot", site_group="spot")
        schedule, ordinals = [(window, METHODS)], {"spot": 1}
        rows = [row(window, dataset, method, "first", position) for position, method in enumerate(METHODS, 1)]
        with self.assertRaisesRegex(ValueError, "Rows reordered"):
            index(schedule, dataset, rows[::-1], ordinals=ordinals, seed=42)
        rows[-1]["completed_adam_updates"] = 39
        with self.assertRaisesRegex(ValueError, "Wrong optimizer horizon"):
            index(schedule, dataset, rows, ordinals=ordinals, seed=42)

    def test_geometry_distinguishes_each_camera_and_metric(self):
        block = {method: dict(site_group="a", score_status="scored", geometry={}) for method in METHODS}
        for method_index, method in enumerate(METHODS, 1):
            for endpoint_index, endpoint in enumerate(GEOMETRY, 1):
                camera, metric = endpoint.split("_", 1)
                block[method]["geometry"].setdefault(camera, {})[metric] = 10 + method_index * endpoint_index
        for index_, endpoint in enumerate(GEOMETRY, 1):
            result = effect([values({"window": block}, endpoint)], detailed=True, geometry=True)
            self.assertTrue(isclose(result["paired_geometric_percent"], 100 * ((10 + index_ * 2) / (10 + index_) - 1)))


if __name__ == "__main__":
    unittest.main()
