"""CPU contract checks for the common forty-update worker's arm dispatch."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
import sys

import tco_frontier_40step_worker as forty


def native_result(steps):
    return dict(arm="Full10", steps=steps, completed_adam_updates=steps, active_counts=[384] * steps,
                adam_state_counts={f"prefix_{steps}": 192, f"suffix_{steps}": 192},
                cap_mib=8960, lora_lr=0.0003, alpha=16, rank=4, provided_renderer_calls=0,
                diagnostic_camera_calls=0, camera_head_calls=steps + 2, losses=[0.5] * steps,
                view_permutations=[[1, 2, 3, 4, 0]] * steps,
                cache=dict(builds=0, hits=0, prefix_stages=0, bytes=0))


class FortyStepDispatchTests(TestCase):
    def test_both_arms_reach_the_same_40_step_full_scope_path(self):
        for arm in forty.ARMS:
            with self.subTest(arm=arm):
                save, place = Mock(), Mock()
                known = SimpleNamespace(STEPS={"Full10": 10}, place=place, write_new=save)
                projection = SimpleNamespace(pack_model=Mock(return_value=dict(packed_projection_modules=192,
                                                                               fp32_factors_reinitialized=384)),
                                             use_direct_restore=Mock())
                observed = []
                storage = SimpleNamespace(install_storage_backward=lambda head, observe: observed.append(observe))

                def simulate_native(job, packet, out):
                    self.assertEqual(job["arm"], "Full10")
                    self.assertEqual(known.STEPS[job["arm"]], job["steps"])
                    known.place(SimpleNamespace(depth_head=object()), SimpleNamespace(start=0))
                    result = native_result(job["steps"])
                    for order in result["view_permutations"]:
                        for callback in observed:
                            callback(dict(native_views=5, forecast=order[0], actual=[order[0]], path="compressed"))
                    known.write_new(out / "complete.json", result)

                known.run = simulate_native
                job = dict(arm=arm, steps=40, profile="clean", model_worker_sha256=forty.sha(forty.__file__))
                modules = {"run_tco_fixed_camera": known, "tco_frontier_depth_storage": storage,
                           "tco_frontier_projection": projection}
                with patch.dict(sys.modules, modules):
                    forty.run(job, Path("unused"), Path("fixture"))
                self.assertEqual(known.STEPS["Full10"], 10)
                self.assertEqual(known.place, place)
                place.assert_called_once()
                result = save.call_args.args[1]
                expected = arm == "PackedStorage40"
                self.assertEqual(result["arm"], arm)
                self.assertEqual(result["completed_adam_updates"], 40)
                self.assertEqual(result["forecasts_matching_renderer"], 40 if expected else 0)
                self.assertEqual(projection.pack_model.call_count, int(expected))
                self.assertEqual(projection.use_direct_restore.call_count, int(expected))

    def test_rejects_shortened_optimizer_and_cached_prefix(self):
        with self.assertRaises(ValueError):
            forty.checked_receipt({"arm": "Full40"}, native_result(10), [], {})
        incomplete = native_result(40)
        incomplete["cache"]["prefix_stages"] = 12
        with self.assertRaises(ValueError):
            forty.checked_receipt({"arm": "Full40"}, incomplete, [], {})
        with self.assertRaises(ValueError):
            forty.checked_receipt({"arm": "PackedStorage40"}, native_result(40), [], {})


if __name__ == "__main__":
    main()
