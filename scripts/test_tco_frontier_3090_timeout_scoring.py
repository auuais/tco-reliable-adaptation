"""Synthetic checks for the extended rental cohort, scaling, stopwatch scope and pairing."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import score_tco_frontier_3090_timeout as s
from test_tco_frontier_3090_office import archive


def fixture(arm="Full40"):
    steps=40 if arm in s.PAIRS else 10
    job=dict(id="forty_chess_17_"+arm if steps==40 else s.FIRE,steps=steps,arm=arm)
    order=[list(range(5)) for _ in range(steps)]
    model=dict(job,completed_adam_updates=steps,active_counts=[384]*steps,camera_head_calls=steps+2,
        provided_renderer_calls=0,diagnostic_camera_calls=0,adam_state_counts={f"prefix_{steps}":192,f"suffix_{steps}":192},
        rank=4,alpha=16,lora_lr=.0003,losses=[.1]*steps,view_permutations=order,
        initial_scale={"scale":1.2},final_predicted_scale={"scale":.8},hardware_namespace=s.office.NAMESPACE,
        local_timeout_registration="reg",cap_mib=20480,cap_bytes=s.office.CAP,cuda_device_total=24*2**30,
        rental_compute_usd=None,runtime=dict(gpu=s.office.DEVICE,allocator=s.ALLOCATOR,fraction=20/24,
        torch="2.7.1+cu128",cuda="12.8",gsplat_sha256=s.KERNEL),compiled_renderer_sha256=s.KERNEL,
        gsplat_python_sha256=s.WRAPPERS,checkpoint_sha256=s.WEIGHTS)
    if steps==40:
        packed=arm=="PackedStorage40"
        model.update(policy_arm="Full10",direct_parameter_restore=packed,depth_backward="source_storage" if packed else "ordinary",
            depth_storage_tapes=[dict(native_views=5,path="compressed")]*40 if packed else [],
            packed_projections=dict(packed_projection_modules=192,fp32_factors_reinitialized=384) if packed else {})
    return job,model


class TestExtendedRental(unittest.TestCase):
    def test_complete_forty_tar_import_is_bound_to_its_model_and_transport(self):
        j,m=fixture("PackedStorage40")
        transfer=dict(cases_sha256="test-cases",files_sha256="test-files")
        m["local_timeout_registration"]=transfer["cases_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            src=directory/"returned.tar"
            dest=directory/"import"/j["id"]
            meta=archive(src,j,lambda raw,model:model.update(m))
            result=s.receive(src,meta,j,transfer,dest)
            self.assertEqual(result["status"],"completed")
            self.assertEqual(s.office.sha(dest/"readouts.npz"),result["files_sha256"]["readouts.npz"])
            self.assertEqual(result,s.receive(src,meta,j,transfer,dest))
            with self.assertRaises(ValueError):
                s.receive(src,meta,j,dict(transfer,files_sha256="changed"),dest)

    def test_horizon_specific_training_and_deadlines(self):
        for arm in (*s.PAIRS,"Full10"):
            with self.subTest(arm=arm):
                j,m=fixture(arm)
                s.validate_model(m,j,dict(cases_sha256="reg"))
                m["active_counts"]=[192]*j["steps"]
                with self.assertRaises(ValueError):
                    s.validate_model(m,j,dict(cases_sha256="reg"))
                steps=j["steps"]
                sec=600 if steps==40 else 1200
                n=1 if steps==40 else 2
                rec=dict(job=j,original_registry_sha256="registry",original_timeout_attempts=[
                    dict(attempt=i,terminal_sha256="a"*64,start_sha256="b"*64,deadline_seconds=sec) for i in range(1,n+1)])
                if steps==40:
                    rec.update(deadline_amendment_sha256="amendment",effective_watchdog_seconds=sec)
                s.check_trigger(rec,j,"registry",sec,"amendment")
                with self.assertRaises(ValueError):
                    s.check_trigger(rec,j,"registry",3600,"amendment")

    def test_two_scales_use_separate_geometry_and_only_timed_resources(self):
        model=dict(scene_seconds=3.,peak_allocated=12,peak_reserved=14,supplied_scene_seconds=4.,
                   supplied_peak_allocated=15,supplied_peak_reserved=16)
        predictions=dict(canonical_native=4,canonical_supplied=3,canonical_shared_s0=2)
        def metric(points,images,surface,mask,seed):
            return dict(accuracy_mm=points,completeness_mm=points,protocol="synthetic",valid_points=6,emitted_points=10,
                        scoring_seconds=.01)
        out=s.readout_metrics(model,predictions,None,None,None,17,metric)
        self.assertEqual([out[k]["accuracy_mm"] for k in ("native","final","starting")],[4,3,2])
        self.assertNotIn("scene_seconds",out["starting"])
        self.assertNotIn("peak_allocated_bytes",out["starting"])
        one=dict(dataset="test",room="synthetic",seed=117,steps=40,arm="Full40",status="completed",
                 frames=[1],input_sha256="input",reference_sha256="reference",view_permutations=[[0]],
                 device=s.office.DEVICE,cap_bytes=s.office.CAP,cloud_watchdog_seconds=300,readouts=out)
        other=dict(deepcopy(one),arm="PackedStorage40")
        self.assertNotIn("same_session_packed_vs_standard",s.paired_cloud([one])[0])
        pair=s.paired_cloud([one,other])[0]["same_session_packed_vs_standard"]
        self.assertEqual(pair["final"]["scene_speedup"],1.)
        self.assertNotIn("scene_speedup",pair["starting"])
        other["cloud_watchdog_seconds"]=200
        self.assertIn("ineligible_reason",s.paired_cloud([one,other])[0])


if __name__=="__main__":
    unittest.main()
