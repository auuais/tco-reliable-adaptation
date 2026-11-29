"""Guard the paired fresh decisions, bootstrap uncertainty and prediction seal."""
from pathlib import Path
from importlib.util import find_spec
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

import lock_tco_frontier_confirmation as plan
import run_tco_frontier_confirmation as run
import report_tco_frontier_confirmation as report


def example():
    rooms={g:[dict(room=f"{g}/{i}",dataset=g,site_group=i,slug=f"{g}_{i}",input_sha256=f"i{g}{i}",
                   reference_sha256=f"r{g}{i}",frames=list(range(5))) for i in range(6)] for g in ("arkit","hypersim")}
    jobs=plan.make_jobs(rooms,"PackedDirect10/supplied",5)
    rr=[]
    for j in jobs:
        site=j["site_group"]
        seed=j["seed"]
        base=(10+site)*(1+seed/10000)
        for endpoint in ("native","supplied"):
            left=j["arm"]=="PackedDirect10"
            r=dict(j,readout=endpoint,status="completed",completed_adam_updates=j["steps"],valid_points=425000,emitted_points=500000,
                   view_permutations=[list(range(5)) for _ in range(j["steps"])],
                   accuracy_mm=base*(1+(site-3)*.008 if left else 1),
                   completeness_mm=base*(.98 if left else 1),scene_seconds=9 if left else 15,
                   peak_allocated_bytes=700 if left else 1000,allocation_retries=int(site==3))
            if site==0 and seed==7:
                r["independent_rescore_max_abs_mm"]=0.
            rr.append(r)
    return dict(rooms=rooms,jobs=jobs,selected="PackedDirect10/supplied",time_control=5),dict(rows=rr)


class Confirmation(TestCase):
    def test_quiet_host_distinguishes_frozen_cpu_from_gpu_occupancy(self):
        scorer=dict(Name="/tco-frontier-gauge-score",State=dict(Paused=True),Config=dict(Labels={"tco.study":"frontier"}),
                    HostConfig=dict(DeviceRequests=[]))
        with patch.object(run.subprocess,"check_output",return_value="worker\n"),patch.object(run,"docker_json",return_value=[scorer]), \
                patch.object(run.gpu,"device",return_value="local"):
            self.assertEqual(run.observe_quiet()["paused_cpu_docker"],[scorer["Name"]])
            scorer["State"]["Paused"]=False
            with self.assertRaisesRegex(ValueError,"active"):
                run.observe_quiet()
            scorer["State"]["Paused"]=True
            scorer["HostConfig"]["DeviceRequests"]=[{"Driver":"nvidia"}]
            with self.assertRaisesRegex(ValueError,"active"):
                run.observe_quiet()

    def test_storage_must_finish_each_promoted_gate_and_snapshots_are_versioned(self):
        reg=plan.SCREENS["storage"][0]
        arms=plan.SCREENS["storage"][2]
        def record(root,batch,enter,advance):
            plan.seal(root/(batch+"_decision.json"),dict(batch=batch,registration_sha256=plan.sha(reg),
                      methods={a:dict(entered_gate=a in enter,advance=a in advance) for a in arms}))
        with TemporaryDirectory() as tmp,patch.object(plan,"relative",lambda p:p.name):
            root=Path(tmp)
            with self.assertRaisesRegex(ValueError,"pending for pilot"):
                plan.storage_closure(root)
            record(root,"pilot",arms,[arms[1]])
            with self.assertRaisesRegex(ValueError,"pending for extension"):
                plan.storage_closure(root)
            record(root,"extension",[arms[1]],[arms[1]])
            with self.assertRaisesRegex(ValueError,"pending for replication"):
                plan.storage_closure(root)
            record(root,"replication",[arms[1]],[])
            self.assertEqual(len(plan.storage_closure(root)),3)
        key=plan.relative(reg)
        snapshot=plan.git_snapshot(key,plan.sha(reg))
        self.assertEqual(plan.git_snapshot(key,plan.sha(reg),snapshot["commit"]),snapshot)
        with self.assertRaisesRegex(ValueError,"Committed released score snapshot differs"):
            plan.git_snapshot(key,"7"*64)

    def test_historical_projection_helper_cannot_replace_live_workers(self):
        path=plan.PROJECTION_CONTROL_HELPER
        historical=plan.read(plan.SCREENS["projection"][0])["pins"][path]
        current=plan.sha(plan.ROOT/path)
        deployed=plan.WORKERS["PackedDirect10"]
        self.assertNotEqual(current,historical)
        projection=plan.source_dependencies("projection",{path:historical,deployed:plan.sha(plan.ROOT/deployed)})
        self.assertEqual(projection[path]["commit"],plan.PROJECTION_CONTROL_REV)
        self.assertEqual(projection[path]["origin"],"git_blob")
        ordinary=plan.source_dependencies("stage1",{path:current})
        self.assertEqual(plan.live_dependencies({"stage1":ordinary,"projection":projection})[path],current)
        with self.assertRaisesRegex(ValueError,"Live exposed worker"):
            plan.source_dependencies("stage1",{path:historical})
        with self.assertRaisesRegex(ValueError,"Live exposed worker"):
            plan.source_dependencies("projection",{deployed:"0"*64})
        with self.assertRaisesRegex(ValueError,"Invalid historical"):
            plan.source_dependencies("projection",{path:current})
        true_read=plan.subprocess.check_output
        def corrupt_blob(args,*a,**kw):
            if args[1:3]==["cat-file","blob"]:
                return b"test changed archive bytes"
            return true_read(args,*a,**kw)
        with patch.object(plan.subprocess,"check_output",side_effect=corrupt_blob),self.assertRaisesRegex(ValueError,"Invalid historical"):
            plan.source_dependencies("projection",{path:historical})
        with self.assertRaisesRegex(ValueError,"Conflicting live"):
            plan.live_dependencies({"one":ordinary,"two":{path:dict(origin="working_tree",sha256="0"*64)}})

    def test_pareto_practical_priority_and_near_time_tie(self):
        eligible={"a":[1.03,1.02,.8,.77],"b":[1.00,1.01,.82,.72],
                  "very_fast":[1.02,1.01,.6,.9],"dominated":[1.05,1.03,.85,.78]}
        front,nominee=plan.rank(eligible)
        self.assertEqual(front,["a","b","very_fast"])
        self.assertEqual(nominee,"b")
        self.assertEqual(plan.rank({}),([],None))

    def test_two_cohort_decisions_and_retry_free_denominator(self):
        reg,scores=example()
        out=report.analyze(reg,scores,draws=211)
        self.assertTrue(out["two_dataset_confirmation"])
        for tab in out["datasets"].values():
            regular=tab["method_comparisons"]["Full10/supplied"]
            self.assertEqual(regular["retry_free_timing"]["registered_pairs"],18)
            self.assertEqual(regular["retry_free_timing"]["covered_pairs"],15)
            self.assertEqual(tab["verdict"],"pass")
        for r in scores["rows"]:
            if r["cohort"]=="arkit" and r["arm"]=="PackedDirect10" and r["site_group"]==5:
                r["accuracy_mm"]*=1.24
        changed=report.analyze(reg,scores,draws=481)
        self.assertFalse(changed["two_dataset_confirmation"])
        self.assertEqual(changed["datasets"]["arkit"]["verdict"],"inconclusive")
        self.assertEqual(changed["datasets"]["hypersim"]["verdict"],"pass")

    def test_incomplete_fresh_records_and_changed_support(self):
        reg,scores=example()
        lost=reg["jobs"][0]["id"]
        rr=[r for r in scores["rows"] if r["id"]!=lost]
        with self.assertRaisesRegex(ValueError,"terminal roster"):
            report.analyze(reg,dict(rows=rr),draws=20)
        failed=dict(reg["jobs"][0],readout="native",status="timeout")
        res=report.analyze(reg,dict(rows=rr+[failed]),draws=20)
        self.assertEqual(res["datasets"][failed["cohort"]]["verdict"],"incomplete")
        scores["rows"][0]["valid_points"]-=1
        # One malformed raw readout must fail even if it is not in a primary contrast.
        match=next(r for r in scores["rows"] if r["readout"]=="supplied" and r["arm"]=="Full10")
        match["valid_points"]-=1
        with self.assertRaisesRegex(ValueError,"support"):
            report.analyze(reg,scores,draws=20)

    def test_quiet_duplicate_controls_and_global_seal(self):
        reg,scores=example()
        jobs=plan.make_jobs(reg["rooms"],"Cache10/supplied",10)
        self.assertEqual(len(jobs),2*(6*(2*3+1)))
        self.assertEqual(len({j["id"] for j in jobs}),len(jobs))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"scores").mkdir()
            with patch.object(run,"PRIVATE",path),patch.object(run,"GLOBAL_SEAL",path/"sealed.json"),patch.object(run,"collect") as collect:
                with self.assertRaisesRegex(ValueError,"predate"):
                    run.seal_predictions({})
                collect.assert_not_called()
        # All registered sites require genuinely distinct publisher-group IDs.
        reg["rooms"]["arkit"][1]["site_group"]=reg["rooms"]["arkit"][0]["site_group"]
        with self.assertRaisesRegex(ValueError,"identity"):
            plan.make_jobs(reg["rooms"],"Narrow/supplied",5)

    def test_guard_paired_source_schedule(self):
        reg,scores=example()
        changed=next(r for r in scores["rows"] if r["arm"]=="PackedDirect10")
        changed["view_permutations"][0]=[4,3,2,1,0]
        with self.assertRaisesRegex(ValueError,"schedules"):
            report.analyze(reg,scores,draws=10)

    @skipUnless(find_spec("open3d") and find_spec("scipy"), "Both registered neighbor-query libraries required")
    def test_independent_geometry_directions_against_primary_queries(self):
        import numpy as np
        import open3d as o3d
        from scipy.spatial import cKDTree
        from score_tco_frontier_confirmation_independent import independent_metric

        with patch.object(sys,"path",[str(plan.ROOT/"third_party/TCO"),*sys.path]):
            from evaluation.mv_recon.utils import umeyama
        rng=np.random.default_rng(8)
        truth=rng.normal(0,.15,(5,8,8,3)).astype(np.float32)
        pred=truth.copy()
        pred[:,0:3]=pred[:,3:4]
        mask=np.ones(truth.shape[:-1],dtype=bool)
        mask[::2,1,::2]=False
        with patch.dict(sys.modules,{"run_experiment":SimpleNamespace(umeyama=umeyama)}):
            result=independent_metric(pred,None,truth,mask,7)
        scale,R,t=umeyama(pred[mask].T,truth[mask].T)
        aligned=(scale*np.einsum("nhwj,ij->nhwi",pred,R)+t.T)[mask]
        candidate,ref=o3d.geometry.PointCloud(),o3d.geometry.PointCloud()
        candidate.points=o3d.utility.Vector3dVector(aligned)
        ref.points=o3d.utility.Vector3dVector(truth[mask])
        reg=o3d.pipelines.registration
        candidate.transform(reg.registration_icp(candidate,ref,.1,np.eye(4),reg.TransformationEstimationPointToPoint()).transformation)
        x,y=np.asarray(candidate.points),np.asarray(ref.points)
        expected=[1000*cKDTree(y).query(x)[0].mean(),1000*cKDTree(x).query(y)[0].mean()]
        self.assertGreater(abs(expected[0]-expected[1]),.1)
        self.assertTrue(np.allclose([result["accuracy_mm"],result["completeness_mm"]],expected,rtol=1e-11))


if __name__=="__main__":
    main()
