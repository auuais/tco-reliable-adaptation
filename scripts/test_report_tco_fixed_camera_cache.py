"""Small arithmetic and registration fixtures without model, room data, or a scorer."""
import unittest

import report_tco_fixed_camera_cache as report


def dataset():
    # Copy only input/slot metadata from the public pre-outcome case lock.
    plan=report.read(report.MASTER)
    rows=[]
    for job in plan["jobs"]:
        if job["phase"]=="engineering":
            continue
        for endpoint in ("native","supplied","shared_s0"):
            val=dict(accuracy_mm=100.,completeness_mm=100.,valid_points=1000)
            speed={"Cache10":.75,"Fixed10":.60,"Full4":.5,"Full5":.7,"ZERO":.1}.get(job["arm"],1.)
            val.update(scene_seconds=100*speed,cold_seconds=100+100*speed,
                       peak_allocated_bytes=int(1000*speed),peak_reserved_bytes=1200)
            rows.append(dict(job,status="completed",readout=endpoint,**val))
    return plan,rows


def fresh_data(arm="Fixed10",late=None):
    plan=report.read(report.MASTER)
    nominee=dict(selected=arm+"/supplied",time_matched_arm="Full4")
    rooms=[]
    jobs=[]
    rows=[]
    for i in range(6):
        visit=10000+i
        room=f"arkit/{visit}/1"
        base=dict(dataset="arkitscenes",room=room,visit=visit,site_group=visit,split="Validation",
                  frames=[p+10*i for p in range(5)],input_sha256="i"+str(visit),reference_sha256="r"+str(visit))
        rooms.append(base)
        for model in sorted({arm,"ZERO","Full4","Cache10","Full10"}):
            for seed in ([7] if model=="ZERO" else [7,77,777]):
                steps={"ZERO":0,"Full4":4}.get(model,10)
                job=dict(base,id=f"{visit}_{model}_{seed}",arm=model,seed=seed,cohort="fresh",phase="fresh",
                         batch="fresh",profile="clean",steps=steps)
                jobs.append(job)
                for k in ("native","supplied"):
                    row=dict(job,readout=k,status="completed",accuracy_mm=100.,completeness_mm=100.,valid_points=9999,
                             scene_seconds=10.,cold_seconds=13.,peak_allocated_bytes=1000,peak_reserved_bytes=1200)
                    if model==arm and k=="supplied":
                        row.update(accuracy_mm=98. if late is None else late[i],completeness_mm=99.,
                                   scene_seconds=7.,peak_allocated_bytes=760)
                    if i==0 and seed==7:
                        row["independent_rescore_max_abs_mm"]=0.
                    rows.append(row)
    roster=dict(nominee,stage="fresh",split="Validation",dataset="arkitscenes",rooms=rooms,jobs=jobs)
    return plan,nominee,roster,dict(rows=rows)


class FixedCameraReport(unittest.TestCase):
    def test_fresh_bound_and_point_conclusions_differ(self):
        p,n,l,s=fresh_data()
        good=report.fresh_analysis(p,n,l,s,draws=480)
        self.assertEqual(good["formal_fresh_verdict"],"pass")
        self.assertTrue(good["comparisons"]["Full10/supplied"]["accuracy_superiority"]["passed"])
        self.assertIn("ARKitScenes Validation",report.md_fresh(good))
        mixed=report.fresh_analysis(*fresh_data(late=[96.,96.,96.,96.,96.,122.]),draws=1400)
        c=mixed["comparisons"]["Full10/supplied"]
        self.assertLess(c["quality"]["metrics"]["accuracy_mm"]["ratio"],1.01)
        self.assertGreater(c["quality"]["metrics"]["accuracy_mm"]["upper_95"],1.01)
        self.assertEqual(mixed["formal_fresh_verdict"],"inconclusive")
        self.assertFalse(c["accuracy_superiority"]["passed"])

    def test_fresh_missing_receipts_or_checks_cannot_pass(self):
        p,n,l,s=fresh_data("Cache10")
        case=next(j["id"] for j in l["jobs"] if j["arm"]=="ZERO")
        for row in s["rows"]:
            if row["id"]==case:
                row["status"]="timeout"
        result=report.fresh_analysis(p,n,l,s,draws=20)
        self.assertEqual(result["formal_fresh_verdict"],"incomplete")
        self.assertEqual(len(result["terminal_failures"]),1)
        self.assertTrue(result["comparisons"]["Cache10/supplied"]["identical_to_candidate"])
        s["rows"]=[r for r in s["rows"] if r["id"]!=case]
        with self.assertRaisesRegex(ValueError,"terminal fresh"):
            report.fresh_analysis(p,n,l,s,draws=8)
        p,n,l,s=fresh_data()
        for r in s["rows"]:
            r.pop("independent_rescore_max_abs_mm",None)
        self.assertEqual(report.fresh_analysis(p,n,l,s,draws=8)["formal_fresh_verdict"],"incomplete")
        l["rooms"][-1]["site_group"]=l["rooms"][0]["site_group"]
        with self.assertRaisesRegex(ValueError,"site independence"):
            report.fresh_analysis(p,n,l,s,draws=8)

    def test_complete_pipeline_ranks_speed_and_rejects_office_only_failure(self):
        plan,rows=dataset()
        result=report.gpu_analysis(plan,dict(rows=rows),draws=18)
        self.assertEqual(result["selected"],"Fixed10/supplied")
        d=result["candidates"]["Fixed10/supplied"]
        self.assertTrue(d["gates"]["office"]["quality_vs_same_rig"]["passed"])
        self.assertEqual(d["time_match"]["selected_steps"],4)
        self.assertTrue(d["resource_targets"]["development"]["live_saving_at_least_20_percent"])
        self.assertIn("machine-readable",report.md_gpu(result))
        for r in rows:
            if r["arm"]=="Full10" and r["readout"]=="supplied" and r["room"]=="office/seq-02":
                r["accuracy_mm"]=98.2
        bad=report.gpu_analysis(plan,dict(rows=rows),draws=18)
        self.assertTrue(bad["candidates"]["Fixed10/supplied"]["gates"]["stress"]["quality_vs_same_rig"]["passed"])
        self.assertFalse(bad["candidates"]["Fixed10/supplied"]["gates"]["office"]["quality_vs_same_rig"]["passed"])
        self.assertIsNone(bad["selected"])

    def test_missing_geometry_cannot_pass_or_be_replaced_by_other_seeds(self):
        plan,rows=dataset()
        incomplete=[r for r in rows if not (r["room"]=="fire/seq-03" and r["arm"]=="Fixed10" and
                    r["seed"]==43 and r["readout"]=="supplied")]
        result=report.gpu_analysis(plan,dict(rows=incomplete),draws=9)
        self.assertEqual(result["selected"],"Cache10/supplied")
        d=result["candidates"]["Fixed10/supplied"]["comparisons"]["development"]["native_quality"]
        self.assertEqual((d["registered_rooms"],d["complete"]),(3,2))
        self.assertEqual(d["missing"],[["7scenes/fire/seq-03","Fixed10/supplied",43]])
        incomplete[0]=dict(incomplete[0],input_sha256="changed")
        with self.assertRaisesRegex(ValueError,"changed input"):
            report.gpu_analysis(plan,dict(rows=incomplete),draws=3)

    def test_time_tie_uses_smaller_step_and_only_first_registered_seed(self):
        plan,rows=dataset()
        for r in rows:
            if r["arm"]=="Fixed10" and r["readout"]=="supplied" and r["seed"] in (43,44):
                r["scene_seconds"]=120.
        jobs,idx,_=report.locked_gpu_index(plan,rows)
        groups={"development":{report.room_key(j):plan["seeds"]["development"] for j in jobs.values()
                                if j["cohort"]=="development"}}
        out=report.time_matched(idx,groups,"Fixed10/supplied",draws=9)
        self.assertEqual(out["selected_steps"],4)
        self.assertEqual(out["development_timing"]["5"]["candidate_seconds"],60.)

    def test_room_is_unit_singleton_control_and_paired_seed_sampling(self):
        keys=("data/A","data/B")
        seeds={k:[1,2,3] for k in keys}
        index={}
        for i,k in enumerate(keys):
            base=dict(dataset="data",room=k[-1],input_sha256="input",reference_sha256="ref",frames=[1,2,3,4,5],
                      valid_points=40)
            report.add(index,dict(base,seed=1,arm="ZERO",accuracy_mm=2.,completeness_mm=3.),"supplied")
            for seed,value in enumerate([1.,2.,90.],1):
                for arm,fac in (("Full10",1.),("Cache10",2. if i==0 else 4.)):
                    report.add(index,dict(base,seed=seed,arm=arm,accuracy_mm=fac*value,completeness_mm=3*fac*value),"native")
        c=report.comparison(index,seeds,"Cache10/native","Full10/native",draws=300)
        self.assertEqual(c["metrics"]["accuracy_mm"]["ratio"],3.)
        self.assertEqual(c["metrics"]["accuracy_mm"]["upper_95"],4.)
        self.assertEqual(c["metrics"]["accuracy_mm"]["leave_one_room_out"],{keys[0]:4.,keys[1]:2.})
        z=report.comparison(index,seeds,"Full10/native","ZERO/supplied",singleton=("ZERO/supplied",),draws=20)
        self.assertEqual((z["complete"],z["metrics"]["accuracy_mm"]["ratio"]),(2,1.))
        index[(keys[0],"Full10/native",2)]["valid_points"]=41
        with self.assertRaisesRegex(ValueError,"Unmatched support"):
            report.comparison(index,seeds,"Cache10/native","Full10/native",draws=2)

    def test_actual_archive_source_counts_before_scoring(self):
        counts=report.archive_audit(report.read(report.MASTER))
        self.assertEqual(sum(v["registered"] for v in counts.values()),387)
        self.assertEqual(sum(v["original_predictions"] for v in counts.values()),384)

    def test_archive_factorial_preserves_interaction_and_baseline(self):
        def score(value):
            return dict(accuracy_mm=value,completeness_mm=value+1,valid_points=4000)
        common=dict(dataset="7scenes",room="office/seq-02",seed=7,frames=[0,1,2,3,4],input_sha256="x",reference_sha256="y")
        s=[dict(common,id="a",arm="Full10",scores={"rebuilt":score(10)}),
           dict(common,id="b",arm="Narrow",scores={"rebuilt":score(9)})]
        crossed=[dict(common,role="office",depth_slot="a",camera_slot="b",depth_arm="Full10",
                      camera_arm="Narrow",scores={"swap":score(11)}),
                 dict(common,role="office",depth_slot="b",camera_slot="a",depth_arm="Narrow",
                      camera_arm="Full10",scores={"swap":score(13)})]
        out=report.archived_factorial(dict(rows=s),dict(rows=crossed,cache10_historical_room_adverse_ranking=[]))
        q=out["groups"]["office"][0]["contrasts_mm"]["accuracy_mm"]
        self.assertEqual(q,dict(full=10,depth_only_shift=3,camera_only_shift=1,interaction=-5,both_shift=-1))
        with self.assertRaisesRegex(ValueError,"Incomplete crossed"):
            report.archived_factorial(dict(rows=s),dict(rows=crossed[:1],cache10_historical_room_adverse_ranking=[]))


if __name__=="__main__":
    unittest.main()
