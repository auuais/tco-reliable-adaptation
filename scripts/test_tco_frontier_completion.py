"""Guard frozen-deadline censoring, triplet replacement, uniform fresh arms and paired thresholds."""
import copy
from unittest import TestCase,main
from unittest.mock import patch

import tco_frontier_completion as stage
import tco_frontier_completion_fresh as fresh
import report_tco_frontier_completion as analysis


def original_block(k):
    j=dict(dataset=k[0],room=k[1],slug=k[1],seed=k[2],frames=[1,2,3,4,5],raster=[14,28],steps=10,profile="clean")
    return dict(dataset=k[0],room=k[1],seed=k[2],jobs={a:dict(j,arm=a,id=f"{k[1]}_{k[2]}_{a}") for a in stage.ARMS})


def cell(k,a,seconds=50,failed=False):
    row=dict(id=f"{k[1]}_{k[2]}_{a}",room=k[1],dataset=k[0],seed=k[2],arm=a,frames=[1,2,3,4,5],
             valid_points=100,emitted_points=125,input_sha256=k[1],reference_sha256=k[1]+"_truth",view_permutations=[list(range(5))]*10,
             accuracy_mm=10,completeness_mm=20,scene_seconds=seconds,peak_allocated_bytes=1000 if a=="Full10" else 700)
    return dict(terminal="timeout" if failed else "completed",readouts={} if failed else {t:dict(row) for t in ("supplied","native")},
         attempts=[dict(status="timeout" if failed else "completed",wall_seconds=1200 if failed else seconds)]*(2 if failed else 1))


class Completion(TestCase):
    def test_trigger_requires_two_actual_timeouts_and_no_pending_originals(self):
        a,b=original_block(("d","a",17)),original_block(("d","b",17))
        self.assertTrue(stage.exact_timeout([dict(status="timeout")]*2))
        for sts in (["timeout"],["timeout","oom"],["interrupted","timeout"],["timeout","timeout","timeout"]):
            self.assertFalse(stage.exact_timeout([dict(status=s) for s in sts]))
        def record(j):
            if j["id"]==b["jobs"]["Full10"]["id"]:
                return None
            return dict(double_timeout=j["id"]==a["jobs"]["Full10"]["id"])
        with patch.object(stage,"original_receipt",side_effect=record):
            partial,open_jobs=stage.classify_blocks(dict(original_cases=[a,b]),require_complete=False)
            self.assertEqual(open_jobs,[b["jobs"]["Full10"]["id"]])
            self.assertTrue(partial[0]["timeout_trigger"])
            with self.assertRaisesRegex(ValueError,"unsealed original"):
                stage.classify_blocks(dict(original_cases=[a,b]),require_complete=True)

    def test_triplet_order_rotation_and_block_integrity(self):
        keys=[("d","a",17),("d","c",17),("d","b",17),("d","unused",17)]
        orig=[original_block(k) for k in keys]
        inv=[dict(dataset=k[0],room=k[1],seed=k[2],timeout_trigger=k[1]!="unused") for k in keys]
        jobs=stage.supplemental_jobs(dict(original_cases=orig),inv)
        self.assertEqual([j["room"] for j in jobs],["a"]*3+["b"]*3+["c"]*3)
        self.assertEqual([j["arm"] for j in jobs],list(stage.ARMS+stage.ARMS[1:]+stage.ARMS[:1]+stage.ARMS[2:]+stage.ARMS[:2]))
        for j in jobs:
            original=next(b["jobs"][j["arm"]] for b in orig if stage.key(b)==stage.key(j))
            self.assertTrue(all(j[k]==v for k,v in original.items() if k not in ("id","batch","phase","cohort")))
        self.assertEqual(stage.supplemental_jobs(dict(original_cases=orig),[dict(b,timeout_trigger=False) for b in inv]),[])

    def test_all_three_reruns_replace_together_and_primary_remains_censored(self):
        keys=[("d",room,s) for room in ("a","b") for s in (17,117,1017)]
        failed=keys[0]
        fixed={k:{a:cell(k,a,seconds=50 if a=="Full10" else 25,failed=k==failed and a=="Full10") for a in stage.ARMS} for k in keys}
        longer={failed:{a:cell(failed,a,seconds=60 if a=="Full10" else 26) for a in stage.ARMS}}
        fixed_start=copy.deepcopy(fixed)
        merged=analysis.combine(fixed,longer,{failed})
        self.assertEqual(fixed,fixed_start)
        self.assertIs(merged[failed],longer[failed])
        self.assertFalse(analysis.paired_table(fixed,analysis.room_seeds(keys),draws=20)["comparisons"]["PackedStorage10"]["qualifies_point_limits"])
        self.assertTrue(analysis.paired_table(merged,analysis.room_seeds(keys),draws=20)["comparisons"]["PackedStorage10"]["qualifies_point_limits"])
        self.assertEqual(analysis.costs(fixed,longer)["Full10"]["total_occupied"]["occupied_wall_seconds"],2710)
        with self.assertRaisesRegex(ValueError,"all three methods"):
            analysis.combine(fixed,{failed:{"Full10":longer[failed]["Full10"]}},{failed})
        bad=copy.deepcopy(merged)
        bad[failed]["PackedDirect10"]["readouts"]["supplied"]["valid_points"]-=1
        with self.assertRaisesRegex(ValueError,"support"):
            analysis.paired_table(bad,analysis.room_seeds(keys),draws=3)

    def test_longer_fresh_eligibility_is_separate_and_uses_both_original_readouts(self):
        keys=[("d",str(room),s) for room in range(5) for s in (17,117,1017)]
        fixed={k:{a:cell(k,a,seconds=50 if a=="Full10" else 30) for a in stage.ARMS} for k in keys}
        table=analysis.paired_table(fixed,analysis.room_seeds(keys),draws=10)
        summary=dict(triggered_blocks=1,complete_secondary=True,tables=dict(composite=table),
                     cells=[dict(original={"Full10":dict(terminal="timeout" if i==0 else "completed")}) for i in range(15)])
        self.assertEqual(set(fresh.rank_secondary(summary)[0]),{"PackedDirect10/supplied","PackedStorage10/supplied"})
        group=table["comparisons"]["PackedStorage10"]
        group["supplied/native"]["metrics"]["accuracy_mm"]["ratio"]=1.051
        with self.assertRaisesRegex(ValueError,"gate differs"):
            fresh.rank_secondary(summary)
        group["qualifies_point_limits"]=False
        self.assertEqual(fresh.rank_secondary(summary)[1],"PackedDirect10/supplied")
        summary["complete_secondary"]=False
        with self.assertRaisesRegex(ValueError,"completed triplet"):
            fresh.rank_secondary(summary)
        self.assertEqual(fresh.WORKERS["Full10"],stage.first.WORKER.relative_to(stage.ROOT).as_posix())
        self.assertNotEqual(fresh.ROSTER,fresh.original.ROSTER)
        self.assertNotEqual(fresh.PRIVATE,fresh.original.PRIVATE)


if __name__=="__main__":
    main()
