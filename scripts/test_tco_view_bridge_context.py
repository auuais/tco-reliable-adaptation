"""Small independent controls for visibility graph selection and the identical-pixel endpoint."""
import ast
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import audit_tco_publisher_view_bridge as graph
import score_tco_view_bridge_context as study


class BridgeTests(unittest.TestCase):
    def test_paired_summary_preserves_timeout_and_the_sign_of_relative_error(self):
        p=dict(tasks=[],seed=17,selection=dict(shared_frames=[0,15,20],endpoint=dict(claim_limit="one site")),
               selection_sha256="selection",scorer_sha256="code")
        scores={}
        for arm in study.ARMS:
            for ctx in ("original","connected"):
                id_=f"{arm}-{ctx}"
                status="timeout" if id_=="Full40-connected" else "completed"
                receipt="receipt" if status=="completed" else None
                p["tasks"].append(dict(job=dict(id=id_,arm=arm),context=ctx,status=status,terminal_sha256=id_,receipt_sha256=receipt))
                metric=dict(accuracy_mm=8. if ctx=="connected" else 10.,completeness_mm=11. if ctx=="connected" else 10.)
                rows=[dict(readout=r,view_permutations=[[0,1,2,3,4]]*40,common_three=dict(metric),full_five=dict(metric))
                      for r in study.READOUTS] if receipt else []
                identity=dict(job_id=id_,status=status,terminal_sha256=id_,receipt_sha256=receipt,
                              selection_sha256="selection",scorer_sha256="code")
                scores[id_]=dict(identity=identity,rows=rows)
        output=study.summarize(p,scores)
        self.assertIsNone(output["connected_versus_original"]["Full40"]["supplied"])
        self.assertIsNone(output["packed_versus_standard"]["connected"]["supplied"])
        change=output["connected_versus_original"]["PackedStorage40"]["supplied"]["common_three_change_percent"]
        self.assertAlmostEqual(change["accuracy_mm"],-20.)
        self.assertAlmostEqual(change["completeness_mm"],10.)
        wrong=scores["PackedStorage40-connected"]["rows"][0]
        wrong["view_permutations"]=list(reversed(wrong["view_permutations"]))+[[4,3,2,1,0]]
        with self.assertRaisesRegex(ValueError,"permutations differ"):
            study.summarize(p,scores)

    def test_weak_shared_tracks_do_not_connect_components(self):
        good = dict(count=40, a_grid=[4,2,2], b_grid=[4,2,2], median_parallax_deg=2)
        edges = {(0,1): good, (1,2):dict(good,count=29), (1,3):dict(good,a_grid=[4,1,4]),
                 (1,4):dict(good,median_parallax_deg=.99), (3,4):good}
        actual=graph.graph(edges,30)
        self.assertEqual(graph.components(range(5),actual), [[0,1],[2],[3,4]])
        self.assertIsNone(graph.best_tree(tuple(range(5)),actual))

    def test_shared_frames_match_by_identity_and_report_only_a_single_common_fit(self):
        old={k:np.arange(5,dtype=float).reshape(5,1) for k in ("images","intrs","extrs","pointclouds","valid_mask")}
        new={k:v[[0,3,4,1,2]].copy() for k,v in old.items()}
        design=dict(original_shared_indices=[0,3,4],shared_indices=[0,1,2])
        study.validate_common(old,new,design)
        new["intrs"][1,0]+=1e-15
        with self.assertRaisesRegex(ValueError,"intrs"):
            study.validate_common(old,new,design)
        distances=np.array([1.,2.,3.,4.])
        mask=np.array([[[True,False]],[[True,True]],[[False,True]]])
        means=study.per_frame(distances,mask,[0,15,20])
        self.assertEqual(means,{"0":1000.,"15":2500.,"20":4000.})
        self.assertEqual((means["0"]+2*means["15"]+means["20"])/4,2500.)
        self.assertIsNone(study.compare(None,{"accuracy_mm":1.0,"completeness_mm":1.0}))

    def test_joint_metric_on_known_similarity_and_a_moving_frame(self):
        # Use the pinned upstream NumPy Umeyama; avoid importing unrelated renderer/torch code on Windows.
        file=study.ROOT/"third_party/TCO/evaluation/mv_recon/utils.py"
        func=next(x for x in ast.parse(file.read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name=="umeyama")
        scope={"np":np}
        exec(compile(ast.Module(body=[func],type_ignores=[]),str(file),"exec"),scope)
        upstream=types.ModuleType("run_experiment")
        upstream.umeyama=scope["umeyama"]
        points=np.random.default_rng(17).normal(size=(3,4,5,3)).astype(np.float32)
        reference=points.astype(float)*1.8+[2,-3,4]
        mask=np.ones((3,4,5),dtype=bool)
        mask[1,0,:]=False
        with patch.dict(sys.modules,{"run_experiment":upstream}):
            exact=study.joint_metric(points,reference,mask,[0,15,20],17,True)
            moving=points.copy()
            moving[1,:,:,0]+=.45
            changed=study.joint_metric(moving,reference,mask,[0,15,20],17,True)
        self.assertEqual(exact["valid_pixels"],55)
        for k in study.ERRORS:
            self.assertLess(exact[k],.001)
            self.assertGreater(changed[k],20)
            by_frame=changed["per_frame_against_common_union"]
            pooled=sum(v["valid_pixels"]*v[k] for v in by_frame.values())/55
            self.assertAlmostEqual(pooled,changed[k],places=10)


if __name__=="__main__":
    unittest.main()
