"""Check mixed-session orchestration without Docker, GPU access or Git mutations."""
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import publish_tco_frontier_3090_session as pub


TAG="a"*32
FORTY="forty_office__seq-02_17_Full40"


class TestMixedRelease(unittest.TestCase):
    def test_three_cases_are_scored_once_and_both_inputs_committed_first(self):
        ids=[*pub.office.IDS,FORTY]
        session=dict(requested_case_ids=ids,transfer_sha256="transfer",
                     collected=[dict(case=i,terminal=dict(status="completed")) for i in ids])
        with TemporaryDirectory() as temp:
            root=Path(temp)
            private,public,extended=root/"private",root/"public",root/"public/extended"
            pub.seal(private/"sessions"/TAG/"session.json",session)
            log=[]
            def script(name,action,*args):
                log.append(action)
                is10=name==pub.OFFICE_SCRIPT
                dst=(public if is10 else extended)/TAG
                chosen=ids[:2] if is10 else ids[2:]
                if action=="import":
                    cases=[dict(id=i,status="completed") if is10 else dict(job={"id":i},remote=dict(status="completed"))
                           for i in chosen]
                    pub.seal(dst/"returned.json",dict(cases=cases,session_sha256=pub.sha(private/"sessions"/TAG/"session.json")))
                elif action=="score":
                    rows=[dict(id=i,status="completed",room="office/seq-02",seed=s,arm="Full10" if is10 else "Full40",
                             readouts={e:dict(accuracy_mm=1.,completeness_mm=2.)
                             for e in (("supplied","native") if is10 else ("starting","final","native"))})
                          for i,s in zip(chosen,(117,1017) if is10 else (17,))]
                    pub.seal(dst/"surface.json",dict(rows=rows,**{("returned_sha256" if is10 else "return_seal_sha256"):pub.sha(dst/"returned.json")}))
                elif action=="compare":
                    pub.seal(dst/"comparison_awaiting_local_scores.json",{"state":"waiting"})
            with ExitStack() as stack:
                for obj,attr,value in ((pub,"ROOT",root),(pub.office,"PRIVATE",private),(pub.office,"PUBLIC",public),
                                       (pub.extra,"PUBLIC",extended),(pub,"run_script",script),
                                       (pub,"publish",lambda *args:log.append("publish"))):
                    stack.enter_context(patch.object(obj,attr,value))
                stack.enter_context(patch.object(pub.subprocess,"run"))
                pub.main(TAG)
                self.assertEqual(log[:5],["import","import","publish","score","score"])
                report=pub.read(public/"session_reports"/(TAG+".json"))
                self.assertEqual([r["id"] for r in report["cases"]],ids)
                log.clear()
                pub.main(TAG)
                self.assertNotIn("score",log)

    def test_partial_returns_and_malformed_sessions(self):
        expected=pub.check_return(dict(session_sha256="s",cases=[dict(job=dict(id=FORTY),remote=dict(status="no_collected_terminal"))]),
                                  pub.EXTENDED_SCRIPT,[FORTY],{},"s")
        self.assertEqual(expected,{FORTY:"no_collected_terminal"})
        with self.assertRaises(ValueError):
            pub.check_surface(dict(return_seal_sha256="x",rows=[dict(id=FORTY,status="completed",readouts={})]),
                              pub.EXTENDED_SCRIPT,"x",expected)
        for ids in ([pub.office.IDS[0],FORTY], [FORTY,FORTY]):
            with self.assertRaises(ValueError):
                pub.routes(dict(requested_case_ids=ids,collected=[]),TAG)


if __name__=="__main__":
    unittest.main()
