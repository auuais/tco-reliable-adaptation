"""Synthetic tests for frozen equal-update pairing, missing surfaces, scoring blindness, and gates."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import score_tco_frontier_forty_pairs as stage
import run_tco_frontier_40step_amended as amendment
from report_tco_frontier_forty_pairs import ARMS,SEEDS,summarize
from tco_final_ln_protocol import seal


def ledger():
    jobs=[]
    for seed in SEEDS:
        for room in ('A','B','C','D','E'):
            for arm in ARMS:
                jobs.append(dict(id=f'{room}_{seed}_{arm}',slug=room,dataset='d',room=room,seed=seed,arm=arm,phase='clean',batch='pilot' if seed==17 else 'replication',
                                 steps=40,frames=list(range(5)),input_sha256='p'+room,reference_sha256='r'+room,
                                 input_file_sha256='q'+room,reference_file_sha256='s'+room,raster=[128,160]))
    return dict(jobs=jobs,evaluation=dict(max_attempts=2,retry_statuses=['timeout']))


def output(job,failed=False):
    a=job['arm']==ARMS[1]; status='timeout' if failed else 'completed'
    history=[dict(status=status,wall_seconds=123.,watchdog_seconds=3600 if job['room']=='A' and job['seed']==17 else 600)]
    if failed:
        return [dict(job,status=status,attempts=history,readout='native')]
    measurements=dict(accuracy_mm=9. if a else 10.,completeness_mm=20.5 if a else 20.,scene_seconds=10 if a else 20,
                      cold_seconds=20 if a else 30,peak_allocated_bytes=70 if a else 100,peak_reserved_bytes=90 if a else 120,
                      valid_points=100,completed_adam_updates=40,allocation_retries=0,oom_count=0,
                      source_order=[0]*40,view_permutations=[list(range(5))]*40,model_receipt_sha256=job['id'])
    return [dict(job,status=status,attempts=history,readout=end,**measurements) for end in ('native','supplied')]


class FortyPairs(unittest.TestCase):
    def test_registration_and_coverage(self):
        reg=ledger();self.assertEqual(len(stage.registered_pairs(reg)),15)
        changed=copy.deepcopy(reg);changed['jobs'][1]['input_file_sha256']='x'
        with self.assertRaisesRegex(ValueError,'Unmatched'):
            stage.registered_pairs(changed)
        records=[r for j in reg['jobs'][:10] for r in output(j)]
        report=summarize(reg,dict(rows=records),draws=50)
        self.assertTrue(report['by_stage']['pilot']['quality_resource_point_gate'])
        self.assertIsNone(report['by_stage']['three_seeds']['quality_resource_point_gate'])
        self.assertAlmostEqual(report['by_stage']['pilot']['comparisons']['supplied']['metrics']['accuracy_mm']['ratio'],.9)
        self.assertEqual(report['pair_details'][0]['comparisons']['native']['completeness_mm']['control'],20.)

    def test_failed_pairs_stay_visible_without_geometry(self):
        reg=ledger(); rows=[r for j in reg['jobs'] for r in output(j,failed=j['id']=='A_17_Full40')]
        rep=summarize(reg,dict(rows=rows),draws=30); final=rep['by_stage']['three_seeds']
        self.assertTrue(final['all_slots_terminal']);self.assertEqual(final['matched_surfaces'],14)
        self.assertIsNone(final['quality_resource_point_gate']);self.assertEqual(final['comparisons']['supplied']['complete'],4)
        bad=next(x for x in rep['pair_details'] if x['room']=='d/A' and x['seed']==17)
        self.assertEqual(bad['comparisons'],{});self.assertEqual(bad['arms']['Full40']['endpoints'],{})
        self.assertEqual(bad['arms']['Full40']['wall_seconds'],123.)
        self.assertEqual(final['available_paired_seeds']['d/A'],[117,1017])

    def test_unpaired_or_changed_source_schedule_refused(self):
        reg=ledger();r=output(reg['jobs'][0]);s=output(reg['jobs'][1]);
        with self.assertRaisesRegex(ValueError,'unpaired'):
            summarize(reg,dict(rows=r),draws=10)
        s[0]['source_order']=[2]*40
        with self.assertRaisesRegex(ValueError,'Mismatched'):
            summarize(reg,dict(rows=r+s),draws=10)

    def test_mixed_opportunities_record_occupancy_and_common_deadline(self):
        reg=ledger(); rows=[r for j in reg['jobs'][:10] for r in output(j)]
        for r in rows:
            if r['room']=='A' and r['arm']=='Full40':
                r['attempts'][0]['wall_seconds']=701.
        out=summarize(reg,dict(rows=rows),draws=20)['by_stage']['pilot']
        self.assertEqual(out['matched_surfaces'],5)
        self.assertEqual(len(out['matched_by_600s_seeds']),4)
        self.assertTrue(out['attempt_costs']['Full40']['by_effective_watchdog']['3600']['completed'])
        self.assertEqual(out['attempt_costs']['Full40']['by_effective_watchdog']['3600']['completed_by_600s_occupied'],0)
        for r in rows:
            if r['room']=='A' and r['arm']=='PackedStorage40':
                r['attempts'][0]['watchdog_seconds']=600
        with self.assertRaisesRegex(ValueError,'unequal deadlines'):
            summarize(reg,dict(rows=rows),draws=20)

    def test_probe_reads_no_models_and_waits_for_the_last_permitted_attempt(self):
        reg=ledger();j=reg['jobs'][0]
        with tempfile.TemporaryDirectory() as folder,patch.object(stage.gpu,'PRIVATE',Path(folder)),patch.object(stage.gpu,'terminal_rows',side_effect=AssertionError('model receipt inspected prematurely')):
            p=Path(folder)/'cases'/j['id']
            self.assertFalse(stage.terminal_only(j,reg['evaluation']))
            for n in (1,2):
                path=p/f'attempt{n:02d}';path.mkdir(parents=True)
                self.assertFalse(stage.terminal_only(j,reg['evaluation']))
                seal(path/'terminal.json',dict(id=j['id'],attempt=n,status='timeout',stopped=True))
                self.assertEqual(stage.terminal_only(j,reg['evaluation']),n==2)

    def test_amended_worker_counts_container_setup_without_changing_job_or_model(self):
        job={'id':'second'}; reg={'evaluation':{'watchdog_seconds':3600,'max_attempts':1,'retry_statuses':[]}}
        calls=[]
        def fake_worker(j,settings):
            self.assertIs(j,job)
            self.assertEqual(settings['evaluation']['watchdog_seconds'],600)
            amendment.subprocess.check_output(amendment.base.gpu.DOCKER+['create','fixture'])
            amendment.subprocess.run(amendment.base.gpu.DOCKER+['start','--attach','fixture'],timeout=600)
            return 'completed'
        with patch.object(amendment,'ORIGINAL_LAUNCH',fake_worker),patch.object(amendment.time,'monotonic',side_effect=[31.,43.5]),patch.object(amendment.subprocess,'check_output',return_value=b'fixture'),patch.object(amendment.subprocess,'run',side_effect=lambda *a,**kw:calls.append(kw['timeout'])):
            self.assertEqual(amendment.launch_short(job,reg,{'local_jobs':{'second':600}}),'completed')
        self.assertEqual(calls,[587.5]); self.assertEqual(reg['evaluation']['watchdog_seconds'],3600)


if __name__=='__main__':
    unittest.main()
