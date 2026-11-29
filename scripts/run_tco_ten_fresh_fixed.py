"""Independent fixed-candidate TEN-only queue, reusing historical workers and escrow."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time
from unittest.mock import patch
import numpy as np
import lock_tco_frontier_confirmation as old
import run_tco_frontier_confirmation as fresh
import run_tco_fixed_camera_local as gpu
from tco_final_ln_protocol import ROOT,read,seal,sha

STUDY='tco_ten_fresh_fixed_v1'
REGISTER=ROOT/'manifests'/f'{STUDY}.json'
PUBLIC=ROOT/'results'/STUDY
PRIVATE=ROOT/'reports'/STUDY
PREP=old.PREP
ARMS=('Full10','PackedStorage10')
SEEDS=(7,77,777)
CODE=Path(__file__).resolve()

def jobs(rooms):
    # Preserve the pre-existing cohort order and seed triplet; alternate arm order.
    out=[]
    for cohort,values in rooms.items():
        for n,room in enumerate(values):
            for s,seed in enumerate(SEEDS):
                for arm in (ARMS if (n+s)%2==0 else ARMS[::-1]):
                    out.append(dict(room,id=f'tenfresh_{room["slug"]}_{seed}_{arm}',cohort=cohort,
                                    batch='fresh',phase='fresh',profile='clean',arm=arm,seed=seed,steps=10))
    return out

def absence():
    # Geometry/intake audits are expected; scientific model/score directories are not.
    paths=[old.PRIVATE,old.PUBLIC,PRIVATE,PUBLIC]
    unexpected=[]
    for folder in paths:
        if folder.exists():
            unexpected.extend(str(p.relative_to(ROOT)) for p in folder.rglob('*') if p.is_file() and
                              p.name not in ('PAUSE','preflight.json'))
    old.need(not unexpected,'Fresh scientific artifacts already exist: '+str(unexpected[:10]))
    return dict(checked_directories=[str(p.relative_to(ROOT)) for p in paths],scientific_artifacts=[])

def register():
    old.need(not REGISTER.exists(),'Registration is immutable once written')
    a=absence()
    rooms={k:read(p)['rooms'] for k,p in old.COHORTS.items()}
    old.need(all(len(v)==6 for v in rooms.values()),'Expected frozen six plus six')
    pins=old.pins()
    pins[str(CODE.relative_to(ROOT)).replace('\\','/')]=sha(CODE)
    baseline=read(old.screen.LEDGER)
    seal(REGISTER,dict(study=STUDY,selected='PackedStorage10/supplied',seeds=list(SEEDS),rooms=rooms,jobs=jobs(rooms),
        runtime=baseline['runtime'],evaluation=dict(watchdog_seconds=600,max_attempts=1,retry_statuses=[]),pins=pins,
        origin='Independent direct test of the named ten-step candidate after user abandoned forty-step testing; old nomination gates and studies remain intact.',
        primary='Full10 versus PackedStorage10; supplied cameras/intrinsics with each own FINAL depth scale. Native separately. No scale selection.',
        matching='Same five images, calibration, seed, LR0.0003, rank4 alpha16, all384 LoRA tensors, ten actual Adam updates, historical numerical workers.',
        deadline='One 600s occupied opportunity per fresh process. Subtract creation/validation time and reserve30s teardown before attach; record actual occupancy, teardown overrun and missing geometry. No retries.',
        order='Frozen publisher packet roster order, seeds7/77/777; alternating arm order by room index plus seed index. First two jobs are feasibility only, without scoring or outcome-based changes.',
        escrow='All72 model jobs on both cohorts must be terminal and the global prediction hash manifest committed before any reference-bearing score. Model containers mount only checkpoint, one model packet, owned case and code/cache.',
        inference='Separate datasets, equal-site medians over paired seeds, paired10000 bootstrap seed20261129; both mean/upper error ratios<=1.05 and lower warm runtime/live peak. Missing endpoints prohibit full-cohort success. Report native and supplied, cold/occupied, retries, allocated/reserved separately.',
        no_rental=True,quota='No model launch when remaining weekly quota <=1%; explicit lead go required before first launch.',
        initial_absence=a,rental_compute_usd=0))

@contextmanager
def workspace():
    with patch.multiple(fresh,PRIVATE=PRIVATE,PUBLIC=PUBLIC,ROSTER=REGISTER,NOMINEE=REGISTER,PREP=PREP,
                        STUDY=STUDY,GLOBAL_SEAL=PUBLIC/'sealed_model_predictions.json',ROWS=PUBLIC/'fresh_rows.json'):
        with fresh.workspace(): yield

def verify():
    r=read(REGISTER)
    old.need(r['jobs']==jobs(r['rooms']) and len(r['jobs'])==72,'TEN-only roster changed')
    old.need(all(j['steps']==10 and j['arm'] in ARMS for j in r['jobs']),'Non-ten arm')
    for path,h in r['pins'].items(): old.need(sha(ROOT/path)==h,'Dependency changed: '+path)
    for values in r['rooms'].values():
        for room in values:
            for role,key in [('model','input_file_sha256'),('reference','reference_file_sha256')]:
                file=PREP/role/(room['slug']+'.npz')
                old.need(sha(file)==room[key],'Packet changed: '+str(file))
                if role=='model':
                    with np.load(file,allow_pickle=False) as f:
                        old.need(set(f.files)=={'images','extrs','intrs'},'Reference leaked into model packet')
    with workspace(): runtime=gpu.verify_runtime(r)
    return r,runtime

def bounded_launch(job,r):
    original_check,original_run=subprocess.check_output,subprocess.run
    occupied=[]; attach=[]
    def check(args,*pos,**kw):
        if list(args[:len(gpu.DOCKER)])==gpu.DOCKER and 'create' in args:
            old.need(not occupied,'Multiple creates in one attempt');occupied.append(time.monotonic())
        return original_check(args,*pos,**kw)
    def run(args,*pos,**kw):
        if list(args[:len(gpu.DOCKER)+2])==gpu.DOCKER+['start','--attach']:
            old.need(len(occupied)==1,'Missing occupied clock')
            remaining=600-(time.monotonic()-occupied[0])-30
            if remaining<=0: raise subprocess.TimeoutExpired(args,600)
            kw['timeout']=remaining;attach.append(dict(timeout_seconds=remaining))
        return original_run(args,*pos,**kw)
    with patch.object(subprocess,'check_output',check),patch.object(subprocess,'run',run):
        status=gpu.launch(job,r)
    if occupied:
        wall=time.monotonic()-occupied[0]
        seal(PRIVATE/'occupied'/(job['id']+'.json'),dict(id=job['id'],occupied_seconds=wall,
             delivered_within_600s=status=='completed' and wall<=600,overrun_seconds=max(0,wall-600),
             cleanup_reserve_seconds=30,attach=attach,status=status,rental_compute_usd=0))
    return status

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('register','verify','run','seal','score'))
    p.add_argument('--limit',type=int,default=2)
    p.add_argument('--lead-go',action='store_true')
    p.add_argument('--quota-remaining-percent',type=float)
    args=p.parse_args()
    if args.action=='register': register();return
    r,runtime=verify()
    if args.action=='verify':
        seal(PUBLIC/'preflight.json',dict(registration_sha256=sha(REGISTER),runtime=runtime,
             model_packets=12,reference_packets=12,jobs=72,first_pair=[j['id'] for j in r['jobs'][:2]],
             model_launches=0,scoring_launches=0,rental_compute_usd=0))
        print('Verified72 TEN-only jobs,12 isolated model/reference packet pairs; no model launched.');return
    old.committed(REGISTER,CODE,*[ROOT/s for s in r['pins']])
    with workspace():
        if args.action=='seal': fresh.seal_predictions(r);return
        if args.action=='score': fresh.score(r);return
        old.need(args.lead_go and args.quota_remaining_percent is not None and args.quota_remaining_percent>1,
                 'Explicit lead go and remaining weekly quota >1% required')
        old.need(args.limit>0,'Positive finite limit required')
        count=0
        with fresh.host_lock():
            for job in r['jobs']:
                if (PRIVATE/'PAUSE').exists() or count>=args.limit: break
                if gpu.terminal_rows(job): continue
                state=fresh.observe_quiet()
                seal(PRIVATE/'quiet'/(job['id']+'_1.json'),dict(checked=True,**state,
                     checkpoint_sha256=runtime['checkpoint_sha256'],worker_sha256=sha(ROOT/old.WORKERS[job['arm']]),roster_sha256=sha(REGISTER)))
                with patch.object(gpu,'WORKER',ROOT/old.WORKERS[job['arm']]): status=bounded_launch(job,r)
                count+=1
                if status not in ('completed','timeout','oom'): raise RuntimeError('Inspect systematic failure: '+job['id'])

if __name__=='__main__': main()
