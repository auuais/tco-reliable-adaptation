"""Apply the prospective 600-second local opportunity to the original paired forty-update jobs."""
import argparse
import subprocess
import time
from unittest.mock import patch

import run_tco_frontier_40step as base
from tco_final_ln_protocol import ROOT,read,seal,sha


POLICY=ROOT/'manifests/tco_frontier_40step_deadline_amendment_v1.json'
ORIGINAL=3600
SHORT=600


def plan(reg):
    jobs=reg['jobs']
    if len(jobs)!=30 or reg['evaluation']!={'watchdog_seconds':ORIGINAL,'max_attempts':1,'retry_statuses':[]}:
        raise ValueError('Unexpected original roster or attempt policy')
    if {(j['room'],j['seed']) for j in jobs[:2]}!={('courtyard',17)}:
        raise ValueError('Retained first pair differs from Courtyard seed 17')
    limits={j['id']:ORIGINAL if i<2 else SHORT for i,j in enumerate(jobs)}
    for i in range(0,len(jobs),2):
        a,b=jobs[i:i+2]
        if (a['room'],a['seed'],limits[a['id']])!=(b['room'],b['seed'],limits[b['id']]) or {a['arm'],b['arm']}!=set(base.ARMS):
            raise ValueError('Comparators in the same pair must have identical time limits')
    return dict(study=reg['study'],original_registration_sha256=sha(base.REGISTER),amendment_launcher_sha256=sha(__file__),
                original_watchdog_seconds=ORIGINAL,amended_watchdog_seconds=SHORT,attempts_per_job=1,
                local_jobs=limits,reason='The requested compute budget changes prospectively after the already-started first pair. All model parameters, update counts, packets, seeds, ordering and scores remain those of the original registration.',
                effective_clock='The first two jobs retain their original 3600-second opportunity. For jobs 3–30, subtract fresh-container creation and validation time from 600 seconds before attaching the GPU worker. Actual occupied host wall includes termination, evidence capture and cleanup and is reported even if this adds overhead beyond the nominal allowance.',
                comparison='Report the as-run local deadline for every attempt. Separately count first-pair deliveries by the common 600-second occupied-wall criterion. Missing surfaces remain missing. Any different-device continuation is a separate experiment.',rental_compute_usd=0)


def verified_policy():
    reg=base.verify()
    base.committed(POLICY,ROOT/'scripts/run_tco_frontier_40step_amended.py')
    record=read(POLICY)
    if record!=plan(reg):
        raise ValueError('The original case identities or signed deadline amendment changed')
    return reg,record


def launch_short(job,reg,policy):
    budget=policy['local_jobs'][job['id']]
    if budget!=SHORT:
        raise ValueError('The already-started first pair must finish with its original allowance')
    amended=dict(reg,evaluation=dict(reg['evaluation'],watchdog_seconds=budget))
    original_check=subprocess.check_output
    original_run=subprocess.run
    occupied=[]
    def check(args,*pos,**kwargs):
        if 'create' in args and base.gpu.DOCKER==list(args[:len(base.gpu.DOCKER)]):
            if occupied:
                raise ValueError('More than one new container in a single registered attempt')
            occupied.append(time.monotonic())
        return original_check(args,*pos,**kwargs)
    def run(args,*pos,**kwargs):
        if list(args[:len(base.gpu.DOCKER)+2])==base.gpu.DOCKER+['start','--attach']:
            if len(occupied)!=1 or kwargs.get('timeout')!=budget:
                raise ValueError('Cannot enforce the one occupied-worker opportunity')
            remaining=budget-(time.monotonic()-occupied[0])
            if remaining<=0:
                raise subprocess.TimeoutExpired(args,timeout=budget)
            kwargs['timeout']=remaining
        return original_run(args,*pos,**kwargs)
    with patch.object(subprocess,'check_output',check),patch.object(subprocess,'run',run):
        return ORIGINAL_LAUNCH(job,amended)


ORIGINAL_LAUNCH=base.gpu.launch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','verify','run'))
    parser.add_argument('--batch',choices=('pilot','replication')); parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.action=='register':
        reg=base.verify()
        if any((base.PRIVATE/'cases'/j['id']).exists() for j in reg['jobs'][2:]):
            raise RuntimeError('Cannot prospectively register after the second pair starts')
        seal(POLICY,plan(reg));return
    reg,policy=verified_policy()
    if args.action=='verify':
        print('Verified two original 3600s opportunities and 28 prospective 600s opportunities.');return
    if args.limit is not None and args.limit<1:
        parser.error('A finite job limit must be positive')
    with patch.multiple(base.gpu,MANIFEST=base.REGISTER,PRIVATE=base.PRIVATE,STUDY=base.STUDY,PREP=base.first.PACKETS,WORKER=base.WORKER),patch.object(base.gpu,'launch',lambda j,r:launch_short(j,r,policy)):
        base.run(reg,args.limit,args.batch)


if __name__=='__main__':
    main()
