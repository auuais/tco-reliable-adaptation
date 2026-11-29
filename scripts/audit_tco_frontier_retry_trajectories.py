"""Measure divergence in logged losses across two actual ordinary TCO attempts at the same seed."""
import argparse
import re
from unittest.mock import patch

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PUBLIC, gpu, screen


def trajectory(path):
    rows={}
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        if not re.fullmatch(r'\s*\d+\s*(?:\|\s*[+-]?(?:\d+\.?\d*|\.\d+)\s*){7}',line):
            continue
        fields=line.split('|')
        step=int(fields[0]); values=[float(value) for value in fields[1:]]
        if step in rows:
            raise ValueError('Duplicate update in the training log')
        rows[step]=dict(zip(('pose_rotation','pose_translation','intrinsics','depth','multiview','redundancy','total'),values))
    if list(rows)!=list(range(len(rows))) or not rows:
        raise ValueError('Expected a contiguous sequence of printed training losses')
    return rows


def audit(job):
    with patch.object(gpu,'PRIVATE',screen.PRIVATE):
        attempts=gpu.terminal_rows(job)
    if job['arm']!='Full10' or len(attempts)!=2:
        raise ValueError('Expected the two sealed attempts at one ordinary Full10 job')
    starts=[read(path/'start.json') for path,_ in attempts]
    for key in ('image','registration_sha256','worker_sha256'):
        if starts[0][key]!=starts[1][key]:
            raise ValueError('Execution identity differs: '+key)
    if starts[0]['device'].split(', ')[:3]!=starts[1]['device'].split(', ')[:3]:
        raise ValueError('GPU model, driver, or physical capacity changed')
    observations=[trajectory(path/'stdout.log') for path,_ in attempts]
    keys=sorted(set(observations[0])&set(observations[1]))
    return dict(id=job['id'],seed=job['seed'],room=job['room'],frames=job['frames'],input_sha256=job['input_sha256'],
                registration_sha256=starts[0]['registration_sha256'],worker_sha256=starts[0]['worker_sha256'],
                attempts=[dict(attempt=t['attempt'],status=t['status'],terminal_sha256=sha(p/'terminal.json'),
                               stdout_sha256=sha(p/'stdout.log'),logged_steps=len(obs),
                               initial_device_and_load=s['device'],run_git=s['git'])
                          for (p,t),obs,s in zip(attempts,observations,starts)],
                overlap=[dict(step=k,first=observations[0][k],second=observations[1][k]) for k in keys],
                first_difference_at_printed_precision=next((k for k in keys if observations[0][k]!=observations[1][k]),None),
                note='Descriptive within-method check using printed training losses from registered retries at identical settings. A timed-out partial trajectory does not yield a terminal reconstruction error. These observations do not localize the component that first diverged.',rental_compute_usd=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('id'); args=parser.parse_args()
    job,=[j for j in read(screen.LEDGER)['jobs'] if j['id']==args.id]
    result=audit(job)
    seal(PUBLIC/('retry_trace_'+job['id']+'.json'),result)
    print('First printed loss divergence:',result['first_difference_at_printed_precision'],'of',len(result['overlap']),'overlapping steps')
