"""Publish completed 40-update pairs in isolated CPU scoring windows on the local machine."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import os
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera_local as gpu
import run_profiled_d1_local as locking
import run_tco_final_ln_local as host
import score_tco_fixed_camera as scoring
import score_tco_frontier_confirmation_independent as open3d_scoring
from report_tco_frontier_forty_pairs import ARMS,SEEDS,summarize
from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT,read,seal,sha
from tco_frontier_depth_storage_clean import quiescent
from tco_frontier_stage1_gpu import PACKETS
from run_tco_frontier_40step_amended import POLICY, verified_policy


REGISTER=ROOT/'manifests/tco_frontier_40step_jobs.json'
PRIVATE=ROOT/'reports/tco_frontier_v1/forty_step'
PUBLIC=ROOT/'results/tco_frontier_v1/forty_step'
MATCH=('dataset','room','seed','steps','frames','raster','input_sha256','input_file_sha256','reference_sha256','reference_file_sha256')


def registered_pairs(reg):
    groups=defaultdict(dict)
    for j in reg['jobs']:
        if j['arm'] not in ARMS or j['phase']!='clean':
            continue
        key=(j['dataset'],j['room'],j['seed'])
        if (j['steps']!=40 or len(j['frames'])!=5 or j['seed'] not in SEEDS or j['arm'] in groups[key]
                or j['batch']!=('pilot' if j['seed']==17 else 'replication')):
            raise ValueError('Invalid registered forty-step case')
        groups[key][j['arm']]=j
    if len(groups)!=15 or len({(d,r) for d,r,s in groups})!=5:
        raise ValueError('Expected five rooms and three matched seeds each')
    for g in groups.values():
        if set(g)!=set(ARMS) or any(g[ARMS[0]][k]!=g[ARMS[1]][k] for k in MATCH):
            raise ValueError('Unmatched forty-step room/seed packet')
    return list(groups.values())


def terminal_only(job,policy):
    locations=gpu.attempts(job)
    if not locations or not (locations[-1]/'terminal.json').is_file():
        return False
    # Do not open any prediction or score from an incompletely paired room.
    last=read(locations[-1]/'terminal.json')
    if last['id']!=job['id'] or not last['stopped'] or last['attempt']!=len(locations) or len(locations)>policy['max_attempts']:
        raise ValueError('Malformed registered attempt status')
    return last['status'] not in policy['retry_statuses'] or len(locations)==policy['max_attempts']


def public_job(job,rows,limits):
    attempts=gpu.terminal_rows(job)
    folder,last=attempts[-1]
    history=[]
    for path,t in attempts:
        start=read(path/'start.json')
        if (start['registration_sha256']!=sha(REGISTER) or start['worker_sha256']!=job['model_worker_sha256']
                or start['timeout_seconds']!=limits[job['id']] or t['rental_compute_usd']!=0 or start['rental_compute_usd']!=0
                or 'NVIDIA GeForce RTX 3080' not in start['device']):
            raise ValueError('Model worker did not use the committed local forty-step run')
        history.append(dict(status=t['status'],attempt=t['attempt'],wall_seconds=t['wall_seconds'],terminal_sha256=sha(path/'terminal.json'),
                            start_sha256=sha(path/'start.json'),watchdog_seconds=start['timeout_seconds'],worker_sha256=start['worker_sha256']))
    merged=dict(id=job['id'],attempts=history,input_file_sha256=job['input_file_sha256'],reference_file_sha256=job['reference_file_sha256'],
                paired_preset_sha256=job['paired_preset_sha256'],original_10_id=job['original_10_id'],
                effective_watchdog_seconds=limits[job['id']],deadline_amendment_sha256=sha(POLICY),
                completed_by_600s_occupied=last['status']=='completed' and sum(a['wall_seconds'] for a in history)<=600)
    if not rows or any(r['status']!=last['status'] for r in rows):
        raise ValueError('Private output and published score status disagree')
    if last['status']!='completed':
        if any(r.get('terminal_sha256')!=history[-1]['terminal_sha256'] for r in rows):
            raise ValueError('Failure does not bind its terminal receipt')
        return [dict(r,**merged) for r in rows]
    rec=read(folder/'model/complete.json'); order=rec['view_permutations']
    if (rec['completed_adam_updates']!=40 or rec['active_counts']!=[384]*40 or len(order)!=40 or
            rec['adam_state_counts']!={'prefix_40':192,'suffix_40':192} or rec['camera_head_calls']!=42
            or rec['cap_mib']!=8960 or any(sorted(p)!=list(range(5)) for p in order)):
        raise ValueError('Run did not complete the registered full-scope 40-update objective')
    source=[p[0] for p in order]
    merged.update(source_order=source,cap_mib=rec['cap_mib'],camera_head_calls=rec['camera_head_calls'],
                  allocation_retries=rec['allocation_retries'],oom_count=rec['oom_count'],host_peak_bytes=rec.get('host_peak_bytes'))
    if job['arm']=='PackedStorage40':
        tape=rec['depth_storage_tapes']
        if len(tape)!=40 or any(t['path'] not in ('compressed','zero','dense_fallback') or
                                t['path']=='compressed' and t['actual']!=[t['forecast']] for t in tape):
            raise ValueError('Incomplete or internally inconsistent signed DPT source receipts')
        merged['depth_source_audit']=[dict(renderer=s,actual=t['actual'],forecast=t['forecast'],path=t['path']) for s,t in zip(source,tape)]
    if any(r['model_receipt_sha256']!=last['complete_sha256'] or r['view_permutations']!=order for r in rows):
        raise ValueError('Shared scorer changed the model receipt or renderer ordering')
    result=[dict(r,**merged) for r in rows]
    audit=PRIVATE/'scores/independent'/(job['id']+'.json')
    if audit.is_file():
        proof=read(audit)
        other={r['readout']:r for r in proof['rows']}
        if proof['receipt_sha256']!=last['complete_sha256'] or set(other)!={r['readout'] for r in result}:
            raise ValueError('Independent scorer used a different model receipt or endpoint inventory')
        for r in result:
            a=other[r['readout']]
            delta=max(abs(a[k]-r[k]) for k in ('accuracy_mm','completeness_mm'))
            if ('independent Open3D' not in a['protocol'] or a['valid_points']!=r['valid_points']
                    or a['emitted_points']!=r['emitted_points'] or delta>1e-4):
                raise ValueError('Separate Open3D nearest-neighbor query disagrees with the primary SciPy geometry')
            r.update(independent_evaluator='Open3D bidirectional point-cloud query after matched upstream Umeyama/ICP',
                     independent_rescore_sha256=sha(audit),independent_rescore_max_abs_mm=delta)
    return result


def score_one_more(reg,prior,jobs,limits):
    # Previous scores can be reused. Retain their immutable model and score identities.
    ids={r['id'] for r in prior['rows']}|{j['id'] for j in jobs}
    selected=[j for j in reg['jobs'] if j['id'] in ids]
    if len(selected)!=len(ids):
        raise ValueError('Existing public pair no longer belongs to the registration')
    def restricted_read(path):
        return dict(reg,jobs=selected) if Path(path)==REGISTER else read(path)
    staging=PRIVATE/'score_work'
    primary=scoring.launch
    original_mount=host.mount
    def exposed_mount(path,destination,*args):
        if destination in ('/fresh/model','/fresh/reference'):
            destination=destination.replace('/fresh/','/prepared/')
        return original_mount(path,destination,*args)
    def launch_endpoints(tasks,independent):
        if not independent:
            return primary(tasks,False)
        verify={t['job']['id']:t for t in tasks}
        for job in selected:
            if job['seed']==17 and job['room'] in ('courtyard','office/seq-02'):
                folder,last=gpu.terminal_rows(job)[-1]
                if last['status']=='completed':
                    verify[job['id']]=dict(job=job,path=folder.relative_to(PRIVATE/'cases').as_posix(),receipt_sha256=last['complete_sha256'])
        with patch.object(host,'mount',exposed_mount):
            open3d_scoring.launch(list(verify.values()),PRIVATE,PACKETS)
    # The outer Windows lock covers this entire interval. The existing scorer's
    # per-container lock may be elided while both first and independent CPU jobs run.
    with patch.multiple(scoring,PRIVATE=PRIVATE,PUBLIC=staging,MANIFEST=REGISTER,STUDY=reg['study'],PREP=PACKETS,read=restricted_read,launch=launch_endpoints),patch.object(locking,'host_lock',nullcontext):
        scoring.release()
    scored=read(staging/'gpu_rows.json')
    table=defaultdict(list)
    for r in scored['rows']:
        table[r['id']].append(r)
    if set(table)!=ids:
        raise ValueError('Scorer returned a missing or unregistered case')
    out=[r for j in selected for r in public_job(j,table[j['id']],limits)]
    old={(r['id'],r['readout']):r for r in prior['rows']}
    for row in out:
        key=row['id'],row['readout']
        if key in old:
            for field in ('status','attempts','model_receipt_sha256','predictions_sha256','readouts_sha256','score_sha256','accuracy_mm','completeness_mm'):
                if old[key].get(field)!=row.get(field):
                    raise ValueError('Previously published observation changed: '+str(key))
    return dict(study=reg['study'],registration_sha256=sha(REGISTER),deadline_amendment_sha256=sha(POLICY),rows=out,rental_compute_usd=0)


def write_milestone(reg,scored):
    pairs=len({(r['dataset'],r['room'],r['seed']) for r in scored['rows']})
    version=PUBLIC/f'pairs_{pairs:02d}.json'
    seal(version,scored)
    report=summarize(reg,scored)
    report.update(scored_pairs=pairs,registration_sha256=sha(REGISTER),gpu_rows_file=version.name,gpu_rows_sha256=sha(version))
    seal(PUBLIC/f'reports_{pairs:02d}.json',report)
    latest=PUBLIC/'gpu_rows.json'
    temp=latest.with_name('gpu_rows.tmp')
    temp.write_bytes(version.read_bytes()); os.replace(temp,latest)
    print('Sealed',pairs,'terminal pairs;',report['by_stage']['pilot']['matched_surfaces'],'matched pilot surfaces; hash',report['gpu_rows_sha256'],flush=True)


def run(action):
    committed(REGISTER,Path(__file__),ROOT/'scripts/report_tco_frontier_forty_pairs.py')
    reg,amendment=verified_policy(); groups=registered_pairs(reg)
    prior=read(PUBLIC/'gpu_rows.json') if (PUBLIC/'gpu_rows.json').is_file() else {'rows':[]}
    if prior['rows'] and prior['registration_sha256']!=sha(REGISTER):
        raise ValueError('Prior release has a different registration')
    seen={r['id'] for r in prior['rows']}
    with patch.object(gpu,'PRIVATE',PRIVATE):
        work=[g for g in groups if not any(j['id'] in seen for j in g.values()) and all(terminal_only(j,reg['evaluation']) for j in g.values())]
        if action=='status' or not work:
            print('Previously released',len(seen)//2,'new terminal pairs',len(work));return
        with locking.host_lock():
            quiescent()
            for group in work:
                prior=score_one_more(reg,prior,list(group.values()),amendment['local_jobs']);write_milestone(reg,prior)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('status','score'))
    run(parser.parse_args().action)
