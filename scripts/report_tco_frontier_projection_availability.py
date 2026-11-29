"""Separate delivery under the original deadline from conditional reconstruction accuracy."""
import argparse
from collections import defaultdict

from report_tco_fixed_camera_cache import ERRORS, RESOURCES, add, comparison, room_key, signature
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PUBLIC, REGISTER, screen
from tco_frontier_score_snapshot import snapshot


def analysis(controls,candidates,arm_name='PackedDirect10',registry=REGISTER):
    if controls['registration_sha256']!=sha(screen.LEDGER) or candidates['registration_sha256']!=sha(registry):
        raise ValueError('Unrecognized registration hash')
    rooms=sorted({room_key(j) for j in read(screen.LEDGER)['jobs']})
    slots={(r,s) for r in rooms for s in screen.SEEDS}
    rows={}; index={}
    for arm,source in ((arm_name,candidates),('Full10',controls)):
        status={}
        for row in source['rows']:
            if row['arm']!=arm or row['phase']!='clean' or row['readout'] not in ('native','supplied'):
                continue
            key=(room_key(row),row['seed'])
            if key not in slots or (key in status and status[key]!=row['status']):
                raise ValueError('Unexpected slot or competing terminal statuses')
            status[key]=row['status']
            if row['status']=='completed':
                add(index,row,row['readout'])
        if set(status)!=slots or any(v=='pending' for v in status.values()):
            raise ValueError('Wait for a terminal outcome in every registered slot')
        rows[arm]=status
    available=defaultdict(list); missing=[]
    for room,seed in sorted(slots):
        k=room,seed
        if all(rows[a][k]=='completed' for a in rows):
            a=index[(room,arm_name+'/supplied',seed)]; b=index[(room,'Full10/supplied',seed)]
            if signature(a)!=signature(b) or a['view_permutations']!=b['view_permutations']:
                raise ValueError('Matched inputs, scoring support or view order differs')
            available[room].append(seed)
        else:
            missing.append(dict(room=room,seed=seed,outcomes={arm:v[k] for arm,v in rows.items()}))
    summaries={}
    for endpoint in ('native','supplied'):
        summaries[endpoint]=comparison(index,available,arm_name+'/'+endpoint,'Full10/'+endpoint,metrics=ERRORS+RESOURCES)
    return dict(original_registered_pairs=len(slots),matched_observed_pairs=sum(map(len,available.values())),
                all_registered_pairs_have_geometry=not missing,missing=missing,
                completion_per_arm={k:sum(status=='completed' for status in v.values()) for k,v in rows.items()},
                conditional_estimates=summaries,per_room_observed_seeds=dict(available),rental_compute_usd=0,
                interpretation='The quality and timing comparisons use only pairs where both methods returned surfaces under the original deadline. Within each room medians use its available matched seeds. Missing ordinary or candidate surfaces are visible and never contribute a fabricated accuracy error. A conditional quality estimate does not pass the complete-coverage gate.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compound', action='store_true')
    if parser.parse_args().compound:
        from tco_frontier_depth_storage_stage import PUBLIC as folder, REGISTER as registry
        arm_name='PackedStorage10'
    else:
        folder,registry,arm_name=PUBLIC,REGISTER,'PackedDirect10'
    controls=screen.PUBLIC/'stage1_gpu/gpu_rows.json'
    candidate=folder/'gpu_rows.json'
    target=folder/'replication_deadline_availability.json'
    prior=read(target) if target.exists() else {}
    c,ch=snapshot(controls,prior.get('control_sha256'))
    p,ph=snapshot(candidate,prior.get('candidate_sha256'))
    result=analysis(c,p,arm_name,registry)
    result.update(control_sha256=ch,candidate_sha256=ph)
    seal(target,result)
    print(result['completion_per_arm'],result['matched_observed_pairs'],'of',result['original_registered_pairs'],'matched pairs')
