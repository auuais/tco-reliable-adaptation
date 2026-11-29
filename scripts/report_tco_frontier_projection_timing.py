"""Describe exposed same-update timing with the allocator and failed attempts visible."""
import argparse
from collections import defaultdict
from statistics import mean, median

from report_tco_fixed_camera_cache import require, room_key, signature
from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_stage import PUBLIC, REGISTER, screen
from tco_frontier_score_snapshot import snapshot


def summarize(pairs):
    by_room = defaultdict(list)
    for pair in pairs:
        by_room[pair['room']].append(pair)
    if not pairs:
        return dict(pairs=0, rooms=0, metrics={})
    metrics = {}
    for measure in ('scene_seconds', 'cold_seconds', 'all_attempt_wall_seconds', 'peak_allocated_bytes'):
        ratios = []
        for observations in by_room.values():
            ratios.append(median(p['candidate'][measure] for p in observations)
                          / median(p['control'][measure] for p in observations))
        metrics[measure] = dict(equal_room_ratio=mean(ratios), equal_room_percent_change=100 * (mean(ratios)-1))
    return dict(pairs=len(pairs), rooms=len(by_room), metrics=metrics)


def analyze(control, candidate, seeds):
    require(control['registration_sha256']==sha(screen.LEDGER), 'Ordinary registration hash changed')
    require(candidate['registration_sha256']==sha(REGISTER), 'Packed registration hash changed')
    rows = {}
    for source,arm in ((control,'Full10'), (candidate,'PackedDirect10')):
        chosen = [r for r in source['rows'] if r['arm']==arm and r['seed'] in seeds and r['status']=='completed' and r['readout']=='supplied']
        rows[arm] = {(room_key(r),r['seed']): r for r in chosen}
        require(len(rows[arm])==len(chosen), 'Duplicate supplied-camera run')
    pairs = []
    missing = []
    for room in sorted({room_key(j) for j in read(screen.LEDGER)['jobs']}):
        for seed in seeds:
            pair = dict(room=room,seed=seed)
            left = rows['PackedDirect10'].get((room,seed))
            right = rows['Full10'].get((room,seed))
            if left is None or right is None:
                missing.append(dict(room=room, seed=seed, candidate=left is not None, control=right is not None))
                continue
            require(signature(left)==signature(right) and left['view_permutations']==right['view_permutations'], 'Unmatched model inputs or reference')
            for name,r in (('candidate',left),('control',right)):
                attempts = r['attempts']
                require(attempts[-1]['status']=='completed' and not any(a['status']=='completed' for a in attempts[:-1]), 'Invalid attempt series')
                pair[name] = {k:r[k] for k in ('id','scene_seconds','cold_seconds','peak_allocated_bytes','allocation_retries','oom_count')}
                pair[name].update(attempt_status=[a['status'] for a in attempts],
                                  all_attempt_wall_seconds=sum(a['wall_seconds'] for a in attempts))
            pair['both_retry_free'] = all(p['allocation_retries']==0 and p['oom_count']==0 and len(p['attempt_status'])==1 for p in (pair['candidate'],pair['control']))
            pairs.append(pair)
    return dict(interpretation='Descriptive sensitivity analysis of the registered exposed runs. Each stratum uses per-room medians across present pairs followed by an equal-room mean of candidate/control ratios. The retry-free composition can differ from all pairs.',
                elapsed_definition='all_attempt_wall_seconds adds complete recorded host wall time of every attempt in that case, including prior timeouts. It covers container launch and teardown and excludes CPU scoring.',
                seeds=seeds,missing=missing,rows=pairs,all=summarize(pairs),
                both_retry_free=summarize([p for p in pairs if p['both_retry_free']]),
                any_retry_or_prior_failure=summarize([p for p in pairs if not p['both_retry_free']]),rental_compute_usd=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', choices=('pilot','replication'))
    parser.add_argument('--allow-missing',action='store_true',help='Publish conditional timing for available pairs and the full missing-pair inventory under a separate filename.')
    args=parser.parse_args()
    control=screen.PUBLIC/'stage1_gpu/gpu_rows.json'
    candidate=PUBLIC/'gpu_rows.json'
    suffix='_available_pairs' if args.allow_missing else ''
    target=PUBLIC/('timing_'+args.batch+suffix+'.json')
    prior=read(target) if target.exists() else {}
    ctl,ch=snapshot(control,prior.get('control_sha256'))
    packed,ph=snapshot(candidate,prior.get('candidate_sha256'))
    result=analyze(ctl,packed,[17] if args.batch=='pilot' else list(screen.SEEDS))
    if result['missing'] and not args.allow_missing:
        raise SystemExit(f"Missing {len(result['missing'])} registered pairs for {args.batch}")
    result.update(control_sha256=ch,candidate_sha256=ph)
    if args.allow_missing:
        result.update(complete_coverage=not result['missing'],conditional_on_both_methods_producing_a_surface=True)
    seal(target,result)
    for k in ('all','both_retry_free','any_retry_or_prior_failure'):
        print(k,result[k])
