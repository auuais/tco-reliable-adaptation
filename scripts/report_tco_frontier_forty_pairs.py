"""Analyze immutable, terminal equal-40-update pairs against standard TCO."""
from collections import defaultdict

from report_tco_fixed_camera_cache import ERRORS,RESOURCES,add,comparison,room_key,signature


ARMS=('Full40','PackedStorage40')
SEEDS=(17,117,1017)
METRICS=ERRORS+RESOURCES


def summarize(register,scored,*,draws=10_000):
    index={}; groups=defaultdict(dict); details=[]
    rooms={room_key(j) for j in register['jobs'] if j['arm'] in ARMS}
    if len(rooms)!=5:
        raise ValueError('Expected five registered rooms')
    for obs in scored['rows']:
        room=room_key(obs); key=(room,obs['seed']); arm=obs['arm']
        allowance=obs['attempts'][-1]['watchdog_seconds']
        within=obs['status']=='completed' and sum(a['wall_seconds'] for a in obs['attempts'])<=600
        if obs.get('effective_watchdog_seconds',allowance)!=allowance or obs.get('completed_by_600s_occupied',within)!=within:
            raise ValueError('Recorded delivery or time limit contradicts its occupied-time evidence')
        state=groups[key].setdefault(arm,dict(status=obs['status'],attempts=obs['attempts'],watchdog_seconds=allowance,within600=within,endpoints={}))
        if state['status']!=obs['status'] or state['attempts']!=obs['attempts']:
            raise ValueError('Conflicting terminal resource receipts')
        if obs['status']=='completed' and obs['readout'] in ('native','supplied'):
            add(index,obs,obs['readout'])
            state['endpoints'][obs['readout']]=obs
    for (room,seed),group in sorted(groups.items()):
        if set(group)!=set(ARMS):
            raise ValueError('An unpaired result may not be published')
        if len({i['watchdog_seconds'] for i in group.values()})!=1:
            raise ValueError('Paired local arms received unequal deadlines')
        entry=dict(room=room,seed=seed,dataset=room.split('/')[0],arms={},comparisons={})
        for arm,item in group.items():
            values=dict(status=item['status'],attempts=item['attempts'],wall_seconds=sum(a['wall_seconds'] for a in item['attempts']),
                        effective_watchdog_seconds=item['watchdog_seconds'],completed_by_600s_occupied=item['within600'],endpoints={})
            for end,r in item['endpoints'].items():
                values['endpoints'][end]={m:r[m] for m in METRICS}
                values.update(valid_points=r['valid_points'],input_sha256=r['input_sha256'],reference_sha256=r['reference_sha256'],
                              frames=r['frames'],completed_adam_updates=r['completed_adam_updates'],allocation_retries=r['allocation_retries'],
                              oom_count=r['oom_count'],source_order=r['source_order'],model_receipt_sha256=r['model_receipt_sha256'])
            if item['status']=='completed' and set(values['endpoints'])!={'native','supplied'}:
                raise ValueError('Missing one of the two scored surface readouts')
            entry['arms'][arm]=values
        if all(group[arm]['status']=='completed' for arm in ARMS):
            for endpoint in ('native','supplied'):
                a=group[ARMS[1]]['endpoints'][endpoint]; b=group[ARMS[0]]['endpoints'][endpoint]
                if signature(a)!=signature(b) or a['view_permutations']!=b['view_permutations'] or a['source_order']!=b['source_order']:
                    raise ValueError('Mismatched fixed frames, evaluation support, or 40-step renderer-source schedule')
                entry['comparisons'][endpoint]={m:dict(candidate=a[m],control=b[m],ratio=a[m]/b[m],percent_change=100*(a[m]/b[m]-1)) for m in METRICS}
        details.append(entry)
    stages={}
    for stage,seeds in (('pilot',SEEDS[:1]),('three_seeds',SEEDS)):
        registered={r:list(seeds) for r in sorted(rooms)}
        available={r:[s for s in seeds if (r,'Full40/supplied',s) in index and (r,'PackedStorage40/supplied',s) in index] for r in sorted(rooms)}
        available={r:ss for r,ss in available.items() if ss}
        retry_free={r:[s for s in ss if all(index[(r,a+'/supplied',s)]['allocation_retries']==0 and
                    index[(r,a+'/supplied',s)]['oom_count']==0 and len(index[(r,a+'/supplied',s)]['attempts'])==1 for a in ARMS)] for r,ss in available.items()}
        retry_free={r:ss for r,ss in retry_free.items() if ss}
        retry_free_timing=comparison(index,retry_free,'PackedStorage40/supplied','Full40/supplied',metrics=RESOURCES,draws=draws)
        common_time={r:[s for s in seq if all(groups[r,s][arm]['within600'] for arm in ARMS)] for r,seq in available.items()}
        common_time={r:ss for r,ss in common_time.items() if ss}
        within600={end:comparison(index,common_time,'PackedStorage40/'+end,'Full40/'+end,metrics=METRICS,draws=draws) for end in ('native','supplied')}
        costs={}
        for arm in ARMS:
            published=[g[arm] for (_,s),g in groups.items() if s in seeds]
            costs[arm]=dict(terminal_cases=len(published),completed=sum(v['status']=='completed' for v in published),
                            attempts=sum(len(v['attempts']) for v in published),
                            occupied_wall_seconds=sum(a['wall_seconds'] for v in published for a in v['attempts']),
                            failed_case_wall_seconds=sum(a['wall_seconds'] for v in published if v['status']!='completed' for a in v['attempts']),
                            completed_allocator_retries=sum(v['endpoints']['supplied']['allocation_retries'] for v in published if v['status']=='completed'))
            costs[arm]['by_effective_watchdog']={}
            for budget in sorted({v['watchdog_seconds'] for v in published}):
                subset=[v for v in published if v['watchdog_seconds']==budget]
                costs[arm]['by_effective_watchdog'][str(budget)]=dict(terminal_cases=len(subset),
                    completed=sum(v['status']=='completed' for v in subset),timeouts=sum(v['status']=='timeout' for v in subset),
                    occupied_seconds=sum(t['wall_seconds'] for v in subset for t in v['attempts']),
                    completed_by_600s_occupied=sum(v['within600'] for v in subset))
        complete={}; available_comparisons={}
        for endpoint in ('native','supplied'):
            a='PackedStorage40/'+endpoint; b='Full40/'+endpoint
            complete[endpoint]=comparison(index,registered,a,b,metrics=METRICS,draws=draws)
            available_comparisons[endpoint]=comparison(index,available,a,b,metrics=METRICS,draws=draws)
        p=complete['supplied']; required=len(rooms)*len(seeds); terminal=sum(s in seeds for _,s in groups)
        gate=None; stronger=None; practical=None
        if p['complete_coverage']:
            gate=all(p['metrics'][m]['ratio']<=1.05 for m in ERRORS) and all(p['metrics'][m]['ratio']<1 for m in ('scene_seconds','peak_allocated_bytes'))
            stronger=all(p['metrics'][m]['upper_95']<=1.05 for m in ERRORS) and all(p['metrics'][m]['upper_95']<1 for m in ('scene_seconds','peak_allocated_bytes'))
            practical=p['metrics']['scene_seconds']['ratio']<=1/1.25 and p['metrics']['peak_allocated_bytes']['ratio']<=.80
        stages[stage]=dict(comparisons=complete,available_comparisons=available_comparisons,
                           registered_pairs=required,terminal_pairs=terminal,matched_surfaces=sum(map(len,available.values())),
                           available_paired_seeds=available,all_slots_terminal=terminal==required,quality_resource_point_gate=gate,
                           stronger_upper_bound_gate=stronger,practical_1p25x_and_20percent_peak=practical,attempt_costs=costs,
                           retry_free_paired_seeds=retry_free,retry_free_supplied_timing=retry_free_timing,
                           matched_by_600s_seeds=common_time,matched_by_600s_comparisons=within600)
    return dict(pair_details=details,by_stage=stages,registered_seeds=list(SEEDS),bootstrap_draws=draws,
                deadline_amendment_sha256=scored.get('deadline_amendment_sha256'),
                deadline_interpretation='The two Courtyard seed 17 opportunities retain 3600 seconds. Subsequent pairs receive 600 seconds per method. Actual occupied time includes teardown. The within-600 sensitivity retains surfaces from a pair only if both occupied times finished within 600 seconds, including the initial Courtyard pair.',
                point_rule='Within each room divide the candidate median by the ordinary median across matched seeds, then average ratios across rooms. Supplied-camera point gate requires complete surface coverage, both directional error ratios at most 1.05, scene seconds and peak allocated ratios below 1. The pilot gate is descriptive and all three seeds remain registered.',
                uncertainty='Paired room and seed bootstrap; complete-stage and available-pair estimates are distinguished. Fewer than five complete pilot rooms and fewer than fifteen complete final pairs are interim or censored evidence.',rental_compute_usd=0)
