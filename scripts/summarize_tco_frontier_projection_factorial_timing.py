"""Compare the four registered quiescent Courtyard timing cells within each workload."""
import argparse
from statistics import median

from tco_final_ln_protocol import read, seal, sha
from tco_frontier_projection_factorial_stage import PUBLIC, REGISTER


SEEDS = (61, 62, 63, 64, 65)
CONTRASTS = {
    'direct_restoration_with_fp32_storage': ('Direct10', 'Full10'),
    'direct_restoration_with_bf16_storage': ('PackedDirect10', 'Packed10'),
    'bf16_storage_with_ordinary_restoration': ('Packed10', 'Full10'),
    'bf16_storage_with_direct_restoration': ('PackedDirect10', 'Direct10'),
    'both_changes_against_upstream': ('PackedDirect10', 'Full10'),
    'camera_checkpoint_on_top_of_both': ('PackedCamera10', 'PackedDirect10'),
}
MEASURES = ('supplied_scene_seconds', 'supplied_peak_allocated', 'supplied_peak_reserved', 'placement_seconds')


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), median=median(values), min=min(values), max=max(values))


def summarize(table):
    contrasts = {}
    for name,(left,right) in CONTRASTS.items():
        per_seed = []
        for seed,rows in table:
            a,b=rows[left],rows[right]
            if any(a[k]!=b[k] for k in ('view_permutations','input_sha256','reference_sha256','runtime')):
                raise ValueError('Different timed models or workloads within seed '+str(seed))
            per_seed.append(dict(seed=seed, retry_free=a['allocation_retries']==b['allocation_retries']==0,
                                 ratios={k:a[k]/b[k] for k in MEASURES},
                                 differences={k:a[k]-b[k] for k in MEASURES}))
        out={}
        for label,items in (('all',per_seed),('retry_free',[p for p in per_seed if p['retry_free']])):
            out[label] = {m:dict(ratio=distribution([p['ratios'][m] for p in items]),
                                 difference=distribution([p['differences'][m] for p in items])) for m in MEASURES}
        contrasts[name] = dict(candidate=left,control=right,per_seed=per_seed,**out)
    interaction=[]
    for seed,rows in table:
        a,b,c,d=[rows[arm] for arm in ('Full10','Direct10','Packed10','PackedDirect10')]
        interaction.append(dict(seed=seed,all_four_retry_free=all(r['allocation_retries']==0 for r in (a,b,c,d)),
                                additional_scene_seconds_saved_by_packing_under_direct=(b['supplied_scene_seconds']-d['supplied_scene_seconds'])-(a['supplied_scene_seconds']-c['supplied_scene_seconds'])))
    return dict(contrasts=contrasts,interaction_by_seed=interaction,
                method='Within each seed, divide the candidate metric by its matched comparator, then summarize per-seed ratios and absolute differences using the median and observed range. Retain every matched seed and separately describe pairs with zero allocator retries on both sides. Five seeded repeats in one exposed room measure execution cost and do not estimate accuracy generalization.',
                interaction='Positive additional seconds saved means packing lowered time more with direct restoration than with ordinary restoration. Shared host and GPU costs need not add exactly.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('initial','complete'))
    args=parser.parse_args()
    seeds=SEEDS[:1] if args.phase=='initial' else SEEDS
    rows=[]
    digests={}
    for seed in seeds:
        path=PUBLIC/f'timing_{seed}.json'
        record=read(path)
        if record['registration_sha256']!=sha(REGISTER) or record['seed']!=seed:
            raise ValueError('Timing report and preregistration differ')
        rows.append((seed,record['rows']))
        digests[str(seed)]=sha(path)
    result=summarize(rows)
    result.update(seeds=list(seeds),timing_sha256=digests,registration_sha256=sha(REGISTER),rental_compute_usd=0)
    seal(PUBLIC/f'paired_timing_{args.phase}.json',result)
    for name,c in result['contrasts'].items():
        print(name,c['retry_free']['supplied_scene_seconds']['ratio'])
