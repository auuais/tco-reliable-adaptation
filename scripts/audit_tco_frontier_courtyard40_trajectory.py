"""Replay Courtyard's sealed training-loss and scale diagnostics without recomputing geometry."""
from itertools import combinations
from math import sqrt
from statistics import mean

from tco_final_ln_protocol import ROOT,read,seal,sha


def main():
    pub=ROOT/'results/tco_frontier_v1'; private=ROOT/'reports/tco_frontier_v1'
    forty=pub/'forty_step/pairs_01.json'
    sources={'Full40':('forty_step','forty_courtyard_17_Full40',forty),
             'PackedStorage40':('forty_step','forty_courtyard_17_PackedStorage40',forty),
             'Full10':('stage1_gpu','g_courtyard_17_Full10',pub/'stage1_gpu/gpu_rows.json'),
             'PackedStorage10':('depth_storage','ds_courtyard_17_PackedStorage10',pub/'depth_storage/gpu_rows.json')}
    records={}; public_scores={}; proof={}
    for arm,(stage,id,rows) in sources.items():
        r=[x for x in read(rows)['rows'] if x['id']==id and x['status']=='completed']
        if not r or {v['readout'] for v in r}!={'native','supplied','shared_s0'}:
            raise ValueError('Expected three released camera readouts')
        receipt=private/stage/'cases'/id/'attempt01/model/complete.json'; digest=sha(receipt)
        if any(v['model_receipt_sha256']!=digest for v in r):
            raise ValueError('Compact model no longer matches its released geometry')
        records[arm]=read(receipt)
        public_scores[arm]={v['readout']:{k:v[k] for k in ('accuracy_mm','completeness_mm')} for v in r}
        proof[arm]=dict(model_receipt_sha256=digest,geometry_score_sha256=r[0]['score_sha256'],id=id)
    a,b=records['Full40'],records['PackedStorage40']
    schedule=a['view_permutations']
    if any(r['view_permutations'][:10]!=schedule[:10] or r['input_sha256']!=a['input_sha256'] or
           r['lora_lr']!=a['lora_lr'] or r['losses'][0]!=a['losses'][0] for r in records.values()):
        raise ValueError('No common initial loss, learning rate, packet or ten-update order')
    if b['view_permutations']!=schedule or a['initial_scale']!=b['initial_scale']:
        raise ValueError('The forty-update trajectories did not share a view schedule and original scale')
    row={}
    for arm,r in records.items():
        row[arm]={k:r.get(k) for k in ('losses','initial_scale','final_predicted_scale','depth_range','confidence_per_view',
                  'valid_fraction_per_view','active_counts','adam_state_counts','camera_head_calls','depth_storage_path_counts',
                  'forecasts_matching_renderer','actual_single_source_renderer_matches','signed_qualification')}
        row[arm]['loss_segments_mean']=[mean(r['losses'][i:i+10]) for i in range(0,len(r['losses']),10)]
        row[arm]['scores_mm']=public_scores[arm]
    result=dict(room='courtyard',seed=17,original_forty_score_rows_sha256=sha(forty),receipts=proof,
                initial_learning_rate=a['lora_lr'],renderer_order=schedule,observations=row,
                initial_9_loss_rmse=[dict(a=x,b=y,rmse=sqrt(mean((u-v)**2 for u,v in zip(records[x]['losses'][1:10],records[y]['losses'][1:10])))) for x,y in combinations(records,2)],
                first_different_forty_loss_index=next(i for i,(x,y) in enumerate(zip(a['losses'],b['losses'])) if x!=y),
                final_scale_packed_to_ordinary_ratio=b['final_predicted_scale']['scale']/a['final_predicted_scale']['scale'],
                note='These are four independent production trajectories at the same seed. Loss index zero precedes the first update. The clean receipts contain no signed parameter gradients, per-update weights, or per-update surfaces. Different final geometry in this pair cannot be causally assigned to the storage intervention or to camera scale from these observations alone.',rental_compute_usd=0)
    seal(pub/'forty_step/courtyard_17_trajectory_audit.json',result)
    print('Verified four signed run receipts, 40 matched source choices and twelve scored geometries.')


if __name__=='__main__':
    main()
