"""Compare every released room/seed with the matching frozen VGGT camera and ground-truth support."""
import argparse
import hashlib
import json
import math
import subprocess

from tco_final_ln_protocol import ROOT,read,seal,sha


BASE=ROOT/'results/tco_frontier_v1'; FORTY=BASE/'forty_step'; ARCHIVE=ROOT/'results/tco_fixed_camera_cache10_v1/archive_rows.json'
TEN_COMMIT='57fa767'; ERR=('accuracy_mm','completeness_mm'); ARMS=('Full10','PackedStorage10','Full40','PackedStorage40')
ENDPOINTS={'supplied':'supplied','shared_s0':'supplied','native':'native'}
LABELS={'supplied':'Supplied cameras, final scale','shared_s0':'Supplied cameras, starting scale','native':'Predicted cameras'}
METRIC='upstream_Umeyama_then_rigid_ICP_0.1m_then_nearest_neighbor'


def historical(path):
    data=subprocess.check_output(['git','show',TEN_COMMIT+':'+path.relative_to(ROOT).as_posix()],cwd=ROOT)
    return json.loads(data),hashlib.sha256(data).hexdigest()


def frozen_controls(archive,dataset,room):
    runs=[r for r in archive['rows'] if r['dataset']==dataset and r['room']==room and r['arm']=='ZERO' and
          r['steps']==0 and r['registry'].startswith('historical') and r['status']=='completed']
    if not runs:
        return None
    first=runs[0]
    if any(any(r[k]!=first[k] for k in ('dataset','room','frames','input_sha256','reference_sha256','valid_points','emitted_points')) for r in runs):
        raise ValueError('Different frozen windows or valid masks for '+room)
    scores={}
    for endpoint in set(ENDPOINTS.values()):
        many=[r['scores'].get(endpoint) for r in runs]
        if not all(many):
            continue
        if len({r['point_sha256'] for r in many})!=1 or any(any(abs(r[k]-many[0][k])>1e-4 for k in ERR) for r in many):
            raise ValueError('Frozen point cloud or repeated evaluator changes across frozen slots')
        scores[endpoint]={k:many[0][k] for k in (*ERR,'point_sha256','valid_points','emitted_points')}
    return dict(dataset=dataset,room=room,frames=first['frames'],input_sha256=first['input_sha256'],reference_sha256=first['reference_sha256'],
                valid_points=first['valid_points'],emitted_points=first['emitted_points'],valid_fraction=first['valid_points']/first['emitted_points'],
                scores=scores,original_scale=first['scale_fit']['scale'],historical_seeds=[r['seed'] for r in runs],
                historical_ids=[r['id'] for r in runs],historical_source_files=sorted({r['source_file_sha256'] for r in runs}))


def row_comparison(r,ctrl):
    ep=r['readout']; target=ENDPOINTS[ep]
    measured={k:r[k] for k in ERR}
    if ctrl is None or target not in ctrl['scores']:
        return dict(mm=measured,matched=False,reason='no frozen cloud for the same camera policy')
    base=ctrl['scores'][target]
    if (any(r[k]!=ctrl[k] for k in ('dataset','room','frames','input_sha256','reference_sha256')) or
            any(r[k]!=base[k] for k in ('valid_points','emitted_points')) or r['protocol']!=METRIC):
        raise ValueError('Adapted and frozen frame set, GT, metric or valid-pixel support differs')
    if ep=='shared_s0' and not math.isclose(r['initial_scale']['scale'],ctrl['original_scale'],rel_tol=1e-5,abs_tol=1e-6):
        return dict(mm=measured,matched=False,reason='the frozen depth scale does not match this initial calibration')
    return dict(mm=measured,matched=True,frozen_readout=target,frozen_mm={k:base[k] for k in ERR},
                change_mm={k:r[k]-base[k] for k in ERR},change_percent={k:100*(r[k]/base[k]-1) for k in ERR},
                case_id=r['id'],surface_receipt_sha256=r['model_receipt_sha256'],score_sha256=r['score_sha256'])


def create(n):
    score_path=FORTY/f'pairs_{n:02d}.json'; report_path=FORTY/f'reports_{n:02d}.json'
    from run_tco_two_track_a_local import committed
    committed(score_path,report_path)
    pub=read(report_path); new=read(score_path)
    if sha(score_path)!=pub['gpu_rows_sha256'] or pub['scored_pairs']!=n:
        raise ValueError('Forty-step matched release or pair count differs')
    archive,fsha=historical(ARCHIVE)
    if archive['scorer_sha256']!=sha(ROOT/'scripts/run_experiment.py'):
        raise ValueError('Frozen reference used a different evaluator')
    families={}; hashes={}
    for source,arm in (('stage1_gpu','Full10'),('depth_storage','PackedStorage10')):
        src,h=historical(BASE/source/'gpu_rows.json');families[arm]=src['rows'];hashes[arm]=h
    for arm in ARMS[2:]: families[arm]=new['rows']
    pairs=[]
    for pair in pub['pair_details']:
        dataset,room=pair['room'].split('/',1);seed=pair['seed'];ctrl=frozen_controls(archive,dataset,room)
        methods={}
        for arm in ARMS:
            items=[r for r in families[arm] if r['dataset']==dataset and r['room']==room and r['seed']==seed and r['arm']==arm]
            states={r['status'] for r in items}
            if len(states)!=1:
                raise ValueError('Missing or conflicting registered adapted state')
            state=states.pop(); a=dict(status=state,id=items[0]['id'],endpoints={})
            if state=='completed':
                available={r['readout']:r for r in items}
                if set(available)!=set(ENDPOINTS):
                    raise ValueError('Expected native, supplied and shared-initial readout')
                a['endpoints']={e:row_comparison(available[e],ctrl) for e in ENDPOINTS}
            else:
                a['terminal_sha256']=items[0].get('terminal_sha256');a['attempts']=items[0].get('attempts')
            methods[arm]=a
        paired=pair['comparisons'].get('supplied',{})
        flags={k:paired[k]['percent_change']>5.0 for k in ERR} if paired else None
        pairs.append(dict(dataset=dataset,room=room,seed=seed,frozen=ctrl,adapted=methods,
                          packed40_over_5percent_vs_standard40=flags))
    return dict(pairs=pairs,terminal_pairs=n,ten_step_study_commit=subprocess.check_output(['git','rev-parse',TEN_COMMIT],cwd=ROOT,text=True).strip(),
                ten_step_score_hashes=hashes,forty_step_score_sha256=sha(score_path),forty_step_pair_report_sha256=sha(report_path),
                frozen_reference_archive_sha256=fsha,surface_evaluator_sha256=archive['scorer_sha256'],
                ground_truth='Dataset ground-truth depth unprojected into a 3D reference point at each valid pixel of the same five views, using its dataset cameras. The valid mask and 3D reference arrays are bound by reference_sha256. The frozen and adapted outputs are scored on exactly the same support after a common upstream alignment procedure. A 3D point set is the reference; it has no single ground-truth error in millimetres.',
                formula='100 * (method_mm / frozen_mm - 1); negative lowers the directional error. Native pairs with frozen native; both supplied-camera policies pair with frozen supplied. For the starting-scale readout the frozen zero-update scale must agree with the applied starting scale within float rounding.',rental_compute_usd=0)


def markdown(result):
    lines=['# Forty-step reconstruction errors against frozen VGGT','',
           f"This release covers {result['terminal_pairs']} registered room/seed pairs. Each cell gives **accuracy / completeness in millimetres**, followed by the percentage change from the same-camera frozen prediction. Negative changes mean lower errors. A timeout has no relative accuracy. The five views and the same ground-truth point mask are used throughout.",'',
           'Accuracy measures the mean nearest distance from reconstruction to the reference. Completeness reverses that direction. The evaluator first estimates a similarity transform, then runs rigid ICP with a 0.1 m correspondence threshold. These errors measure reconstructed shape after alignment. [Upstream-compatible evaluation](../../../../scripts/run_experiment.py)','','## Reference surfaces','',
           '| Dataset and room | Five frame IDs | Valid ground-truth samples / all pixels | Valid fraction |','| --- | --- | ---: | ---: |']
    rooms={p['dataset']+'/'+p['room']:p['frozen'] for p in result['pairs']}
    for name,r in sorted(rooms.items()):
        if r: lines.append(f"| {name} | {', '.join(map(str,r['frames']))} | {r['valid_points']:,} / {r['emitted_points']:,} | {r['valid_fraction']:.2%} |")
    for ep,label in LABELS.items():
        lines+=['','## '+label,'','| Room | Seed | Frozen VGGT | Full10 | PackedStorage10 | Full40 | PackedStorage40 |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for obs in result['pairs']:
            f=obs['frozen']; base=f and f['scores'].get(ENDPOINTS[ep]);cells=[f"{base['accuracy_mm']:.2f} / {base['completeness_mm']:.2f}" if base else 'Unavailable']
            for method in ARMS:
                run=obs['adapted'][method]
                if run['status']!='completed':cells.append(run['status']);continue
                q=run['endpoints'][ep];mm=q['mm'];text=f"{mm['accuracy_mm']:.2f} / {mm['completeness_mm']:.2f}"
                if q['matched']:
                    rel=q['change_percent'];text+=f" ({rel['accuracy_mm']:+.1f}% / {rel['completeness_mm']:+.1f}%)"
                else:text+=' (no matched frozen score)'
                cells.append(text)
            lines.append('| '+' | '.join([obs['dataset']+'/'+obs['room'],str(obs['seed']),*cells])+' |')
    lines+=['','The zero-update model uses a single deterministic frozen reconstruction per camera policy and window. The historical copies have identical point hashes and scores within 0.0001 mm. Exact figure and model hashes are in the accompanying JSON. Dataset camera poses and intrinsics enter construction of the depth reference, so these directed errors alone cannot diagnose the accuracy of the supplied poses or intrinsics. [ETH3D loader](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/eth3d.py) · [7-Scenes loader](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/sevenscenes.py)','']
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('pair_count',type=int,choices=range(1,16));args=parser.parse_args()
    out=create(args.pair_count);dest=FORTY/'frozen';stem='baselines_'+format(args.pair_count,'02d')
    seal(dest/(stem+'.json'),out);page=dest/(stem+'.md');txt=markdown(out)
    if page.exists() and page.read_text(encoding='utf-8')!=txt: raise ValueError('Existing immutable table differs')
    if not page.exists(): page.write_bytes(txt.encode('utf-8'))
    print('Verified',out['terminal_pairs'],'matched frame windows and all available native and supplied-camera control comparisons.')
