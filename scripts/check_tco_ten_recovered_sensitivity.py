"""CPU-only reduction of archived ten-update receipts; never launches models or scorers."""
import hashlib
import json
from pathlib import Path
from statistics import median, fmean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/tco_frontier_v1'
PRIVATE = ROOT / 'reports/tco_frontier_v1'
SESSION = '74dd8019a82b4d2a855e80e8a146fe93'
METRICS = ('accuracy_mm', 'completeness_mm')
sources = {}


def read(path):
    path = Path(path)
    sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8-sig'))


def key(row):
    return row['dataset'], row['room'], row['seed']


def pairs(full, packed):
    found = sorted(full.keys() & packed.keys())
    grouped = {}
    blocks = []
    for k in found:
        a, b = full[k], packed[k]
        assert all(a[x] == b[x] for x in ('frames', 'input_sha256', 'reference_sha256', 'view_permutations'))
        assert all(a[x] == b[x] for x in ('valid_points', 'emitted_points', 'protocol'))
        grouped.setdefault('/'.join(k[:2]), []).append(k)
        blocks.append(dict(dataset=k[0], room=k[1], seed=k[2], full_id=a['id'], packed_id=b['id'],
                           match={field: a[field] for field in ('input_sha256', 'reference_sha256', 'frames', 'valid_points')},
                           full={m: a[m] for m in METRICS}, packed={m: b[m] for m in METRICS}))
    rooms = {}
    for room, keys in grouped.items():
        rooms[room] = {'seeds': [k[2] for k in keys]}
        for m in METRICS:
            a = median(full[k][m] for k in keys)
            b = median(packed[k][m] for k in keys)
            rooms[room][m] = dict(full=a, packed=b, ratio=b/a)
    ratios = {m: fmean(r[m]['ratio'] for r in rooms.values()) for m in METRICS}
    # Independent explicit arithmetic, separate from statistics.fmean.
    def midpoint(values):
        values=sorted(values)
        n=len(values)
        return (values[(n-1)//2]+values[n//2])/2
    for m in METRICS:
        check = sum(midpoint(packed[k][m] for k in ks)/midpoint(full[k][m] for k in ks) for ks in grouped.values())/len(grouped)
        assert abs(check-ratios[m]) < 1e-12
    return dict(paired_blocks=len(found), blocks=blocks, rooms=rooms, equal_room_ratios=ratios,
                missing_blocks=[list(k) for k in sorted(packed.keys()-full.keys())])


def main():
    fullrows = read(BASE/'stage1_gpu/gpu_rows.json')['rows']
    packedrows = read(BASE/'depth_storage/gpu_rows.json')['rows']
    full = {key(r): r for r in fullrows if r['arm']=='Full10' and r['readout']=='supplied' and r['status']=='completed' and r['phase']=='clean'}
    packed = {key(r): r for r in packedrows if r['arm']=='PackedStorage10' and r['readout']=='supplied' and r['status']=='completed' and r['phase']=='clean'}
    assert len(full)==12 and len(packed)==15
    read(ROOT/'manifests/tco_frontier_completion_fresh_policy_v1.json')
    registration_path = ROOT/'manifests/tco_frontier_completion_triggered_v1.json'
    registration = read(registration_path)
    registration_hash = sources[registration_path.relative_to(ROOT).as_posix()]
    for group, folder in ((full,'stage1_gpu'),(packed,'depth_storage')):
        for r in group.values():
            attempts=sorted((PRIVATE/folder/'cases'/r['id']).glob('attempt*/model/complete.json'))
            model=read(attempts[-1])
            assert sources[attempts[-1].relative_to(ROOT).as_posix()]==r['model_receipt_sha256']
            assert model['runtime']['gpu']=='NVIDIA GeForce RTX 3080'
            assert model['raster']==([392,518] if r['dataset']=='7scenes' else [350,518])
            assert all(model[f]==r[f] for f in ('seed','frames','input_sha256','reference_sha256','view_permutations'))
    recovered = {}
    receipts = []
    recovered_scores=[]
    registered_jobs = [
        job for job in registration['jobs']
        if key(job) in {('7scenes', 'fire/seq-03', 117), ('7scenes', 'office/seq-02', 117)}
    ]
    report_root = PRIVATE/'completion_sensitivity'
    for registered in registered_jobs:
        t = report_root/'cases'/registered['id']/'attempt01'/'terminal.json'
        term = read(t)
        assert term['status']=='completed' and term['exit_code']==0
        model = read(t.parent/'model/complete.json')
        start = read(t.parent/'start.json')
        job = read(t.parent/'job.json')
        assert all(job.get(field) == value for field, value in registered.items())
        assert start['registration_sha256'] == registration_hash
        assert start['timeout_seconds'] == registration['evaluation']['watchdog_seconds'] == 3600
        assert sources[(t.parent/'model/complete.json').relative_to(ROOT).as_posix()] == term['complete_sha256']
        for filename, field in (('prediction.npz', 'predictions_sha256'), ('readouts.npz', 'readouts_sha256')):
            path = t.parent/'model'/filename
            checksum = hashlib.sha256()
            with path.open('rb') as artifact:
                for chunk in iter(lambda: artifact.read(1024 * 1024), b''):
                    checksum.update(chunk)
            digest = checksum.hexdigest()
            assert digest == model[field]
            sources[path.relative_to(ROOT).as_posix()] = digest
        assert 'RTX 3080' in start['device'] and model['completed_adam_updates']==10
        assert model['cap_mib']==8960 and model['raster']==[392,518]
        for field in ('seed','frames','input_sha256','reference_sha256','arm'):
            assert model[field]==job[field]
        counterpart=packed[key(job)]
        assert all(model[f]==counterpart[f] for f in ('seed','frames','input_sha256','reference_sha256','view_permutations'))
        scorepath = PRIVATE/'completion_sensitivity/scores/first'/f"{job['id']}.json"
        if scorepath.exists():
            score = read(scorepath)
            assert score['receipt_sha256']==term['complete_sha256']
            assert len(score['rows']) == 3
            assert {row['readout'] for row in score['rows']} == {'native', 'supplied', 'shared_s0'}
            for row in score['rows']:
                assert row['model_receipt_sha256'] == term['complete_sha256']
                assert all(row[field] == model[field] for field in (
                    'id', 'dataset', 'room', 'seed', 'frames', 'arm', 'input_sha256',
                    'reference_sha256', 'view_permutations', 'predictions_sha256', 'readouts_sha256',
                ))
            r = next(r for r in score['rows'] if r['readout']=='supplied')
            recovered[(key(r), r['arm'])] = r
            recovered_scores.extend({f:row[f] for f in ('id','dataset','room','seed','arm','readout','input_sha256','reference_sha256','frames','view_permutations','model_receipt_sha256','accuracy_mm','completeness_mm','valid_points','emitted_points','protocol')} for row in score['rows'])
        receipts.append(dict(id=job['id'], key=list(key(job)), arm=job['arm'], model_sha256=term['complete_sha256'], scored=scorepath.exists()))
    extendedfull, extendedpacked = dict(full), dict(packed)
    assert len(receipts)==6 and len(recovered)==6, 'Wait for six archived CPU scores; never publish a partial triplet composite'
    for (k, arm), r in recovered.items():
        if arm=='Full10': extendedfull[k]=r
        if arm=='PackedStorage10': extendedpacked[k]=r
    for k in {k for k, arm in recovered}:
        full_score = recovered[k, 'Full10']
        for arm in ('PackedDirect10', 'PackedStorage10'):
            other_score = recovered[k, arm]
            assert all(full_score[field] == other_score[field] for field in ('valid_points', 'emitted_points', 'protocol'))
    remote = read(BASE/f'rtx3090_timeout/{SESSION}/surface.json')['rows']
    remote_full = {}
    remote_checks = []
    for r in remote:
        k = key(r)
        b = packed[k]
        model = read(PRIVATE/f'rtx3090_timeout/sessions/{SESSION}/imported/{r["id"]}/complete.json')
        modelpath=PRIVATE/f'rtx3090_timeout/sessions/{SESSION}/imported/{r["id"]}/complete.json'
        assert sources[modelpath.relative_to(ROOT).as_posix()]==r['model_receipt_sha256']
        assert model['raster']==[392,518] and model['completed_adam_updates']==10
        assert all(r[f]==b[f] for f in ('frames','input_sha256','reference_sha256','view_permutations'))
        a = dict(r, **r['readouts']['supplied'])
        assert all(a[f]==b[f] for f in ('valid_points','emitted_points','protocol'))
        remote_full[k]=a
        remote_checks.append(dict(seed=k[2], shape=[5,3,392,518], matched=True,
                                 final_predicted_scale=model['final_predicted_scale'],
                                 ratio={m:b[m]/a[m] for m in METRICS}))
    mixed_original = dict(full)
    mixed_original.update(remote_full)
    mixed_extended = dict(extendedfull)
    for k, r in remote_full.items():
        if k not in mixed_extended: mixed_extended[k]=r
    office=[]
    for seed in (17,117,1017):
        k=('7scenes','office/seq-02',seed)
        def errors(r): return None if r is None else {m:r[m] for m in METRICS}
        office.append(dict(seed=seed, primary_3080_full=errors(full.get(k)), primary_3080_packed=errors(packed.get(k)),
                           extended_3080_full=errors(recovered.get((k,'Full10'))),
                           extended_3080_packed=errors(recovered.get((k,'PackedStorage10'))),
                           recovered_3090_full=errors(remote_full.get(k))))
    result=dict(office=office, local_receipts=receipts, recovered_score_rows=recovered_scores, remote_identity_checks=remote_checks,
                primary_3080=pairs(full,packed),extended_3080=pairs(extendedfull,extendedpacked),
                mixed_device_original_allowance=pairs(mixed_original,packed),
                mixed_device_and_extended_allowance=pairs(mixed_extended,extendedpacked),
                limits='Errors only. No mixed-device timing or memory estimates. Missing cells remain unknown; original primary unchanged. Extended rows replace whole triggered triplets where available. No fresh eligibility claim.',sources=sources)
    target=BASE/'ten_recovered_sensitivity'
    target.mkdir(exist_ok=True)
    (target/'checked.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    lines=['# Archived ten-update missing-baseline sensitivity','','CPU-only reproduction: `python -B scripts/check_tco_ten_recovered_sensitivity.py`. Errors are mm; each cell is accuracy / completeness. No new model run.','','| Office seed | Original 3080 Full10 | Original 3080 PackedStorage10 | Extended 3080 Full10 | Extended 3080 PackedStorage10 | Recovered 3090 Full10 |','|---|---:|---:|---:|---:|---:|']
    def cell(r): return 'unknown' if r is None else f"{r['accuracy_mm']:.4f} / {r['completeness_mm']:.4f}"
    for r in office:
        lines.append('| '+str(r['seed'])+' | '+' | '.join(cell(r[f]) for f in ('primary_3080_full','primary_3080_packed','extended_3080_full','extended_3080_packed','recovered_3090_full'))+' |')
    lines += ['', '## Recovered RTX 3080 triplets', '',
              '| Room and seed | Full10 | PackedDirect10 | PackedStorage10 |',
              '|---|---:|---:|---:|']
    for k in sorted({k for k, arm in recovered}):
        values = [cell(recovered[k, arm]) for arm in ('Full10', 'PackedDirect10', 'PackedStorage10')]
        lines.append(f"| {k[1]}, {k[2]} | {' | '.join(values)} |")
    lines += ['', 'Five-room estimates use the mean of room ratios after paired-seed medians within each room. These are explicitly missing-baseline sensitivity points, without a fresh gate or confidence claim.','','| Error sensitivity | Paired blocks / 15 | Accuracy change | Completeness change |','|---|---:|---:|---:|']
    cohorts = {
        'primary_3080': 'Original RTX 3080',
        'extended_3080': 'RTX 3080 with Fire117 and Office117 triplets',
        'mixed_device_original_allowance': 'Original RTX 3080 with two RTX 3090 Office Full10 controls',
        'mixed_device_and_extended_allowance': 'Extended RTX 3080 with RTX 3090 Office1017 Full10 control',
    }
    for name, label in cohorts.items():
        r=result[name]
        lines.append(f"| {label} | {r['paired_blocks']} | {100*(r['equal_room_ratios']['accuracy_mm']-1):+.4f}% | {100*(r['equal_room_ratios']['completeness_mm']-1):+.4f}% |")
    lines += ['', '## Absolute room medians', '',
              '| Cohort | Room | Matched seeds | Full10 | PackedStorage10 |',
              '|---|---|---|---:|---:|']
    for name, label in cohorts.items():
        for room, row in result[name]['rooms'].items():
            full_cell = cell({m: row[m]['full'] for m in METRICS})
            packed_cell = cell({m: row[m]['packed'] for m in METRICS})
            seeds = ', '.join(map(str, row['seeds']))
            lines.append(f"| {label} | {room} | {seeds} | {full_cell} | {packed_cell} |")
    lines += ['', 'Original Full10 Fire117 and Office117/1017 exhausted their original deadlines. Local recovered Fire117 and Office117 triplets match RTX3080, 8960MiB, ten updates, ordered inputs, raster and surface support. Office1017 has no local recovered model. The extended analysis is conditional on the registered 3600s opportunity; it does not repair the original 1200s primary.', '', 'The two Office RTX3090 Full10 supplied readouts reuse the existing published session surface. Inputs, seed, raster, update order and surface support match original RTX3080 PackedStorage10. Supplied readout uses each model’s final calibrated scale (the numerical scales need not equal). Mixed-device rows are error sensitivity only; no cross-device speed or peak claim. The combined sensitivity uses local extended triplets when available and the 3090 control only for Office1017.', '', 'The local archive snapshot covers six supplemental runs. Office1017 remains outside this archive reduction. The completion policy requires 45 successful scored outcomes in the composite, a frozen eligible nominee, and lead confirmation before fresh execution.', '', 'Provenance hashes, per-room arithmetic, missing cells and identity checks are in checked.json. Arithmetic is independently recomputed by explicit sum and median reduction. Existing primary publication and signed policies are unchanged.']
    (target/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k]['paired_blocks'] for k in ('primary_3080','extended_3080','mixed_device_original_allowance','mixed_device_and_extended_allowance')}))


if __name__=='__main__':
    main()
