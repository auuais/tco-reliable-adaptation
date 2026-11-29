"""Summarize existing context receipts without launching model or scoring work."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/tco_frontier_v1/connected_context'
METRICS=('accuracy_mm','completeness_mm')
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def cell(v): return ' / '.join(f'{v[k]:.2f}' for k in METRICS)
def main():
    files=[OUT/f'shared_seed_{s}.json' for s in (17,117) if (OUT/f'shared_seed_{s}.json').exists()]
    assert files, 'No achieved seed receipt yet'
    text=['# Courtyard input-context results','',
          'Original frames: 0, 5, 10, 15, 20. Changed frames: 0, 15, 20, 33, 35. Primary comparisons score the same 50,733 reference pixels in retained frames 0, 15 and 20, with one similarity and ICP alignment across those three frames. All surface cells are accuracy / completeness in mm; lower is better.', '']
    checks={}
    for path in files:
        d=read(path); seed=d['seed']; sources=d['sources']
        for key,p in [('scorer_sha256',ROOT/'scripts/score_tco_view_bridge_context.py'),('selection_sha256',ROOT/'manifests/tco_view_bridge_selection_v1.json'),('packet_roster_sha256',OUT/'packets.json')]:
            assert sources[key]==sha(p),key
        text += [f'## Seed {seed}', '', '| Method | Original matched three | Changed matched three | Change % accuracy / completeness |','| --- | ---: | ---: | ---: |']
        for arm,contexts in d['results'].items():
            a,b=[contexts[c]['readouts'].get('supplied') for c in ('original','connected')]
            if not a or not b:
                text.append(f'| {arm} | missing terminal geometry | missing terminal geometry | unavailable |'); continue
            for r in (a,b):
                common=r['common_three']; assert common['valid_pixels']==50733
                pieces=common['per_frame_against_common_union']
                assert sum(v['valid_pixels'] for v in pieces.values())==50733
                for k in METRICS:
                    assert abs(sum(v[k]*v['valid_pixels'] for v in pieces.values())/50733-common[k])<1e-7
            assert a['original_full_five_max_abs_discrepancy_mm']<=1e-4
            change=d['connected_versus_original'][arm]['supplied']
            assert change['source_permutations_equal']
            for k in METRICS:
                assert abs(change['common_three_change_percent'][k]-100*(b['common_three'][k]/a['common_three'][k]-1))<1e-8
            text.append(f"| {arm} | {cell(a['common_three'])} | {cell(b['common_three'])} | {cell(change['common_three_change_percent'])} |")
        text += ['', '| Method / context | Scene seconds | Cold seconds | Occupied seconds | Peak allocated GiB | Peak reserved GiB | Status / watchdog seconds |','| --- | ---: | ---: | ---: | ---: | ---: | --- |']
        for arm,contexts in d['results'].items():
            for ctx,c in contexts.items():
                r=c['readouts'].get('supplied')
                if r:
                    assert r['model_receipt_sha256']==c['receipt_sha256']
                    text.append(f"| {arm} / {ctx} | {r['scene_seconds']:.2f} | {r['cold_seconds']:.2f} | {c['occupied_wall_seconds']:.2f} | {r['peak_allocated_bytes']/2**30:.3f} | {r['peak_reserved_bytes']/2**30:.3f} | {c['status']} / {c['watchdog_seconds']} |")
        text += ['', '### Retained-frame contributions', '',
                 'Each frame is measured against the common three-frame union under the single joint alignment; these are not separately aligned frame scores.', '',
                 '| Method / context | Frame | Pixels | Accuracy / completeness mm |','| --- | ---: | ---: | ---: |']
        for arm,contexts in d['results'].items():
            for ctx,c in contexts.items():
                r=c['readouts'].get('supplied')
                if r:
                    for frame,v in r['common_three']['per_frame_against_common_union'].items():
                        text.append(f"| {arm} / {ctx} | {frame} | {v['valid_pixels']} | {cell(v)} |")
        text += ['', '### Full five-view support (different targets)', '',
                 'The two contexts have different full-five reference surfaces. These distances describe each input window and cannot establish same-target improvement.', '',
                 '| Method | Original full five | Changed full five |','| --- | ---: | ---: |']
        for arm,contexts in d['results'].items():
            a,b=[contexts[c]['readouts'].get('supplied') for c in ('original','connected')]
            if a and b: text.append(f"| {arm} | {cell(a['full_five'])} | {cell(b['full_five'])} |")
        text += ['', 'Same-window Packed versus Full40 (primary errors, at most 5% higher allowed): '+ '; '.join(f"{ctx}: {d['packed_versus_standard'][ctx]['supplied']['common_three']['both_within_five_percent']}" if d['packed_versus_standard'][ctx]['supplied'] else f'{ctx}: unavailable' for ctx in ('original','connected'))+'.', '']
        checks[path.name]=sha(path)
    both=OUT/'shared_both_seeds.json'
    if both.exists():
        d=read(both)
        for p in files: assert d['seed_release_sha256'][str(read(p)['seed'])]==sha(p)
        text += ['## Registered two-seed criterion','']
        for arm,v in d['results'].items(): text.append(f"- {arm}: both primary errors lower at both seeds = **{v['context_benefit_in_both_seeds']}** ({v['matched_seeds']} matched seeds).")
        checks[both.name]=sha(both)
    else: text += ['Only one seed is released: this is a pilot, and the two-seed criterion remains pending.']
    text += ['', 'Source identities and percentage arithmetic checked; retained-frame pixel-weighted contributions reproduce the primary means. Original full-five rescoring meets 0.0001 mm tolerance; source permutations match across windows. Native and shared-starting-scale secondary endpoints remain in the linked JSON receipts. This single-site change also alters viewpoint, baseline, texture and sequence span; neither connectivity alone nor generalization is established. Rental compute recorded: $0.', '']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    (OUT/'report_checks.json').write_text(json.dumps({'seed_release_sha256':checks,'script_sha256':sha(Path(__file__))},indent=2)+'\n')
if __name__=='__main__': main()
