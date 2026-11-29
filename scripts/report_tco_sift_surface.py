"""Check and summarize the existing centered-SIFT surface release."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/tco_frontier_v1/forty_step'
OUT=BASE/'sift_view_scale'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    path=OUT/'surface_scores.json'; d=read(path)
    pins={'protocol_sha256':ROOT/'manifests/tco_forty_centered_sift_depth_v1.json',
          'factors_sha256':OUT/'model_only_factors.json','axial_sha256':OUT/'axial_scores.json',
          'paired_release_sha256':BASE/'pairs_07.json','score_code_sha256':ROOT/'scripts/score_tco_forty_centered_sift_surface.py',
          'open3d_surface_code_sha256':ROOT/'scripts/run_tco_frontier_frozen_depth_anchor.py'}
    for k,p in pins.items(): assert d[k]==sha(p),k
    frozen=read(BASE/'frozen/baselines_08.json')['pairs']
    released=read(BASE/'pairs_07.json')['rows']
    text=['# Centered SIFT relative-scale correction: surface results','',
          'The fixed model-only correction improves both Courtyard seeds against their PackedStorage40 baselines, but worsens both Electro seeds. Courtyard seed 117 completeness is 4.99% worse than ordinary Full40 despite its accuracy improvement. These four cases do not establish a generally safe correction.','',
          'All cells are **accuracy / completeness in mm**, lower is better, using the same full five-view mask, supplied cameras, final scale, similarity fit and 0.1 m ICP. The frozen-depth correction is a separate rule shown for comparison.','',
          '| Scene · seed | Frozen VGGT | Ordinary Full40 | Packed baseline | Centered SIFT correction | Change % vs Packed | Frozen-depth correction |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    anchor=read(BASE/'frozen_depth_anchor/surface_08.json')['rows']
    metrics=('accuracy_mm','completeness_mm')
    def cell(x): return ' / '.join(f'{x[k]:.2f}' for k in metrics)
    maxdiff=0
    for r in d['scores']:
        q,=[v for v in released if v['id']==r['id'] and v['readout']=='supplied']
        p,=[v for v in frozen if (v['room'],v['seed'])==(r['room'],r['seed'])]
        a,=[v for v in anchor if v['id']==r['id']]
        for k in ('readouts_sha256','model_receipt_sha256','input_sha256','reference_sha256','valid_points'): assert r[k]==q[k],k
        for k in metrics:
            assert r['published_original'][k]==q[k]
            for name,base in [('original',r['original']),('standard',r['published_standard'])]:
                assert abs(100*(r['corrected'][k]/base[k]-1)-r['change_pct_vs_'+name][k])<1e-8
            maxdiff=max(maxdiff,abs(r['original'][k]-q[k]))
        text.append(f"| {r['room'].title()} · {r['seed']} | {cell(p['frozen']['scores']['supplied'])} | {cell(r['published_standard'])} | {cell(r['original'])} | {cell(r['corrected'])} | {cell(r['change_pct_vs_original'])} | {cell(a['corrected'])} |")
    assert maxdiff<1e-4
    text += ['', f'All six declared source hashes, model/readout/input/reference joins, point counts and percentage arithmetic passed. Maximum unchanged surface discrepancy from published scores: {maxdiff:.3g} mm. See [surface receipt](surface_scores.json), [sealed factors](model_only_factors.json), [axial audit](axial_scores.json) and [protocol discussion](README.md).', '',
             'This archived CPU replay records $0 rental compute and does not measure deployed GPU time or memory. Office, Chess, Fire and prospective seed 1017 surface results are absent. No connectivity-only or method-generalization claim follows.','']
    (OUT/'SURFACE_RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    (OUT/'surface_report_checks.json').write_text(json.dumps({'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [path,*pins.values()]},'max_unchanged_abs_mm':maxdiff,'script_sha256':sha(Path(__file__))},indent=2)+'\n')
if __name__=='__main__': main()
