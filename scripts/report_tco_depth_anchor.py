"""Create a compact, source-checked report; does not run an experiment."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/tco_frontier_v1/forty_step'
OUT = BASE/'frozen_depth_anchor'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    surface = read(OUT/'surface_08.json'); axial = read(OUT/'axial_08.json')
    sources = {'design_sha256': ROOT/'docs/TCO_FORTY_DEPTH_ANCHOR_OUTLIERS.md',
               'release_sha256': BASE/'pairs_08.json',
               'replay_sha256': ROOT/'scripts/run_tco_frontier_frozen_depth_anchor.py',
               'inventory_sha256': ROOT/'results/tco_fixed_camera_cache10_v1/archive_inventory.json'}
    for d in (surface, axial):
        for key, path in sources.items(): assert d[key] == sha(path), (key, path)
    raw = read(BASE/'pairs_08.json')['rows']
    frozen_path = BASE/'frozen/baselines_08.json'
    frozen = read(frozen_path)
    assert frozen['forty_step_score_sha256'] == sha(BASE/'pairs_08.json')
    pairs = {(p['room'],p['seed']): p for p in frozen['pairs']}
    metrics = ('accuracy_mm','completeness_mm')
    rows=[]; max_delta=0
    for r in surface['rows']:
        p = pairs[r['room'],r['seed']]
        q, = [x for x in raw if x['id']==r['id'] and x['readout']=='supplied']
        assert q['model_receipt_sha256']==r['model_receipt_sha256']
        assert q['predictions_sha256']==r['prediction_sha256']
        for k in metrics:
            assert q[k]==r['published_original'][k]
            max_delta=max(max_delta,abs(r['original'][k]-q[k]))
        assert r['valid_points']==p['frozen']['scores']['supplied']['valid_points']
        controls=[p['frozen']['scores']['supplied'], p['adapted']['Full40']['endpoints']['supplied']['mm'],r['original'],r['corrected']]
        assert p['adapted']['Full40']['endpoints']['supplied']['matched']
        rows.append((r,controls))
    assert max_delta<0.0001
    for r in axial['rows']:
        for prefix in ('original','corrected'):
            assert abs(sum(r[prefix+'_per_view_mm'])/5-r[prefix+'_mae_mm'])<1e-8
    labels=['Frozen VGGT','Ordinary TCO40','Packed TCO40','Packed + correction']
    colors=['#777777','#3667a6','#008673','#bb573c']
    fig,axes=plt.subplots(1,2,figsize=(12,6.8),sharey=True)
    for j,ax in enumerate(axes):
        for i,(r,controls) in enumerate(rows):
            for n,c in enumerate(controls):
                ax.scatter(c[metrics[j]],i+(n-1.5)*.16,color=colors[n],s=42,marker=['o','s','D','^'][n],label=labels[n] if i==0 else None)
        ax.set_xscale('log'); ax.grid(axis='x',alpha=.25); ax.set_axisbelow(True)
        ax.set_xlabel('Ground-truth surface error (mm, log scale; lower is better)')
        ax.set_title(['Accuracy: reconstruction to reference','Completeness: reference to reconstruction'][j],fontsize=12)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r['room'].title()} · seed {r['seed']}" for r,_ in rows])
    axes[0].invert_yaxis()
    fig.suptitle('Relative-depth correction rescues one outlier, harms the other controls',fontsize=15,y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,bbox_to_anchor=(.5,.08))
    fig.text(.5,.035,'Same five-view reference mask, supplied cameras, final scale; similarity + 0.1 m ICP. CPU replay only.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.16,1,.93)); fig.savefig(OUT/'ground_truth_controls.png',dpi=180); plt.close(fig)
    text=['# Frozen-depth correction: achieved ground-truth results','',
          'The fixed reference-free correction rescues the failed Courtyard seed 17, but does not preserve the good Courtyard seed 117 or either Electro seed. It therefore fails the stated rescue-with-preservation aim. Axial depth alone is insufficient: Courtyard 117 axial MAE improves while both surface errors worsen.','',
          'Each cell below is **accuracy / completeness in mm**, lower is better. The controls share the registered five-view reference support, supplied cameras and final scale. The correction changes relative depths around the supplied camera centres, followed by the same similarity fit and 0.1 m point-to-point ICP.','',
          '| Scene · seed | Frozen VGGT | Ordinary Full40 | PackedStorage40 baseline | Packed + correction |',
          '| --- | ---: | ---: | ---: | ---: |']
    for r,c in rows:
        text.append('| '+f"{r['room'].title()} · {r['seed']}"+' | '+' | '.join(f"{v[metrics[0]]:.2f} / {v[metrics[1]]:.2f}" for v in c)+' |')
    text += ['', '![Ground-truth controls](ground_truth_controls.png)', '',
             '## Axial audit (equal view weight)', '', '| Scene · seed | Baseline MAE mm | Corrected MAE mm | Change |','| --- | ---: | ---: | ---: |']
    for r in axial['rows']:
        a,b=r['original_mae_mm'],r['corrected_mae_mm']
        text.append(f"| {r['room']} · {r['seed']} | {a:.2f} | {b:.2f} | {100*(b/a-1):+.1f}% |")
    text += ['', 'Surface replay currently covers Courtyard and Electro at two seeds. Office, Chess and Fire surface corrections and the prospective seed 1017 are absent from this release; no outcomes are imputed. The axial release has eight cases, and includes every available optimized case at its eight-pair milestone.', '',
             '## Provenance and limits', '',
             f'Checked design, replay and eight-pair release SHA-256 identities in both correction files; joined model-receipt and prediction identities to the released supplied-camera rows; checked valid-point counts against matched frozen controls. Unchanged surface replay agrees with published errors to a maximum absolute difference of {max_delta:.3g} mm. All axial means equal the arithmetic mean of their five view entries (tolerance 1e-8 mm).', '',
             'This is an archived CPU geometry replay, with $0 rental compute recorded. It supplies no new end-to-end GPU latency or memory measurement. Frozen-depth retention costs remain unmeasured. These scene/seed observations do not establish method generalization or an isolated connectivity effect.', '',
             'Sources: [surface](surface_08.json), [axial](axial_08.json), [matched frozen controls](../frozen/baselines_08.json), [forty-update release](../pairs_08.json).', '']
    (OUT/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    receipt={'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [*sources.values(),frozen_path,OUT/'surface_08.json',OUT/'axial_08.json']},'unchanged_replay_max_abs_mm':max_delta,'script_sha256':sha(Path(__file__)),'figure_sha256':sha(OUT/'ground_truth_controls.png')}
    (OUT/'report_checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__': main()
