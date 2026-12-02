"""Independently replay six-dataset reference geometry and paired summaries on CPU."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'

import numpy as np
from scipy.spatial import cKDTree

from prepare_tco_final_ln_data import array_signature
from tco_final_ln_protocol import ROOT, read, seal, sha


STUDY = 'tco_six120_v1'
PUBLIC = ROOT / 'results' / STUDY
PRIVATE = ROOT / 'reports' / STUDY
REGISTER = ROOT / 'manifests' / (STUDY + '.json')
METHODS = ('Full10', 'PackedStorage10', 'AdaptiveStep8')
COMPARISONS = tuple((candidate, control) for control, candidate in combinations(METHODS, 2))
DATASETS = ('argoverse2', 'arkitscenes', 'kitti', 'scenenn', 'sun3d', 'tum_rgbd')
DISTANCES = ('accuracy_mm', 'completeness_mm')
RESOURCES = ('supplied_scene_seconds', 'supplied_cold_seconds', 'scene_seconds', 'cold_seconds',
             'supplied_peak_allocated', 'supplied_peak_reserved', 'peak_allocated', 'peak_reserved',
             'occupied_seconds', 'attempt_occupied_seconds')
SEED = 2026120201
BOOTSTRAP_DRAWS = 10_000
TOLERANCE_PERCENT = 5.
GEOMETRY_REPLAY_TOLERANCE_MM = .1


def check(condition, message):
    if not condition:
        raise ValueError(message)


def independent_metric(prediction, reference):
    """Reconstruct Phase 1 from masked Nx3 coordinates and public Open3D ICP."""
    import open3d as o3d

    p, g = prediction, reference
    u, v = p.mean(axis=0), g.mean(axis=0)
    p_centered, g_centered = p - u, g - v
    variance = np.square(p_centered).sum(axis=1).mean()
    basis, singular, projected = np.linalg.svd(g_centered.T @ p_centered / len(p))
    sign = 1. if np.linalg.det(basis @ projected) >= 0 else -1.
    factors = np.array([1., 1., sign])
    rotation = (basis * factors) @ projected
    magnitude = (singular @ factors) / variance
    # Apply the fitted similarity to the original coordinates in float64.  Subtracting
    # the float32 centroid before applying it loses precision near the hard ICP radius.
    translation = v - (magnitude * rotation) @ u
    p_aligned = magnitude * np.einsum('ij,kj->ik', p, rotation) + translation
    pred = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p_aligned))
    truth = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(g.astype(np.float64)))
    fit = o3d.pipelines.registration.registration_icp(pred, truth, .1, np.eye(4),
          o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pred.transform(fit.transformation)
    p_aligned = np.asarray(pred.points)
    accuracy = cKDTree(g).query(p_aligned, workers=2)[0].mean() * 1000
    completeness = cKDTree(p_aligned).query(g, workers=2)[0].mean() * 1000
    return dict(accuracy_mm=float(accuracy), completeness_mm=float(completeness),
                sim3_scale=float(magnitude), rigid_icp_fitness=float(fit.fitness))


def validate_terminal(row, private=PRIVATE):
    attempt = private / 'cases' / row['attempt_path']
    terminal_path = attempt / 'terminal.json'
    terminal = read(terminal_path)
    ident = row['id']
    check(sha(terminal_path) == row['terminal_sha256'] and terminal['id'] == ident
          and terminal['status'] == row['status'] and terminal['occupied_seconds'] == row['occupied_seconds'],
          f'Released outcome differs from launcher receipt {ident}')
    if terminal['status'] != 'completed':
        return
    complete_path = attempt / 'model/complete.json'
    worker = read(complete_path)
    check(sha(complete_path) == terminal['complete_sha256'] == row['receipt_sha256'], f'Worker completion digest changed {ident}')
    check(abs(worker['shared_model_seconds'] + worker['primary_readout_seconds'] - worker['scene_seconds']) < 1e-5
          and abs(worker['shared_model_seconds'] + worker['supplied_readout_seconds'] - worker['supplied_scene_seconds']) < 1e-5
          and 0 < worker['scene_seconds'] <= worker['cold_seconds'] <= terminal['attach_seconds'] <= terminal['occupied_seconds']
          and terminal['occupied_seconds'] <= 210, f'Warm/cold stopwatch inconsistency {ident}')
    if row['deployment'] != 'AdaptiveStep8':
        check(worker['completed_adam_updates'] == 10 and 'gate_timings' not in worker, f'Unexpected control instrumentation {ident}')
        return
    times = worker['gate_timings']
    stages = ['boundary_sync_seconds', 'decoder_camera_depth_seconds', 'cpu_transfer_seconds', 'cpu_gate_seconds']
    check(0 <= times['total_seconds'] <= worker['shared_model_seconds']
          and abs(sum(times[key] for key in stages) - times['total_seconds']) < .005
          and worker['gate_archive_seconds'] >= 0 and worker['gate_archive_seconds'] < terminal['occupied_seconds']
          and (worker['completed_adam_updates'] == 8) == worker['decision']['stop_at_8'],
          f'Adaptive warm gate or branch accounting mismatch {ident}')


def read_blocks(dataset):
    rows_file = PUBLIC / dataset / 'rows.json'
    predictions_file = rows_file.with_name('predictions.json')
    if not rows_file.is_file():
        return None
    output = read(rows_file)
    predictions = read(predictions_file)
    shard_file = REGISTER.with_suffix('') / (dataset + '.json')
    shard = read(shard_file)
    check(output['study_sha256'] == predictions['study_sha256'] == shard['study_sha256'] == sha(REGISTER),
          f'Wrong study for {dataset}')
    check(output['dataset_manifest_sha256'] == predictions['dataset_manifest_sha256'] == sha(shard_file) and
          output['predictions_sha256'] == sha(predictions_file), f'Wrong score provenance for {dataset}')
    by_prediction = {r['id']: r for r in predictions['rows']}
    check(len(by_prediction) == len(output['rows']) == 60, f'Wrong scheduled deployment count {dataset}')
    blocks = defaultdict(dict)
    for row in output['rows']:
        predicted = by_prediction[row['id']]
        check(all(row[k] == v for k, v in predicted.items()), f'Scored row changed its prediction manifest {row["id"]}')
        check(row['deployment'] not in blocks[row['slug']], f'Duplicate deployment {row["id"]}')
        validate_terminal(row)
        score_path = PRIVATE / 'scores' / dataset / (row['id'] + '.json')
        if row['status'] != 'completed':
            check(row['score_status'] == 'prediction_missing' and not score_path.exists(), f'Scored a failed deployment {row["id"]}')
        else:
            check(sha(score_path) == row['score_sha256'], f'Unexpected score file bytes {row["id"]}')
            score = read(score_path)
            check(score['id'] == row['id'] and score['model_receipt_sha256'] == row['receipt_sha256']
                  and score.get('geometry') == row['geometry'] and score['status'] == row['score_status'],
                  f'Public outcome differs from private score receipt {row["id"]}')
        blocks[row['slug']][row['deployment']] = row
    check(len(blocks) == 20 and all(set(block) == set(METHODS) for block in blocks.values()), f'Wrong paired block structure {dataset}')
    for slug, block in blocks.items():
        ids = ('input_sha256', 'reference_sha256', 'input_file_sha256', 'reference_file_sha256', 'seed')
        check(all(len({row[key] for row in block.values()}) == 1 for key in ids), f'Comparison uses different input {slug}')
    return blocks, Path(shard['packets'])


def replay_triplet(dataset, blocks, packet_root):
    import open3d as o3d

    def eligible(block):
        return all(row['status'] == 'completed' and row['score_status'] == 'scored' for row in block.values())

    slug = next((key for key in sorted(blocks) if eligible(blocks[key])), None)
    if slug is None:
        return dict(status='no_complete_scored_triplet')
    block = blocks[slug]
    base = block[METHODS[0]]
    paths = {field: packet_root / category / (slug + '.npz') for field, category in
             (('input_file_sha256', 'model'), ('reference_file_sha256', 'reference'))}
    check(all(sha(path) == base[field] for field, path in paths.items()), f'Changed packet bytes for {dataset}/{slug}')
    with np.load(paths['input_file_sha256'], allow_pickle=False) as model:
        check(array_signature(dict(rgb=model['images'], poses=model['extrs'], intrinsics=model['intrs'])) ==
              base['input_sha256'], f'Changed calibration and RGB arrays {slug}')
    with np.load(paths['reference_file_sha256'], allow_pickle=False) as truth:
        surface, mask = truth['pointclouds'], truth['valid_mask']
    check(array_signature(dict(surface=surface, mask=mask)) == base['reference_sha256'], f'Changed reference arrays {slug}')
    check(mask.reshape(5,-1).sum(1).tolist() == base['valid_reference_points_per_view'], f'Changed reference view support {slug}')
    by_method = {}
    reference = surface[mask]
    for method, row in block.items():
        directory = PRIVATE / 'cases' / row['attempt_path'] / 'model'
        receipt = read(directory / 'complete.json')
        check(row['receipt_sha256'] == sha(directory / 'complete.json') and receipt['id'] == row['id'] and
              row['completed_adam_updates'] == receipt['completed_adam_updates'], f'Model receipt changed {row["id"]}')
        pp, rp = (directory / filename for filename in ('prediction.npz', 'readouts.npz'))
        check(sha(pp) == row['predictions_sha256'] == receipt['predictions_sha256'] and
              sha(rp) == row['readouts_sha256'] == receipt['readouts_sha256'], f'Model arrays changed {row["id"]}')
        with np.load(pp, allow_pickle=False) as native, np.load(rp, allow_pickle=False) as supplied:
            check(array_signature(dict(native)) == receipt['output_sha256'] and
                  array_signature(dict(supplied)) == receipt['readouts_array_sha256'], f'Prediction array hashes changed {row["id"]}')
            clouds = {'native': native['canonical'], 'supplied': supplied['canonical_supplied']}
        outcomes = {}
        for camera, cloud in clouds.items():
            check(cloud.shape == surface.shape and cloud.dtype == np.float32 and np.isfinite(cloud).all(),
                  f'Unexpected prediction geometry {row["id"]}')
            estimate = independent_metric(cloud[mask], reference)
            residual = {k: estimate[k] - row['geometry'][camera][k] for k in DISTANCES}
            check(max(map(abs, residual.values())) <= GEOMETRY_REPLAY_TOLERANCE_MM,
                  f'Independent geometry replay mismatch {row["id"]}/{camera}: {residual}')
            outcomes[camera] = dict(replay=estimate, released={k: row['geometry'][camera][k] for k in DISTANCES},
                                    residual_mm=residual)
        by_method[method] = dict(model_receipt_sha256=row['receipt_sha256'], prediction_sha256=row['predictions_sha256'],
                                 readouts_sha256=row['readouts_sha256'], updates=row['completed_adam_updates'],
                                 status=row['status'], outcomes=outcomes)
    return dict(status='replayed', slug=slug, row_selection='Lexicographically first complete scored triplet',
                reference_sha256=base['reference_sha256'], valid_reference_count=len(reference),
                open3d_version=o3d.__version__, methods=by_method)


def clustered(values):
    by_site = defaultdict(lambda: defaultdict(list))
    for site, rec, value in values:
        by_site[site][rec].append(value)
    return np.array([np.mean([np.mean(members) for members in group.values()]) for group in by_site.values()])


def aggregate_by(values, rng):
    if not values or any(not group for group in values):
        return None
    groups = [clustered(group) for group in values]
    samples = [group[rng.integers(0, len(group), size=(BOOTSTRAP_DRAWS, len(group)))].mean(axis=1) for group in groups]
    distribution = np.mean(samples, axis=0)
    return dict(mean=float(np.mean([group.mean() for group in groups])),
                ci95=np.quantile(distribution, (.025, .975)).tolist(),
                one_sided_lower95=float(np.quantile(distribution, .05)),
                one_sided_upper95=float(np.quantile(distribution, .95)),
                datasets=len(groups), sites=sum(map(len, groups)), windows=sum(map(len, values)))


def measure(blocks, candidate, control, readout, endpoint, common):
    percent, mm, cand, ctrl, logratios = [], [], [], [], []
    which = METHODS if common else (candidate, control)
    for slug, block in sorted(blocks.items()):
        if not all(block[method]['score_status'] == 'scored' for method in which):
            continue
        a = float(block[candidate]['geometry'][readout][endpoint])
        b = float(block[control]['geometry'][readout][endpoint])
        check(a > 0 and b > 0 and np.isfinite(a) and np.isfinite(b), f'Invalid matched metric {slug}')
        meta = str(block[candidate]['site_group']), block[candidate].get('recording', slug)
        percent.append((*meta, 100 * (a / b - 1)))
        mm.append((*meta, a - b))
        cand.append((*meta, a))
        ctrl.append((*meta, b))
        logratios.append((*meta, float(np.log(a) - np.log(b))))
    return dict(percent=percent, mm=mm, candidate_mm=cand, control_mm=ctrl, logratios=logratios)


def summary(block_groups, candidate, control, readout, endpoint, common):
    rng = np.random.default_rng(SEED)
    collections = [measure(blocks, candidate, control, readout, endpoint, common) for blocks in block_groups]
    comparisons = {key: aggregate_by([group[key] for group in collections], rng) for key in collections[0]}
    percent = comparisons.get('percent')
    if percent is not None:
        percent['windows_over_5_percent'] = sum(pct > TOLERANCE_PERCENT for g in collections for _, _, pct in g['percent'])
        percent['mean_vs_5_percent'] = ('upper_at_or_below_5' if percent['one_sided_upper95'] <= TOLERANCE_PERCENT
                                       else 'lower_above_5' if percent['one_sided_lower95'] > TOLERANCE_PERCENT
                                       else 'uncertain')
    if comparisons['logratios'] is not None:
        comparisons['primary_geometric_ratio_replayed'] = float(np.exp(comparisons.pop('logratios')['mean']))
    else:
        comparisons.pop('logratios')
        comparisons['primary_geometric_ratio_replayed'] = None
    return comparisons


def worst_count(blocks, candidate, control, readout, common):
    methods = METHODS if common else (candidate, control)
    count = over = 0
    for members in blocks.values():
        if not all(members[method]['score_status'] == 'scored' for method in methods):
            continue
        count += 1
        a, b = (members[method]['geometry'][readout] for method in (candidate, control))
        over += any(100 * (a[field] / b[field] - 1) > TOLERANCE_PERCENT for field in DISTANCES)
    return dict(scored_pairs=count, over_5_percent_on_either_endpoint=over)


def total_worst_counts(block_groups, candidate, control, readout, common):
    total = Counter()
    for blocks in block_groups:
        total.update(worst_count(blocks, candidate, control, readout, common))
    return dict(total)


def resource_value(row, key):
    if key == 'attempt_occupied_seconds':
        return row.get('occupied_seconds')
    if row['status'] != 'completed':
        return None
    if key == 'supplied_cold_seconds':
        return row['cold_seconds'] - row['scene_seconds'] + row['supplied_scene_seconds']
    return row.get(key)


def resource_reduction(block_groups, candidate, control, common):
    results = {}
    methods = METHODS if common else (candidate, control)
    for key in RESOURCES:
        datasets = []
        count = 0
        for blocks in block_groups:
            values = []
            for slug, row in sorted(blocks.items()):
                measured = {m: resource_value(row[m], key) for m in methods}
                if all(x is not None and x > 0 for x in measured.values()):
                    site, recording = str(row[candidate]['site_group']), row[candidate].get('recording', slug)
                    values.append((site, recording, np.log(measured[candidate]) - np.log(measured[control])))
            datasets.append(values)
            count += len(values)
        results[key] = (dict(ratio=float(np.exp(np.mean([clustered(group).mean() for group in datasets]))), pairs=count)
                        if all(datasets) else None)
    return results


def summarize(block_groups):
    results = {}
    for candidate, control in COMPARISONS:
        result = {}
        for mode in ('pairwise', 'common_triple'):
            common = mode == 'common_triple'
            readouts = {}
            for camera in ('supplied', 'native'):
                endpoints = {field: summary(block_groups, candidate, control, camera, field, common)
                             for field in DISTANCES}
                endpoints['individual_tolerance'] = total_worst_counts(block_groups, candidate, control, camera, common)
                readouts[camera] = endpoints
            readouts['resource_geometric_replayed'] = resource_reduction(block_groups, candidate, control, common)
            result[mode] = readouts
        results[f'{candidate} vs {control}'] = result
    return results


def outcomes(blocks):
    results = {}
    for method in METHODS:
        rows = [block[method] for block in blocks.values()]
        incidents = []
        for row in rows:
            if row['status'] == 'completed' and row['score_status'] == 'scored':
                continue
            attempt = PRIVATE / 'cases' / row['attempt_path']
            terminal = read(attempt / 'terminal.json')
            worker_file = attempt / 'model/failed.json'
            incidents.append(dict(id=row['id'], model_status=row['status'], score_status=row['score_status'],
                                  worker_status=terminal['worker_status'], stage=terminal['phase'],
                                  occupied_seconds=terminal['occupied_seconds'], launcher_error=terminal.get('error'),
                                  cleanup_error=terminal.get('cleanup_error'), score_error=row.get('score_error'),
                                  worker_error=read(worker_file) if worker_file.is_file() else None))
        results[method] = dict(model=dict(Counter(row['status'] for row in rows)),
                               score=dict(Counter(row['score_status'] for row in rows)), incidents=incidents,
                               observed_stops=sum(row.get('decision', {}).get('stop_at_8', False) for row in rows))
    return results


def adaptive_branch_accounting(blocks):
    result = {}
    for stop in (True, False):
        rows = [block for block in blocks.values() if block['AdaptiveStep8']['status'] == 'completed' and
                block['AdaptiveStep8']['decision']['stop_at_8'] == stop]
        paired = [block for block in rows if block['PackedStorage10']['status'] == 'completed']
        gate = [block['AdaptiveStep8']['gate_timings']['total_seconds'] for block in rows]
        delta = [block['AdaptiveStep8']['supplied_scene_seconds'] - block['PackedStorage10']['supplied_scene_seconds']
                 for block in paired]
        result['stop_at_8' if stop else 'fallback_to_10'] = dict(
            observed=len(rows), gate_seconds_median=float(np.median(gate)) if gate else None,
            delivered_warm_pairs=len(paired), supplied_warm_delta_seconds_median=float(np.median(delta)) if delta else None,
            **worst_count({str(i): row for i, row in enumerate(rows)}, 'AdaptiveStep8', 'PackedStorage10', 'supplied', False))
    return result


def compare_registered(primary, independent, ratios):
    for comparison, by_mode in independent.items():
        for mode, cameras in by_mode.items():
            primary_mode = 'pairwise' if mode == 'pairwise' else 'all_three'
            for camera in ('supplied', 'native'):
                values = cameras[camera]
                for endpoint in DISTANCES:
                    r0 = primary[comparison][primary_mode][f'{camera}_{endpoint}']
                    r1 = values[endpoint]['primary_geometric_ratio_replayed']
                    if r0 is None:
                        check(r1 is None, f'Independent/registered reduction disagrees on availability {comparison}')
                        continue
                    check(r1 is not None and abs(r0['ratio'] - r1) < 1e-12 and
                          r0['pairs'] == values[endpoint]['percent']['windows'], f'Primary reduction mismatch {comparison}')
                    ratios.append(abs(r0['ratio'] - r1))
            for endpoint, actual in cameras['resource_geometric_replayed'].items():
                expected = primary[comparison][primary_mode][endpoint]
                if expected is None:
                    check(actual is None, f'Resource availability differs {comparison}/{endpoint}')
                else:
                    check(actual is not None and actual['pairs'] == expected['pairs'] and
                          abs(actual['ratio'] - expected['ratio']) < 1e-12, f'Resource ratio differs {comparison}/{endpoint}')
                    ratios.append(abs(actual['ratio'] - expected['ratio']))


def chart(datasets, primary):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = dict(argoverse2='Argoverse 2', arkitscenes='ARKitScenes', kitti='KITTI',
                 scenenn='SceneNN', sun3d='SUN3D', tum_rgbd='TUM RGB-D')
    colors = dict(PackedStorage10='#126782', AdaptiveStep8='#D05625')
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1), sharey=True)
    plt.subplots_adjust(left=.22, right=.98, bottom=.18, top=.79, wspace=.19)
    for col, (axis, title) in enumerate(zip(axes, ('Accuracy', 'Completeness', 'Warm scene time'))):
        axis.axvline(0, color='#687887', linewidth=.9, zorder=0)
        if col < 2:
            axis.axvline(TOLERANCE_PERCENT, color='#9D6E45', linestyle='--', linewidth=.9, zorder=0)
        axis.set_title(title, fontweight='bold', pad=10)
        axis.grid(axis='y', alpha=.24)
        axis.tick_params(axis='y', length=0, pad=8)
        axis.set_xlabel('Change vs Full10 (%)')
        for side in ('top', 'right', 'left'):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(list(range(len(datasets))))
    labels = []
    for index, (name, details) in enumerate(datasets.items()):
        full, packed, adapt = [details['outcomes'][arm]['score'].get('scored', 0) for arm in METHODS]
        labels.append(f'{names[name]}  {full}/{packed}/{adapt}')
        for method, offset in [('PackedStorage10', -.12), ('AdaptiveStep8', .12)]:
            contrast = f'{method} vs Full10'
            by_endpoint = details['paired'][contrast]['common_triple']['supplied']
            recorded = primary['datasets'][name]['comparisons'][contrast]['all_three']['supplied_scene_seconds']
            time = None if recorded is None else dict(mean=100 * (recorded['ratio'] - 1),
                                                       ci95=[100 * (z - 1) for z in recorded['ci95']])
            vals = [by_endpoint[key]['percent'] for key in DISTANCES] + [time]
            for axis, estimate in zip(axes, vals):
                if estimate is None:
                    continue
                lo, hi = estimate['ci95']
                value = estimate['mean']
                axis.plot([lo, hi], [index + offset] * 2, color=colors[method], linewidth=1.5)
                axis.scatter(value, index + offset, color=colors[method], s=27, edgecolor='white', linewidth=.5, zorder=3)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.text(.02, .955, 'Matched five-view transfer across six datasets', fontsize=19, fontweight='bold')
    fig.text(.02, .9, 'Common-triplet comparisons. Labels show scored Full10 / PackedStorage10 / AdaptiveStep8 out of 20.', fontsize=10)
    handles = [Line2D([0], [0], marker='o', color=colors[m], label=m) for m in METHODS[1:]]
    handles.append(Line2D([0], [0], color='#9D6E45', linestyle='--', label='5% geometry tolerance'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.58, .872), ncol=3, frameon=False)
    fig.text(.02, .031, 'Quality uses arithmetic changes on scored triplets. Time uses geometric changes on completed '
             'triplets. Bars show descriptive 95% site-bootstrap intervals.', fontsize=9)
    output = PUBLIC / 'independent_cross_dataset.png'
    fig.savefig(output, dpi=200, facecolor='white')
    plt.close(fig)
    return output


def complete_scored(block):
    return set(block) == set(METHODS) and all(row['status'] == 'completed' and row['score_status'] == 'scored'
                                            for row in block.values())


def recovered_blocks(dataset, first, schedule, recovery_summary, schedule_sha, root, eligible):
    scheduled = {row['slug'] for row, _ in schedule['schedule']}
    check(scheduled == eligible and len(scheduled) == recovery_summary['eligible_windows'],
          f'Recovery eligibility changed for {dataset}')
    predictions_path = root / dataset / 'predictions.json'
    score_file = predictions_path.with_name('rows.json')
    if not scheduled:
        check(not score_file.is_file() and not recovery_summary['windows'], f'Unexpected recovery score rows {dataset}')
        return {}, None
    scores = read(score_file)
    predictions = read(predictions_path)
    shard = REGISTER.with_suffix('') / root.name / (dataset + '.json')
    check(scores['schedule_sha256'] == predictions['study_sha256'] == schedule_sha and
          scores['predictions_sha256'] == sha(predictions_path) and predictions['dataset_manifest_sha256'] == sha(shard),
          f'Unlinked recovery scores {dataset}')
    originals = {row['id']: row for row in predictions['rows']}
    check(len(originals) == len(scores['rows']) == 3 * len(scheduled), f'Wrong recovery outcomes count {dataset}')
    private = PRIVATE / root.name
    blocks = defaultdict(dict)
    for row in scores['rows']:
        prediction = originals[row['id']]
        slug, method = row['slug'], row['deployment']
        check(method not in blocks[slug] and slug in scheduled and row['pass_name'] == root.name and
              all(row[key] == val for key, val in prediction.items()), f'Repeated or changed recovery outcome {row["id"]}')
        check(all(row[k] == first[slug][method][k] for k in ('input_sha256', 'reference_sha256', 'seed')),
              f'Recovery changed inputs or seed {row["id"]}')
        validate_terminal(row, private)
        if row['status'] == 'completed':
            private_score = private / 'scores' / dataset / (row['id'] + '.json')
            evidence = read(private_score)
            check(sha(private_score) == row['score_sha256'] and evidence.get('geometry') == row['geometry'] and
                  evidence['status'] == row['score_status'] and evidence['model_receipt_sha256'] == row['receipt_sha256'],
                  f'Recovery score receipt changed {row["id"]}')
        else:
            check(row['score_status'] == 'prediction_missing', f'Scored failed recovery {row["id"]}')
        blocks[slug][method] = row
    expected_complete = {row['slug'] for row in recovery_summary['windows'] if row['all_three_scored']}
    calculated_complete = {slug for slug, block in blocks.items() if complete_scored(block)}
    check(set(blocks) == scheduled and calculated_complete == expected_complete and
          len(calculated_complete) == recovery_summary['all_three_scored'], f'Supplemental summary coverage mismatch {dataset}')
    return blocks, sha(score_file)


def recovery_sensitivity(first_sets):
    root = PUBLIC / 'supplemental_recovery'
    summary_path = root / 'summary.json'
    if not summary_path.is_file():
        return
    summary = read(summary_path)
    schedule_file = REGISTER.with_suffix('') / 'supplemental_recovery_schedule.json'
    schedule = read(schedule_file)
    schedule_sha = sha(schedule_file)
    check(schedule_sha == summary['schedule_sha256'] and schedule['first_study_sha256'] == sha(REGISTER) and
          summary['first_attempt_report']['sha256'] == sha(PUBLIC / 'report.md'), 'Recovery not linked to first-attempt release')
    groups, details = [], {}
    by_dataset = {}
    for dataset, first in first_sets.items():
        reported = summary['summary'][dataset]
        eligible = {slug for slug, block in first.items() if any(row['status'] != 'completed' for row in block.values())}
        recovery, file_sha = recovered_blocks(dataset, first, schedule['groups'][dataset], reported, schedule_sha, root, eligible)
        kept = {slug: block for slug, block in first.items() if complete_scored(block)}
        added = {slug: block for slug, block in recovery.items() if complete_scored(block)}
        check(not set(kept) & set(added), f'Recovery and initial triplets overlap {dataset}')
        coverage = kept | added
        by_dataset[dataset] = coverage
        groups.append(coverage)
        each = {method: sum(first[slug][method]['score_status'] == 'scored' or
                            slug in recovery and recovery[slug][method]['score_status'] == 'scored' for slug in first)
                for method in METHODS}
        details[dataset] = dict(planned=len(first), first_pass_triplets=len(kept), recovery_triplets_added=len(added),
                                unique_scored_triplets=len(coverage), unresolved_windows=sorted(set(first)-set(coverage)),
                                recovery_eligible_windows=reported['eligible_windows'], recovery_rows_sha256=file_sha,
                                individually_scored_by_arm_either_pass=each, sites=len({str(b[METHODS[0]]['site_group'])
                                                                                       for b in coverage.values()}),
                                eligible_triplet_pass={**dict.fromkeys(kept,'first'), **dict.fromkeys(added,'recovery')},
                                same_attempt_comparisons=summarize([coverage]))
    counts = {field: sum(value[field] for value in details.values()) for field in
              ('planned', 'first_pass_triplets', 'recovery_triplets_added', 'unique_scored_triplets')}
    audit = dict(title='Descriptive sensitivity of first complete same-pass triplet per unique window',
                 primary_first_attempt_unchanged=True, recovery_schedule_sha256=schedule_sha,
                 official_recovery_summary_sha256=sha(summary_path), overall_coverage=counts, datasets=details,
                 equal_dataset_effects=summarize(groups))
    path = PUBLIC / 'independent_recovery_sensitivity.json'
    seal(path, audit)
    print('Independent recovery coverage', path, counts, flush=True)
    return by_dataset


def completion_sensitivity(first_sets, through_recovery):
    if through_recovery is None:
        return
    root = PUBLIC / 'completion_only'
    summary_path = root / 'summary.json'
    if not summary_path.is_file():
        return
    summary = read(summary_path)
    schedule_file = REGISTER.with_suffix('') / 'completion_only_schedule.json'
    schedule = read(schedule_file)
    schedule_sha = sha(schedule_file)
    check(schedule_sha == summary['schedule_sha256'], 'Third-pass summary references the wrong schedule')
    groups, details = [], {}
    for dataset, first in first_sets.items():
        previous = through_recovery[dataset]
        eligible = set(first) - set(previous)
        completion, score_sha = recovered_blocks(dataset, first, schedule['groups'][dataset],
                                                   summary['summary'][dataset], schedule_sha, root, eligible)
        added = {slug: block for slug, block in completion.items() if complete_scored(block)}
        check(not set(added) & set(previous), f'Third-pass union counts a case twice {dataset}')
        coverage = previous | added
        groups.append(coverage)
        choice = {slug: block[METHODS[0]].get('pass_name', 'first') for slug, block in coverage.items()}
        counts = Counter(choice.values())
        details[dataset] = dict(planned=len(first), first_pass_triplets=counts['first'],
                                recovery_triplets_added=counts['supplemental_recovery'],
                                completion_only_triplets_added=counts['completion_only'], unique_scored_triplets=len(coverage),
                                unresolved_windows=sorted(set(first)-set(coverage)), chosen_complete_triplet_pass=choice,
                                completion_rows_sha256=score_sha, same_attempt_comparisons=summarize([coverage]))
    counts = {field: sum(value[field] for value in details.values()) for field in
             ('planned', 'first_pass_triplets', 'recovery_triplets_added', 'completion_only_triplets_added', 'unique_scored_triplets')}
    result = dict(title='Descriptive sensitivity through the completion-only pass',
                  pair_policy='First complete same-pass triplet wins; each source window contributes at most once. '
                              'First-pass and official recovery outcomes stay separately frozen.',
                  completion_schedule_sha256=schedule_sha, official_completion_summary_sha256=sha(summary_path),
                  independent_recovery_sensitivity_sha256=sha(PUBLIC / 'independent_recovery_sensitivity.json'),
                  datasets=details, overall_coverage=counts, equal_dataset_effects=summarize(groups))
    path = PUBLIC / 'independent_completion_sensitivity.json'
    seal(path, result)
    print('Independent completion-only coverage', path, counts, flush=True)


def main():
    from run_profiled_d1_local import host_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-all', action='store_true')
    args = parser.parse_args()
    datasets, groups, missing = {}, [], []
    blocks_by_dataset = {}
    source = PUBLIC / 'summary.json'
    official = read(source) if source.exists() else None
    ratios = []
    for name in DATASETS:
        ready = read_blocks(name)
        if ready is None:
            missing.append(name)
            continue
        blocks, packets = ready
        stored = PUBLIC / name / 'independent_triplet_replay.json'
        if stored.exists():
            prior = read(stored)
            check(prior['rows_sha256'] == sha(PUBLIC / name / 'rows.json'), f'Previous replay uses a changed source {name}')
            replay = prior['replay']
        else:
            with host_lock():
                replay = replay_triplet(name, blocks, packets)
            seal(stored, dict(rows_sha256=sha(PUBLIC / name / 'rows.json'), replay=replay))
        comparisons = summarize([blocks])
        if official and name in official['datasets']:
            compare_registered(official['datasets'][name]['comparisons'], comparisons, ratios)
        groups.append(blocks)
        blocks_by_dataset[name] = blocks
        datasets[name] = dict(outcomes=outcomes(blocks), paired=comparisons, replay_sha256=sha(stored),
                              adaptive_gate_accounting=adaptive_branch_accounting(blocks),
                              rows_sha256=sha(PUBLIC / name / 'rows.json'))
    if args.require_all:
        check(not missing and official is not None, 'All registered score shards and the primary summary are required')
    totals = summarize(groups) if groups and not missing else None
    if official and totals:
        compare_registered(official['cross_dataset_comparisons'], totals, ratios)
        for name in datasets:
            for method in METHODS:
                ref = official['datasets'][name]['methods'][method]
                local = datasets[name]['outcomes'][method]
                check(ref['model_outcomes'] == local['model'] and ref['score_outcomes'] == local['score'],
                      f'Method failure coverage differs {name}/{method}')
    result = dict(study_sha256=sha(REGISTER), audited_source_sha256=sha(__file__),
                  independent_audit_scope_sha256=sha(PUBLIC / 'independent_audit_scope.json'),
                  primary_summary_sha256=sha(source) if official else None,
                  checked_primary_ratio_count=len(ratios), max_primary_ratio_difference=max(ratios, default=None),
                  completed_datasets=list(datasets), missing_datasets=missing,
                  comparison_protocol='Paired arithmetic percent and millimetre differences, independently replayed '
                                      'geometric point estimates, no imputation; equal recording means within each '
                                      'site, equal sites per dataset, equal dataset means. Descriptive percentile '
                                      'bootstrap resamples site units within datasets.',
                  datasets=datasets, equal_dataset_comparisons=totals)
    tag = ('partial_' + str(len(datasets))) if missing else 'complete' if official else 'awaiting_primary'
    output = PUBLIC / f'independent_audit_{tag}.json'
    seal(output, result)
    if official and totals:
        chart(datasets, official)
        through_recovery = recovery_sensitivity(blocks_by_dataset)
        completion_sensitivity(blocks_by_dataset, through_recovery)
    print('Independent audit', output, 'datasets', list(datasets), 'pending', missing, flush=True)


if __name__ == '__main__':
    main()
