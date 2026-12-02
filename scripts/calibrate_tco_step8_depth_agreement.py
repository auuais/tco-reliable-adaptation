"""Rebuild the depth-agreement calibration from the four prior development sites."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import tco_step8_depth_agreement as rule


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'results/tco_step8_holdout_v1'
CASES = ROOT / 'reports/tco_step8_holdout_v2/cases'
REPEATS = 21
MARGIN = 0.05
GRID = tuple(i / 1000 for i in range(151))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_prediction(directory, score_receipt=None):
    receipt_path = directory / 'complete.json'
    path = directory / 'prediction.npz'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    prediction_sha = sha(path)
    if prediction_sha != receipt['predictions_sha256']:
        raise ValueError(f'Prediction hash mismatch at {path}')
    if score_receipt is not None and sha(receipt_path) != score_receipt:
        raise ValueError(f'Score receipt mismatch at {path}')
    with np.load(path, allow_pickle=False) as prediction:
        args = [prediction[name] for name in ('depth', 'extrinsics', 'intrinsics')]
    elapsed = []
    result = rule.evaluate_step8(*args)
    for _ in range(REPEATS):
        start = perf_counter()
        again = rule.evaluate_step8(*args)
        elapsed.append(1000 * (perf_counter() - start))
        if result != again:
            raise ValueError('Nondeterministic agreement result')
    return dict(score=result['score'], supported_pairs=result['supported_pairs'],
                prediction_sha256=prediction_sha, receipt_sha256=sha(receipt_path),
                cpu_math_median_ms=median(elapsed))


def development(rooms, quality):
    cases = []
    for room in rooms:
        for seed in (7, 77):
            slug = room['slug']
            prefix = f's8_{slug}_{seed}'
            model = CASES / f'{prefix}_quality' / 'attempt01/model'
            earlier = quality[f'{prefix}_quality_step8']
            final = quality[f'{prefix}_quality']
            for score in (earlier, final):
                if score['input_sha256'] != room['input_sha256']:
                    raise ValueError(f'Score came from different inputs for {prefix}')
            if sha(model / 'complete.json') != final['receipt_sha256']:
                raise ValueError(f'Final score receipt mismatch for {prefix}')
            deltas = {key: (float(earlier[key]) / float(final[key])) - 1
                      for key in ('accuracy_mm', 'completeness_mm')}
            replay = read_prediction(model / 'step8/model', earlier['receipt_sha256'])
            standalone = read_prediction(CASES / f'{prefix}_resource_step8' / 'attempt01/model')
            cases.append(dict(room=slug, seed=seed, deltas=deltas, in_margin=max(deltas.values()) <= MARGIN,
                              replay=replay, standalone=standalone))
    return cases


def accepts(case, cutoff, readout):
    score = case[readout]['score']
    return score is not None and score <= cutoff


def counts(cases, cutoff, readout='replay'):
    stops = [case for case in cases if accepts(case, cutoff, readout)]
    false = [case for case in stops if not case['in_margin']]
    return dict(seed_runs=len(cases), sites=len({case['room'] for case in cases}),
                stopped=len(stops), sites_stopped=len({case['room'] for case in stops}),
                outside_margin=sum(not case['in_margin'] for case in cases),
                false_stops=len(false), sites_with_false_stop=len({case['room'] for case in false}))


def select(cases):
    candidates = [(cutoff, counts(cases, cutoff)) for cutoff in GRID]
    feasible = [(cutoff, tally) for cutoff, tally in candidates if not tally['false_stops']]
    if not feasible:
        raise ValueError('No cutoff met the development constraint')
    return max(feasible, key=lambda row: (row[1]['stopped'], -row[0]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    roster_path = PREVIOUS / 'input_roster.json'
    rooms = json.loads(roster_path.read_text(encoding='utf-8'))['fresh']
    quality_path = PREVIOUS / 'quality.csv'
    with quality_path.open(newline='', encoding='utf-8') as source:
        quality = {row['id']: row for row in csv.DictReader(source) if row['readout'] == 'native'}
    if len(rooms) != 4 or len({room['site_group'] for room in rooms}) != 4:
        raise ValueError('Expected four distinct development sites')
    cases = development(rooms, quality)
    cutoff = select(cases)
    if cutoff != rule.THRESHOLD:
        raise ValueError(f'Frozen rule cutoff differs from calibration: {cutoff}')
    folds = []
    for room in rooms:
        slug = room['slug']
        train = [case for case in cases if case['room'] != slug]
        test = [case for case in cases if case['room'] == slug]
        held_out_cutoff = select(train)
        folds.append(dict(held_out_site=slug, cutoff=held_out_cutoff, **counts(test, held_out_cutoff)))
    for case in cases:
        case.update(replay_stop=accepts(case, cutoff, 'replay'),
                    standalone_stop=accepts(case, cutoff, 'standalone'))
    source_paths = (Path(rule.__file__), Path(__file__), quality_path, roster_path)
    evidence = dict(
        schema='tco_step8_depth_agreement_calibration_v1', frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        input_source='Four prior ARKitScenes development sites, two seeds per site. Office and all new sites excluded.',
        method='Five-view native W2C reprojection with equal view weighting and a connected bilateral overlap graph.',
        selection='Maximize accepted development replay seed runs with zero false stops, smallest cutoff on ties.',
        threshold=cutoff, threshold_grid=dict(first=GRID[0], last=GRID[-1], increment=0.001), margin=MARGIN,
        grid_stride=rule.GRID_STRIDE, min_bilateral_overlap=rule.MIN_OVERLAP,
        min_baseline_to_depth=rule.MIN_BASELINE_TO_DEPTH, max_target_depth_spread=rule.MAX_TARGET_DEPTH_SPREAD,
        source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in source_paths},
        development=counts(cases, cutoff), leave_one_site_out=folds,
        standalone_check='Decision comparison only. Quality labels come from paired shared-trajectory scoring.',
        replay_standalone_decision_matches=sum(case['replay_stop'] == case['standalone_stop'] for case in cases),
        cpu_timing=f'{REPEATS} repetitions after one warmup with NumPy arrays resident in host memory.', cases=cases,
        limitations='Four independent sites. Seeds and projections within a site are dependent. '
                    'Self-consistency can persist despite jointly biased poses and depth. '
                    'CPU math timing excludes the model readout and transfer.'
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        output.write(json.dumps(evidence, indent=2, sort_keys=True) + '\n')
    print(f'{args.output} SHA256 {sha(args.output)}')


if __name__ == '__main__':
    main()
