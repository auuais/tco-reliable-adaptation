"""Launch and summarize the registered RTX 3080 projection retention pilot."""
import argparse
from pathlib import Path
from statistics import median
import subprocess
import time

import numpy as np

from run_profiled_d0_local import DOCKER, ensure_stopped
from run_profiled_d1_local import host_lock
from run_tco_final_ln_local import device, docker_base, mount
from tco_final_ln_protocol import IMAGE, ROOT, read, seal, sha
from tco_robot_stage1 import STAGE as INPUT_STAGE, STIMULI


PUBLIC = ROOT / 'results/tco_robot_latency_v1/stage2'
PRIVATE = ROOT / '.build/tco_robot_latency_v1/stage2'


def design(registry, mode, projection_plans, patch_embed):
    windows = []

    def add(stimulus, budget, repeat, role='timed'):
        packet = registry[stimulus]
        index = len(windows)
        job = dict(packet['job'], id=f'{index:02d}_{stimulus}_{budget}',
                   stimulus=stimulus, seed=7, repeat=repeat, role=role)
        windows.append(dict(job=job, packet=f'/packets/{stimulus}.npz', budget_mib=budget))

    if mode == 'diagnostic':
        for stimulus in STIMULI:
            add(stimulus, 0, 0, 'diagnostic')
    else:
        add('drive0061', 0, 0, 'warmup')
        for repeat in (1, 2):
            stimuli = STIMULI if repeat == 1 else STIMULI[::-1]
            for stimulus in stimuli:
                offset = STIMULI.index(stimulus)
                budgets = (0, 256, 512)
                budgets = budgets[offset:] + budgets[:offset]
                for budget in budgets if repeat == 1 else budgets[::-1]:
                    add(stimulus, budget, repeat, 'verification' if mode == 'verify' else 'timed')
    return dict(mode=mode, resident_patch_embed=patch_embed, projection_plans=projection_plans, windows=windows)


def launch(name, mode, plans, patch_embed):
    registry = read(INPUT_STAGE / 'inputs.json')
    case = PRIVATE / name
    case.mkdir(parents=True, exist_ok=False)
    plan = design(registry, mode, plans, patch_embed)
    seal(case / 'plan.json', plan)
    container = 'tco-robot-projection-' + name
    cmd = docker_base(container, True)
    for key, entry in registry.items():
        source = Path(entry['model'])
        if sha(source) != entry['model_sha256']:
            raise RuntimeError(f'Input model packet digest changed for {key}')
        cmd += mount(source, f'/packets/{key}.npz')
    cmd += mount(Path('E:/ResearchData/TCO/checkpoints/VGGT-1B'), '/data/checkpoints/VGGT-1B')
    cmd += mount(case, '/case', writable=True)
    cmd += [IMAGE, 'python', '-u', 'scripts/tco_robot_projection_runner.py', 'run', '/case/plan.json', '/case/windows']
    scripts = ('tco_robot_projection.py', 'tco_robot_projection_runner.py', 'tco_robot_resident_worker.py')
    seal(case / 'start.json', dict(command=cmd, gpu=device(), image=IMAGE,
                                    script_sha256={file: sha(ROOT / 'scripts' / file) for file in scripts}))
    start = time.monotonic()
    created = False
    rc = None
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
        created = True
        with (case / 'worker.log').open('wb') as log:
            process = subprocess.run(DOCKER + ['start', '-a', container], stdout=log, stderr=subprocess.STDOUT,
                                     timeout=100 + 255 * len(plan['windows']))
        rc = process.returncode
    finally:
        if created:
            ensure_stopped(container)
        seal(case / 'terminal.json', dict(exit_code=rc, seconds=time.monotonic()-start, gpu=device()))


def gradient_difference(verify, base, candidate):
    def load(row):
        return verify / row['id'] / 'signed_gradients.npz'
    with np.load(load(base)) as a, np.load(load(candidate)) as b:
        if not np.array_equal(a['names'], b['names']):
            raise RuntimeError('Signed gradient identities differ')
        rows = {}
        for update in ('update_1', 'update_10'):
            left, right = a[update].astype(np.float64), b[update].astype(np.float64)
            difference = left - right
            rows[update] = dict(equal=np.array_equal(left, right),
                                relative_l2=float(np.linalg.norm(difference) / np.linalg.norm(left)),
                                max_abs=float(np.max(np.abs(difference))),
                                cosine=float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))))
        return rows


def summarize(case, publication):
    folder = case / 'windows'
    plan = read(case / 'plan.json')
    rows = []
    for window in plan['windows']:
        job = window['job']
        directory = folder / job['id']
        row = dict(id=job['id'], stimulus=job['stimulus'], repeat=job['repeat'], role=job['role'],
                   budget_mib=window['budget_mib'])
        if (directory / 'projection.json').exists():
            row.update(read(directory / 'projection.json'))
            row['complete_sha256'] = sha(directory / 'complete.json')
        elif (directory / 'projection_failed.json').exists():
            row.update(read(directory / 'projection_failed.json'))
        else:
            row['status'] = 'no_receipt'
        rows.append(row)
    completed = {(row['stimulus'], row['repeat'], row['budget_mib']): row for row in rows
                 if row['status'] == 'completed' and row['role'] != 'warmup'}
    pairs = []
    duplicate_gradients = []
    for stimulus in STIMULI:
        for repeat in (1, 2):
            base = completed.get((stimulus, repeat, 0))
            if base is None:
                continue
            for budget in (256, 512):
                candidate = completed.get((stimulus, repeat, budget))
                if candidate is None:
                    continue
                if base['seed'] != candidate['seed'] or base['initial_factor_sha256'] != candidate['initial_factor_sha256'] \
                        or base['view_permutations'] != candidate['view_permutations']:
                    raise RuntimeError('Paired model initialization or input order changed')
                pair = dict(stimulus=stimulus, repeat=repeat, budget_mib=budget,
                            base_id=base['id'], candidate_id=candidate['id'], base_seconds=base['seconds'],
                            candidate_seconds=candidate['seconds'], difference_seconds=candidate['seconds']-base['seconds'],
                            speed_gain_fraction=1-candidate['seconds']/base['seconds'],
                            peak_allocated_delta_bytes=candidate['peak_allocated']-base['peak_allocated'],
                            peak_reserved_delta_bytes=candidate['peak_reserved']-base['peak_reserved'],
                            output_equal=base['output_sha256'] == candidate['output_sha256'])
                if plan['mode'] == 'verify':
                    pair['signed_gradients'] = gradient_difference(folder, base, candidate)
                pairs.append(pair)
        if plan['mode'] == 'verify' and all((stimulus, repeat, 0) in completed for repeat in (1, 2)):
            duplicate_gradients.append(dict(stimulus=stimulus, signed_gradients=gradient_difference(
                folder, completed[stimulus, 1, 0], completed[stimulus, 2, 0])))
    aggregates = {}
    for budget in (256, 512):
        gain = [pair['speed_gain_fraction'] for pair in pairs if pair['budget_mib'] == budget]
        aggregates[budget] = dict(valid_pairs=len(gain), planned_pairs=6,
                                  median_gain=median(gain) if gain else None,
                                  range_gain=[min(gain), max(gain)] if gain else None)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    seal(publication, dict(mode=plan['mode'], plan=plan, start=read(case / 'start.json'),
                           terminal=read(case / 'terminal.json'), rows=rows, pairs=pairs,
                           duplicate_gradients=duplicate_gradients, aggregates=aggregates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--mode', choices=('diagnostic', 'verify', 'clean', 'summarize'), required=True)
    parser.add_argument('--plans', type=Path)
    parser.add_argument('--stream-patch-embed', action='store_true')
    args = parser.parse_args()
    if args.mode == 'summarize':
        summarize(PRIVATE / args.name, PUBLIC / f'{args.name}.json')
    else:
        if args.mode != 'diagnostic' and args.plans is None:
            parser.error('Supply locked projection plans for verification and clean runs')
        with host_lock():
            launch(args.name, args.mode, read(args.plans) if args.plans else {}, not args.stream_patch_embed)


if __name__ == '__main__':
    main()
