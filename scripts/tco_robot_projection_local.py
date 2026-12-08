"""Launch and summarize the registered RTX 3080 projection retention pilot."""
import argparse
from datetime import datetime, timezone
import math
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


def capacity_configuration(plans, scope):
    """Use only diagnostic storage and previously completed broad timing pairs for admission."""
    trace = read(PUBLIC / 'trace-b.json')
    retained_by_raster = {}
    retained_by_room = {}
    for row in trace['rows']:
        storage = {candidate['key']: candidate['bytes'] for candidate in row['projection_policy']['candidates']}
        by_budget = {dose: sum(storage[key] for key in plan['plan']) for dose, plan in plans.items()}
        retained_by_raster[row['stimulus']] = by_budget
        retained_by_room[row['room']] = by_budget
    by_raster = {}
    if scope == 'projection':
        for name in ('clean-a', 'resume-kitti', 'resume-courtyard', 'resume-office'):
            published = PUBLIC / f'{name}.json'
            if not published.is_file():
                continue
            for pair in read(published)['pairs']:
                stimulus, dose = pair['stimulus'], str(pair['budget_mib'])
                extra = pair['peak_allocated_delta_bytes'] - retained_by_raster[stimulus][dose]
                observed_mib = max(128, 64 * math.ceil(extra / (64 * (1 << 20))))
                margins = by_raster.setdefault(stimulus, {})
                margins[dose] = max(margins.get(dose, 0), observed_mib)
    return dict(allocator_mib=8960, workspace_margin_mib={'256': 128, '512': 640}, physical_margin_mib=128,
                retained_by_room=retained_by_room, workspace_by_raster=by_raster)


def design(registry, mode, projection_plans, patch_embed, proof_only=False, scope='checkpoint', raster=None,
           doses=(256, 512)):
    windows = []
    stimuli = STIMULI if scope == 'checkpoint' else STIMULI[:2]
    if raster is not None:
        stimuli = (raster,)

    def add(stimulus, budget, repeat, role='timed'):
        packet = registry[stimulus]
        index = len(windows)
        job = dict(packet['job'], id=f'{index:02d}_{stimulus}_{budget}',
                   stimulus=stimulus, seed=7, repeat=repeat, role=role)
        windows.append(dict(job=job, packet=f'/packets/{stimulus}.npz', budget_mib=budget,
                            instrumented=role != 'unmodified_control'))

    if mode == 'diagnostic':
        for stimulus in stimuli:
            add(stimulus, 0, 0, 'diagnostic')
    elif mode == 'verify':
        if not proof_only:
            add('drive0061', 0, 0, 'warmup')
            add('drive0061', 0, 1, 'verification')
        verification_stimuli = stimuli if proof_only and scope == 'projection' else ('drive0061',)
        for index, stimulus in enumerate(verification_stimuli):
            if proof_only and scope == 'projection':
                add(stimulus, 0, 0, 'warmup')
            for budget in doses if index == 0 else doses[::-1]:
                add(stimulus, budget, 1, 'verification')
        if not proof_only:
            add('drive0061', 0, 2, 'verification')
    else:
        add(stimuli[0], 0, 0, 'warmup')
        for repeat in (1, 2):
            for stimulus in stimuli if repeat == 1 else stimuli[::-1]:
                offset = stimuli.index(stimulus)
                budgets = (0, *doses)
                budgets = budgets[offset:] + budgets[:offset]
                for budget in budgets if repeat == 1 else budgets[::-1]:
                    add(stimulus, budget, repeat)
        if scope == 'checkpoint':
            for stimulus in stimuli:
                add(stimulus, 0, 0, 'unmodified_control')
    return dict(mode=mode, scope=scope, resident_patch_embed=patch_embed, projection_plans=projection_plans,
                windows=windows, capacity_gate=capacity_configuration(projection_plans, scope)
                if scope == 'projection' else None)


def resume_design(previous, order):
    """Preserve original window IDs and inputs for untouched rows in one warmed raster session."""
    plan = read(previous / 'plan.json')
    terminal = read(previous / 'terminal.json')
    if plan['mode'] != 'clean' or terminal['deadline_phase'] != 'window':
        raise ValueError('Resume requires an original clean session stopped by its window watchdog')
    original = {window['job']['id']: window for window in plan['windows']}
    first_unattempted = list(original).index(terminal['last_window']) + 1
    untouched = set(list(original)[first_unattempted:])
    if len(set(order)) != len(order) or set(order) - untouched:
        raise ValueError('Resume may include each originally untouched window at most once')
    windows = [original[identifier] for identifier in order]
    stimuli = {window['job']['stimulus'] for window in windows}
    if len(stimuli) != 1:
        raise ValueError('Use an isolated warmed session for each raster')
    stimulus, = stimuli
    first = windows[0]
    warmup = dict(first, budget_mib=0, instrumented=True,
                  job=dict(first['job'], id=f'resume_warmup_{stimulus}', role='warmup', repeat=0))
    return dict(plan, windows=[warmup, *windows], resumed_from=previous.name,
                first_unattempted=first_unattempted, original_timed_out_window=terminal['last_window'],
                capacity_gate=capacity_configuration(plan['projection_plans'], 'checkpoint'))


def launch(name, mode, plans, patch_embed, proof_only=False, scope='checkpoint', resumed=None, raster=None,
           doses=(256, 512)):
    registry = read(INPUT_STAGE / 'inputs.json')
    case = PRIVATE / name
    case.mkdir(parents=True, exist_ok=False)
    plan = resumed or design(registry, mode, plans, patch_embed, proof_only, scope, raster, doses)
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
    active = None
    deadline_phase = None
    telemetry = []
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
        created = True
        logfile = case / 'worker.log'
        with logfile.open('wb') as output, logfile.open('r', encoding='utf-8', errors='replace') as monitor:
            process = subprocess.Popen(DOCKER + ['start', '-a', container], stdout=output,
                                       stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 150
            next_sample = time.monotonic()
            while process.poll() is None:
                now = time.monotonic()
                for line in monitor.readlines():
                    if line.startswith('window_begin '):
                        active = line.split()[1]
                        deadline = now + 210
                    elif line.startswith('window_end '):
                        active = None
                        deadline = now + 150
                if now > deadline:
                    deadline_phase = 'window' if active is not None else 'initialization_or_teardown'
                    ensure_stopped(container)
                    break
                if now >= next_sample:
                    telemetry.append(dict(offset_seconds=now - start, window=active, gpu=device()))
                    next_sample = now + 5
                time.sleep(0.2)
            rc = process.wait(timeout=20)
    finally:
        if created:
            ensure_stopped(container)
        seal(case / 'terminal.json', dict(exit_code=rc, seconds=time.monotonic()-start, gpu=device(),
                                          deadline_phase=deadline_phase, last_window=active, telemetry=telemetry))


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


def score(name, cpus):
    """Send saved maps and their unchanged packets to the existing CPU evaluator."""
    case = PRIVATE / name
    output = PUBLIC / f'{name}_scores'
    output.mkdir(parents=True, exist_ok=True)
    container = 'tco-robot-projection-score-' + name
    plan = dict(stimuli=read(INPUT_STAGE / 'inputs.json'), cases=[])
    cmd = docker_base(container) + mount(case / 'windows', '/cases') + mount(output, '/scores', True)
    cmd[cmd.index('--cpus') + 1] = str(cpus)
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        cmd[cmd.index(f'{variable}=3')] = f'{variable}={cpus}'
    for stimulus, packet in plan['stimuli'].items():
        for kind in ('model', 'reference'):
            path = f'/packets/{stimulus}-{kind}.npz'
            cmd += mount(Path(packet[kind]), path)
            packet[kind] = path
    for window in read(case / 'plan.json')['windows']:
        job = window['job']
        if job['role'] == 'timed' and (case / 'windows' / job['id'] / 'projection.json').is_file():
            plan['cases'].append(dict(case_dir=f"/cases/{job['id']}", stimulus=job['stimulus'],
                                      receipt=f"{job['id']}.json"))
    if not plan['cases']:
        raise RuntimeError('No completed clean cases to score')
    seal(case / 'scorer_plan.json', plan)
    cmd += mount(case / 'scorer_plan.json', '/plan.json')
    cmd += [IMAGE, 'python', '-u', 'scripts/tco_robot_stage1_score.py', '--inside', '/plan.json']
    started = datetime.now(timezone.utc).isoformat()
    seal(case / 'scorer_command.json', dict(command=cmd, cpu_limit=cpus, started_utc=started))
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    try:
        with (case / 'scorer.log').open('wb') as logfile:
            subprocess.run(DOCKER + ['start', '-a', container], check=True, stdout=logfile,
                           stderr=subprocess.STDOUT, timeout=120 + len(plan['cases']) * 240)
    finally:
        ensure_stopped(container)
        seal(case / 'scorer_terminal.json', dict(finished_utc=datetime.now(timezone.utc).isoformat()))
    summarize_geometry(name, output)


def summarize_geometry(name, scores, output=None):
    performance = read(PUBLIC / f'{name}.json')
    baselines = read(INPUT_STAGE / 'baseline.json')
    metrics = ('accuracy_mm', 'completeness_mm')
    reference = {group['stimulus']: (f"resident TCO10 median ({group['count']} windows)",
                                     {metric: median(group[metric]) for metric in metrics})
                 for group in baselines['groups'] if group['arm'] == 'TCO10' and group['mode'] == 'resident'}
    names = {'office': 'office__seq-02', 'courtyard': 'courtyard'}
    for row in baselines['archived_native']:
        stimulus, = [key for key, slug in names.items() if row['id'].startswith(slug)]
        reference.setdefault(stimulus, ('archived TCO10 with patch embedder streamed', row))
    by_id = {row['id']: row for row in performance['rows']}

    def observed(identifier):
        score_row = read(scores / (identifier + '.json'))
        if score_row['model_receipt_sha256'] != by_id[identifier]['complete_sha256']:
            raise RuntimeError('Geometry and performance receipts differ')
        return score_row['native']

    rows = []
    for pair in performance['pairs']:
        base, candidate = (observed(pair[f'{side}_id']) for side in ('base', 'candidate'))
        stimulus = pair['stimulus']
        report = dict(stimulus=stimulus, budget_mib=pair['budget_mib'], repeat=pair['repeat'],
                      packed={key: base[key] for key in metrics}, cached={key: candidate[key] for key in metrics},
                      cached_to_packed_ratio={key: candidate[key] / base[key] for key in metrics})
        if stimulus in reference:
            label, distances = reference[stimulus]
            report.update(tco_reference=label, tco={key: distances[key] for key in metrics},
                          cached_to_tco_ratio={key: candidate[key] / distances[key] for key in metrics})
        rows.append(report)
    seal(output or PUBLIC / f'{name}_geometry.json',
         dict(stage1_baseline_sha256=sha(INPUT_STAGE / 'baseline.json'), rows=rows))


def summarize(case, publication):
    folder = case / 'windows'
    plan = read(case / 'plan.json')
    terminal = read(case / 'terminal.json')
    rows = []
    for window in plan['windows']:
        job = window['job']
        directory = folder / job['id']
        row = dict(id=job['id'], stimulus=job['stimulus'], repeat=job['repeat'], role=job['role'],
                   budget_mib=window['budget_mib'], instrumented=window['instrumented'])
        if (directory / 'projection.json').exists():
            row.update(read(directory / 'projection.json'))
            row['complete_sha256'] = sha(directory / 'complete.json')
        elif (directory / 'projection_failed.json').exists():
            row.update(read(directory / 'projection_failed.json'))
        else:
            timed_out = terminal['deadline_phase'] == 'window' and terminal['last_window'] == row['id']
            row['status'] = 'timeout' if timed_out else 'no_receipt'
        rows.append(row)
    completed = {(row['stimulus'], row['repeat'], row['budget_mib']): row for row in rows
                 if row['status'] == 'completed' and row['role'] in ('timed', 'verification')}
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
        planned = sum(row['budget_mib'] == budget and row['role'] in ('timed', 'verification') for row in rows)
        aggregates[str(budget)] = dict(valid_pairs=len(gain), planned_pairs=planned,
                                  median_gain=median(gain) if gain else None,
                                  range_gain=[min(gain), max(gain)] if gain else None)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    hook_comparisons = []
    for row in rows:
        if row['role'] == 'unmodified_control' and row['status'] == 'completed':
            hooked = [completed[row['stimulus'], repeat, 0]['seconds'] for repeat in (1, 2)
                      if (row['stimulus'], repeat, 0) in completed]
            if hooked:
                hook_comparisons.append(dict(stimulus=row['stimulus'], unmodified_seconds=row['seconds'],
                                             hooked_seconds=hooked,
                                             median_difference_seconds=median(hooked) - row['seconds']))
    seal(publication, dict(mode=plan['mode'], plan=plan, start=read(case / 'start.json'),
                           terminal=terminal, rows=rows, pairs=pairs,
                           duplicate_gradients=duplicate_gradients, aggregates=aggregates,
                           hook_comparisons=hook_comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--mode', choices=('diagnostic', 'verify', 'clean', 'summarize', 'score', 'geometry'), required=True)
    parser.add_argument('--plans', type=Path)
    parser.add_argument('--stream-patch-embed', action='store_true')
    parser.add_argument('--proof-only', action='store_true',
                        help='Verify exact selected projections for both budgets without rerunning zero-budget controls')
    parser.add_argument('--scope', choices=('checkpoint', 'projection'), default='checkpoint',
                        help='Use checkpoint-wide dispatch or dispatch scoped around selected frozen projections')
    parser.add_argument('--raster', choices=STIMULI[:2], help='Isolate one raster in the narrow-dispatch follow-up')
    parser.add_argument('--budgets', choices=(256, 512), type=int, nargs='+',
                        help='Restrict the narrow proof or timing to eligible memory budgets')
    parser.add_argument('--score-cpus', choices=(1, 2), type=int, default=2)
    parser.add_argument('--resume-from', help='Name of a clean batch stopped by its window watchdog')
    parser.add_argument('--resume-order', nargs='+', help='Ordered, untouched window IDs from one scene')
    args = parser.parse_args()
    if args.proof_only and args.mode != 'verify':
        parser.error('--proof-only requires verification mode')
    if bool(args.resume_from) != bool(args.resume_order) or args.resume_from and args.mode != 'clean':
        parser.error('Specify both resume arguments in clean mode')
    if args.raster and (args.scope != 'projection' or args.mode not in ('clean', 'verify')
                        or args.mode == 'verify' and not args.proof_only):
        parser.error('Use --raster for narrow clean runs and narrow proof-only verification')
    if args.budgets and (args.scope != 'projection' or not args.raster
                         or (args.mode != 'clean' and not (args.mode == 'verify' and args.proof_only))
                         or len(args.budgets) != len(set(args.budgets))):
        parser.error('Select unique budgets only for narrow single-raster proof or clean timing')
    if args.mode == 'summarize':
        summarize(PRIVATE / args.name, PUBLIC / f'{args.name}.json')
    elif args.mode == 'score':
        score(args.name, args.score_cpus)
    elif args.mode == 'geometry':
        summarize_geometry(args.name, PUBLIC / f'{args.name}_scores', PUBLIC / f'{args.name}_geometry_final.json')
    else:
        if args.mode != 'diagnostic' and args.plans is None and not args.resume_from:
            parser.error('Supply locked projection plans for verification and clean runs')
        resumed = resume_design(PRIVATE / args.resume_from, args.resume_order) if args.resume_from else None
        with host_lock():
            launch(args.name, args.mode, read(args.plans) if args.plans else {}, not args.stream_patch_embed,
                   args.proof_only, args.scope, resumed, args.raster, tuple(sorted(args.budgets or (256, 512))))


if __name__ == '__main__':
    main()
