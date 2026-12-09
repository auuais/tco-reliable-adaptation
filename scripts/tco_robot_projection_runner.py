"""Run projection diagnostics, correctness checks or clean timing on one resident PackedStorage model."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import gc
import json

import numpy as np
import torch

from run_profiled_d0 import write_new
from tco_robot_projection import MIB, install_projection_policy, select_plan
from tco_robot_resident_worker import ResidentWorker, WindowTimeout


def gradient_sample(model):
    factors = [(name, parameter) for name, parameter in model.named_parameters()
               if name.endswith(('.lora_A', '.lora_B'))]
    if len(factors) != 384 or any(p.grad is None or p.dtype != torch.float32 for _, p in factors):
        raise RuntimeError('Expected all 384 signed FP32 LoRA gradients')
    names, parameters = zip(*factors)
    flat = torch.cat([p.grad.detach().flatten() for p in parameters]).cpu().numpy()
    if not np.isfinite(flat).all():
        raise RuntimeError('Nonfinite signed LoRA gradients')
    return names, flat


def run_window(worker, window, directory, mode, plans, scope, admission):
    job = window['job']
    budget = window.get('budget_mib', 0)
    if budget not in (0, 256, 512) or (mode == 'diagnostic' and budget):
        raise ValueError(f'Unexpected {mode} projection budget {budget}')
    policy = None
    model_ref = None
    sampled = {}
    names = None
    update = 0

    def context(model):
        nonlocal policy, model_ref
        model_ref = model
        if budget or mode == 'diagnostic':
            policy = install_projection_policy(model, plan=plans[budget]['plan'] if budget else (),
                                               budget_mib=budget, diagnostic=mode == 'diagnostic',
                                               verify_values=mode == 'verify', scope=scope)
        return policy if policy is not None else nullcontext()

    def after_backward():
        nonlocal update, names
        if policy is not None:
            policy.validate_update()
        update += 1
        if mode == 'verify' and update in (1, 10):
            sample_names, sampled[f'update_{update}'] = gradient_sample(model_ref)
            if names is not None and names != sample_names:
                raise RuntimeError('LoRA gradient order changed')
            names = sample_names

    instrumented = window.get('instrumented', True)
    if not instrumented and (mode != 'clean' or budget):
        raise ValueError('Only the separate clean control can omit the instrumentation')
    hooks = dict(window_context=context, after_backward=after_backward) if instrumented else {}
    result = worker.run(job, Path(window['packet']), directory, **hooks)
    if instrumented and update != 10:
        raise RuntimeError('Projection callback did not observe ten native backwards')
    receipt = dict(id=job['id'], budget_mib=budget, mode=mode, status='completed',
                   room=job['room'], seed=job['seed'], window_index=result['window_index'], seconds=result['seconds'],
                   peak_allocated=result['peak_allocated'], peak_reserved=result['peak_reserved'],
                   initial_factor_sha256=result['initial_factor_sha256'], output_sha256=result['output_sha256'],
                   view_permutations=result['view_permutations'], losses=result['losses'],
                   allocator_retries=result['allocation_retries'], allocator_ooms=result['oom_count'])
    for key in ('device_profile', 'gpu', 'allocator_fraction', 'cap_bytes', 'cuda_free_before', 'cuda_free_after', 'cuda_device_total',
                'completed_adam_updates', 'lora_lr', 'readout'):
        receipt[key] = result[key]
    if policy is not None:
        receipt['projection_policy'] = policy.report()
    if admission is not None:
        receipt['capacity_admission'] = admission
    if mode == 'verify':
        np.savez_compressed(directory / 'signed_gradients.npz', names=np.asarray(names), **sampled)
    write_new(directory / 'projection.json', receipt)
    return receipt


def capacity_gate(window, baselines, plans, limits, cap_bytes):
    budget = window['budget_mib']
    room, stimulus = (window['job'][key] for key in ('room', 'stimulus'))
    if limits is None or budget == 0:
        return None
    free, _ = torch.cuda.mem_get_info()
    reusable_reserved = torch.cuda.memory_reserved()
    baseline_peak = baselines.get(room)
    dose = str(budget)
    retained_bound = limits['retained_by_room'].get(room, {}).get(dose, plans[budget]['planned_bytes'])
    workspace_mib = limits['workspace_by_raster'].get(stimulus, {}).get(dose, limits['workspace_margin_mib'][dose])
    if baseline_peak is None:
        return dict(status='resource_gated', reason='No successful zero-budget window at this raster',
                    cuda_free_bytes=free, cuda_reserved_bytes=reusable_reserved)
    projected = baseline_peak + retained_bound + workspace_mib * MIB
    usable = free + reusable_reserved - limits['physical_margin_mib'] * MIB
    decision = dict(cuda_free_bytes=free, cuda_reserved_bytes=reusable_reserved, projected_peak_bytes=projected,
                    cap_bytes=cap_bytes,
                    available_bytes_after_margin=usable, baseline_peak_bytes=baseline_peak,
                    retained_bound_bytes=retained_bound, workspace_margin_mib=workspace_mib)
    if projected > cap_bytes or projected > usable:
        return dict(status='resource_gated', reason='Conservative capacity admission screen rejected projected allocation',
                    **decision)
    return dict(status='admitted', **decision)


def run(plan_path, out_path):
    run_plan = json.loads(plan_path.read_text(encoding='utf-8'))
    mode = run_plan['mode']
    if mode not in ('diagnostic', 'verify', 'clean'):
        raise ValueError(f'Unknown projection runner mode {mode}')
    plans = {int(key): value for key, value in run_plan.get('projection_plans', {}).items()}
    out_path.mkdir(parents=True, exist_ok=False)
    write_new(out_path / 'run_plan.json', run_plan)
    worker = ResidentWorker('PackedStorage10', resident_patch_embed=run_plan.get('resident_patch_embed', True),
                            device_profile=run_plan.get('device_profile', 'rtx3080'),
                            checkpoint=run_plan.get('checkpoint'))
    limits = run_plan.get('capacity_gate')
    if limits and 'allocator_mib' in limits and limits['allocator_mib'] * MIB != worker.cap_bytes:
        raise ValueError('Plan admission limit differs from the installed runtime allocator limit')
    results = []
    baselines = {}
    resource_failures = {}
    for window in run_plan['windows']:
        job = window['job']
        directory = out_path / job['id']
        print('window_begin', job['id'], flush=True)
        admission = None
        resource_key = (job['room'], window['budget_mib'])
        try:
            if resource_key in resource_failures and window['budget_mib']:
                admission = dict(status='resource_gated', reason='Earlier same-raster, same-budget resource failure',
                                 prior_failure_id=resource_failures[resource_key])
            else:
                admission = capacity_gate(window, baselines, plans, limits, worker.cap_bytes)
            if admission is None or admission['status'] == 'admitted':
                receipt = run_window(worker, window, directory, mode, plans, run_plan.get('scope', 'checkpoint'),
                                     admission)
                if window['budget_mib'] == 0:
                    baselines[job['room']] = max(baselines.get(job['room'], 0), receipt['peak_allocated'])
            else:
                receipt = dict(id=job['id'], room=job['room'], seed=job['seed'], budget_mib=window['budget_mib'],
                               mode=mode, **admission)
                directory.mkdir(parents=True, exist_ok=False)
                write_new(directory / 'projection_failed.json', receipt)
        except (Exception, WindowTimeout) as exc:
            if isinstance(exc, (torch.OutOfMemoryError, WindowTimeout)):
                resource_failures[resource_key] = job['id']
            directory.mkdir(parents=True, exist_ok=True)
            receipt = dict(id=job['id'], room=job['room'], seed=job['seed'], budget_mib=window.get('budget_mib', 0),
                           status='failed', mode=mode, error_type=type(exc).__name__, message=str(exc),
                           peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
            if admission is not None:
                receipt['capacity_admission'] = admission
            write_new(directory / 'projection_failed.json', receipt)
        results.append(receipt)
        print('window_end', job['id'], receipt['status'], flush=True)
        if receipt['status'] == 'failed':
            gc.collect()
            torch.cuda.empty_cache()
    write_new(out_path / 'projection_batch.json', dict(mode=mode, rows=results))


def rank(diagnostics_path, out_path):
    report = json.loads(diagnostics_path.read_text(encoding='utf-8'))
    if report['mode'] != 'diagnostic' or any(row['status'] != 'completed' for row in report['rows']):
        raise ValueError('Expected one successful isolated diagnostic per registered scene')
    diagnostics = [row['projection_policy'] for row in report['rows']]
    write_new(out_path, {str(budget): select_plan(diagnostics, budget) for budget in (256, 512)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    for name, first in (('run', 'plan'), ('rank', 'diagnostics')):
        command = subcommands.add_parser(name)
        command.add_argument(first, type=Path)
        command.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.command == 'run':
        run(args.plan, args.out)
    else:
        rank(args.diagnostics, args.out)


if __name__ == '__main__':
    main()
