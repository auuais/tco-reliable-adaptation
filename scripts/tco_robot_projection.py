"""Budgeted retention of named projection ATen outputs under eager native checkpoints."""
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from statistics import median
from types import FunctionType, MethodType
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint, _maybe_detach


MIB = 1 << 20
PROJECTIONS = ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2')
MATRIX_OPERATORS = {torch.ops.aten.addmm.default, torch.ops.aten.mm.default, torch.ops.aten.bmm.default}
OPERATOR_NAMES = {str(operator) for operator in MATRIX_OPERATORS}


def metadata(value):
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), tuple(value.stride()), value.dtype, value.device,
                value.layout, value.storage_offset())
    return value


def signature(args, kwargs):
    return tuple(map(metadata, args)), tuple(sorted((k, metadata(v)) for k, v in kwargs.items()))


class ProjectionDispatch(TorchDispatchMode):
    def __init__(self, checkpoint_state, replay):
        super().__init__()
        self.state = checkpoint_state
        self.replay = replay
        self.calls = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        policy = self.state['policy']
        path = policy.projection.get()
        if path is None or func not in MATRIX_OPERATORS:
            return func(*args, **kwargs)
        identity = f"{self.state['site']}/{path}/{func}"
        ordinal = self.calls[identity]
        self.calls[identity] += 1
        key = f'{identity}/{ordinal}'
        cache = self.state['cache']
        observations = self.state['observations']
        if self.replay and key in policy.plan:
            if key not in cache or key in policy.hits:
                raise RuntimeError(f'Missing or duplicate projection replay entry {key}')
            value, version, pattern = cache[key]
            if version != value._version or pattern != signature(args, kwargs):
                raise RuntimeError(f'Mutated output or differing replay signature for {key}')
            if policy.verify_values:
                if not torch.equal(value, func(*args, **kwargs)):
                    raise RuntimeError(f'Retained projection differs from direct replay for {key}')
                policy.exact_values += 1
            policy.hits.add(key)
            return value
        measured = self.replay and key in observations and args[0].device.type == 'cuda'
        if measured:
            stream = torch.cuda.current_stream(args[0].device)
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record(stream)
        value = func(*args, **kwargs)
        if measured:
            end.record(stream)
            policy.pending_events.append((observations[key], begin, end))
        if not self.replay and (key in policy.plan or self.state['diagnostic']):
            storage = value.untyped_storage()
            size = storage.nbytes()
            store_key = (value.device, storage.data_ptr())
            if self.state['diagnostic']:
                row = dict(key=key, bytes=size, shape=list(value.shape), dtype=str(value.dtype), replayed=False)
                observations[key] = row
                policy.observations.append(row)
            if key in policy.plan:
                if key in policy.saved:
                    raise RuntimeError(f'Duplicate forward projection {key}')
                policy.retain_storage(store_key, size)
                detached = _maybe_detach(value, False)
                cache[key] = detached, detached._version, signature(args, kwargs)
                policy.saved.add(key)
        if self.replay and key in observations:
            observations[key]['replayed'] = True
        return value


class ProjectionPolicy:
    """Scope model changes to one window and validate each native backward."""

    def __init__(self, model, plan, budget_mib, diagnostic, verify_values, scope):
        self.model = model
        self.plan = frozenset(plan)
        self.budget_bytes = budget_mib * MIB
        if len(plan) != len(self.plan) or budget_mib < 0 or bool(self.plan) != bool(budget_mib):
            raise ValueError('Expected a unique projection plan and a positive budget, or a zero-budget diagnostic')
        if diagnostic and self.plan:
            raise ValueError('Measure replay costs without retention')
        if scope not in ('checkpoint', 'projection'):
            raise ValueError(f'Unknown dispatch scope {scope}')
        self.diagnostic = diagnostic
        self.verify_values = verify_values
        self.scope = scope
        self.projection = ContextVar('checkpoint_projection', default=None)
        self.active_dispatch = ContextVar('projection_policy_active_dispatch', default=None)
        self.stack = ExitStack()
        self.observations = []
        self.pending_events = []
        self.updates = []
        self.saved = set()
        self.hits = set()
        self.caches = []
        self.storages = {}
        self.cached_bytes = 0
        self.exact_values = 0
        self.sites = {}
        self.paths = defaultdict(set)
        for key in self.plan:
            site, projection, operator, ordinal = key.split('/')
            if projection not in PROJECTIONS or operator not in OPERATOR_NAMES or not ordinal.isdigit():
                raise ValueError(f'Unsupported projection candidate {key}')
            self.paths[site].add(projection)

    def retain_storage(self, key, size):
        prior = self.storages.get(key)
        if prior is not None:
            if prior != size:
                raise RuntimeError('Projection storage was resized while retained')
            return
        if self.cached_bytes + size > self.budget_bytes:
            raise RuntimeError(f'Projection storage would exceed {self.budget_bytes} bytes '
                               f'({self.cached_bytes} live + {size} requested)')
        self.storages[key] = size
        self.cached_bytes += size

    def validate_update(self):
        if self.saved != self.plan or self.hits != self.plan:
            raise RuntimeError(f'Projection plan validation failed. Missing forward {sorted(self.plan - self.saved)}. '
                               f'Missing replay {sorted(self.plan - self.hits)}.')
        self.updates.append(dict(saved=sorted(self.saved), hits=sorted(self.hits),
                                 retained_bytes=self.cached_bytes, distinct_storages=len(self.storages),
                                 exact_replay_values=self.exact_values))
        self.clear_update()

    def clear_update(self):
        for cache in self.caches:
            cache.clear()
        self.caches.clear()
        self.storages.clear()
        self.saved.clear()
        self.hits.clear()
        self.cached_bytes = 0
        self.exact_values = 0

    def report(self):
        for row, begin, end in self.pending_events:
            end.synchronize()
            row['replay_cuda_ms'] = begin.elapsed_time(end)
        self.pending_events.clear()
        return dict(plan=sorted(self.plan), budget_bytes=self.budget_bytes, scope=self.scope,
                    updates=self.updates, candidates=self.observations)

    @contextmanager
    def mode(self, state, replay):
        dispatch = ProjectionDispatch(state, replay)
        token = self.active_dispatch.set(dispatch)
        try:
            with dispatch if self.scope == 'checkpoint' else nullcontext():
                yield
        finally:
            self.active_dispatch.reset(token)

    def dispatch(self, block, tokens, pos, use_reentrant):
        if use_reentrant or id(block) not in self.sites:
            raise RuntimeError('Unexpected transformer checkpoint')
        site = self.sites[id(block)]
        diagnostic = self.diagnostic and not self.updates
        if site not in self.paths and not diagnostic:
            return checkpoint(block, tokens, pos, use_reentrant=False)
        cache = {}
        if site in self.paths:
            self.caches.append(cache)
        state = dict(policy=self, site=site, diagnostic=diagnostic, observations={}, cache=cache)

        def contexts():
            return self.mode(state, False), self.mode(state, True)

        return checkpoint(block, tokens, pos, use_reentrant=False, context_fn=contexts)

    def wrap_projection(self, module, path):
        original = module.forward

        def scoped(*args, **kwargs):
            dispatch = self.active_dispatch.get()
            if dispatch is None:
                return original(*args, **kwargs)
            token = self.projection.set(path)
            try:
                if self.scope == 'checkpoint':
                    return original(*args, **kwargs)
                with dispatch:
                    return original(*args, **kwargs)
            finally:
                self.projection.reset(token)

        self.stack.enter_context(patch.object(module, 'forward', scoped))

    def __enter__(self):
        try:
            aggregator = self.model.aggregator
            if aggregator.use_reentrant or aggregator.aa_block_size != 1:
                raise ValueError('Expected native non-reentrant single-block checkpoints')
            for kind in ('frame', 'global'):
                for index, block in enumerate(getattr(aggregator, f'{kind}_blocks')):
                    site = f'{kind}:{index}'
                    self.sites[id(block)] = site
                    for path in PROJECTIONS if self.diagnostic else sorted(self.paths.get(site, ())):
                        self.wrap_projection(block.get_submodule(path), path)
                method = f'_process_{kind}_attention'
                native = getattr(self.model, method).__func__
                if native.__globals__.get('checkpoint') is not checkpoint:
                    raise ValueError('Expected the native checkpoint binding')
                scope = dict(native.__globals__, checkpoint=self.dispatch)
                overlay = FunctionType(native.__code__, scope, native.__name__, native.__defaults__, native.__closure__)
                self.stack.enter_context(patch.object(self.model, method, MethodType(overlay, self.model)))
            if self.paths.keys() - self.sites.values():
                raise ValueError('Projection plan targets unknown checkpoint sites')
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, exc_type, exc, tb):
        self.stack.close()
        pending = bool(self.caches)
        self.clear_update()
        if exc_type is None and pending:
            raise RuntimeError('Projection window ended without validating backward')


def install_projection_policy(model, *, plan=(), budget_mib=0, diagnostic=False, verify_values=False,
                              scope='checkpoint'):
    return ProjectionPolicy(model, plan, budget_mib, diagnostic, verify_values, scope)


def select_plan(reports, budget_mib):
    """Rank replayed candidates shared across diagnostics by median CUDA ms per worst-scene MiB."""
    if not reports:
        raise ValueError('At least one replay diagnostic is required')
    observed = [{row['key']: row for row in report['candidates']
                 if row['replayed'] and row.get('replay_cuda_ms', 0) > 0 and row['bytes'] > 0}
                for report in reports]
    common = set.intersection(*(set(rows) for rows in observed))
    ranking = []
    for key in sorted(common):
        matches = [rows[key] for rows in observed]
        largest = max(row['bytes'] for row in matches)
        milliseconds = median(row['replay_cuda_ms'] for row in matches)
        ranking.append(dict(key=key, bytes=largest, median_replay_cuda_ms=milliseconds,
                            replay_cuda_ms_per_mib=milliseconds * MIB / largest))
    ranking.sort(key=lambda row: row['replay_cuda_ms_per_mib'], reverse=True)
    remaining = budget_mib * MIB
    plan = []
    for row in ranking:
        if row['bytes'] <= remaining:
            plan.append(row['key'])
            remaining -= row['bytes']
    if not plan:
        raise RuntimeError('Diagnostic did not produce any shared replayed projections fitting the budget')
    return dict(plan=plan, budget_mib=budget_mib, planned_bytes=budget_mib * MIB - remaining, ranking=ranking)
