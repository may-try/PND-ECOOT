"""Independent 8 x 30 experiment: shared task/final weights, fixed leg weights.

Reuse the validated FP64 accelerator and 1/2/4/6/8-process dispatcher. Original
entry points, algorithm files, objectives and old frozen plans are untouched.
"""
import argparse
import contextlib
import copy
import csv
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import run_parameter_sensitivity_fast as base

ROOT = base.ROOT
ALGORITHMS = base.ALGORITHMS
WEIGHTS = base.WEIGHTS
VERSION = 'task_final_weights_v1'
FIELDS = (*base.FIELDS[:5], 'final_weights', 'scoring_version', *base.FIELDS[5:])
read, write, digest = base.read, base.write, base.digest
valid_weights = base.valid_weights


def source_hashes():
    hashes = base.source_hashes()
    for name in ('run_parameter_sensitivity_task_final.py', 'run_parameter_sensitivity_parallel.py'):
        hashes[name] = digest(ROOT / name)
    return hashes


def final_score(metrics, reference, count, weights, *, conflict=None):
    """Reweight saved components; preserve the existing final normalization."""
    w = valid_weights(weights)
    m = metrics
    pairs = count * (count - 1) // 2
    cost = m['conflict_cost'] if conflict is None else conflict
    return float(w[0] * m['total_length'] / reference['total_length'] +
                 w[1] * m['maximum_length'] / reference['maximum_length'] +
                 w[2] * m['coefficient_of_variation'] / math.sqrt(max(count - 1, 1)) +
                 w[3] * m['smoothness_cost'] / reference['smoothness_cost'] +
                 w[4] * cost / max(pairs, 1) + 1e6 * m['constraint_violation'])


@contextlib.contextmanager
def task_final_weights(weights):
    """One isolated process per case; always restore both callables on exit."""
    import objective
    weights = valid_weights(weights)
    original_final = objective.final

    def weighted_final(paths, terrain_map, base_position, reference, settings, task_positions=None):
        value, metrics = original_final(paths, terrain_map, base_position, reference, settings, task_positions)
        if weights == WEIGHTS[0]:
            return value, metrics  # Preserve the default computation exactly.
        return final_score(metrics, reference, len(paths), weights), metrics

    with base.task_weights(weights):
        try:
            objective.final = weighted_final
            yield
        finally:
            objective.final = original_final


def prepare(output=None):
    import numpy as np
    from scenario_config import scenario_config
    from validate_inputs import validate_inputs
    scenario, config = scenario_config('Map1')
    config['objective']['safe_distance'] = 2.0  # Reference setting in the parameter study
    validate_inputs(scenario, config)
    if config['algorithm'] != ALGORITHMS or config['objective'].get('compute_backend') != 'gpu':
        raise ValueError('Expected task_marginal + value_gate_explore with GPU backend')

    def plain(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return plain(value.item())
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, float) and math.isinf(value):
            return 'inf'
        return value

    root = Path(output) if output else Path(config['output']['root'])
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='parameter_task_final_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_', dir=root))
    rng = random.Random(20261107)
    seeds = [rng.getrandbits(32) for _ in range(30)]
    assert len(set(seeds)) == 30
    jobs = [dict(id=f'p{setting:02d}_s{index:02d}', setting=setting, seed_index=index, seed=seed,
                 weights=list(weights), safe_distance=distance)
            for setting, (weights, distance) in enumerate(((w, d) for w in WEIGHTS for d in (2, 4)), 1)
            for index, seed in enumerate(seeds, 1)]
    config['output']['figures'] = False
    plan = dict(schema=2, scoring_version=VERSION,
                scope='Task and final weights vary together; leg weights stay fixed',
                scenario=plain(scenario), config=plain(config), seeds=seeds, jobs=jobs,
                source_hashes=source_hashes(), stl_sha256=digest(scenario['stl_file']),
                weight_order=['total_length', 'maximum_length', 'balance', 'smoothness', 'conflict'],
                fixed_leg_weights=dict(length=.30, threat=.10, height=.15, smoothness=.20, conflict=2., hard=1e6),
                reference=dict(weights=list(WEIGHTS[0]), safe_distance=2),
                timing='Validated accelerator and isolated workers; parameter changes intentionally affect search and selection',
                figures='Per-case figures disabled; full coordinates and diagnostics retained')
    write(folder / 'plan.json', plan)
    (folder / 'plan.sha256').write_text(digest(folder / 'plan.json'), encoding='ascii')
    write(folder / 'state.json', dict(status='prepared_not_started', completed=0, total=len(jobs), scoring_version=VERSION))
    return folder


def verify(folder):
    folder = Path(folder).resolve()
    plan = read(folder / 'plan.json')
    if digest(folder / 'plan.json') != (folder / 'plan.sha256').read_text(encoding='ascii'):
        raise ValueError('Frozen plan changed')
    if plan.get('schema') != 2 or plan.get('scoring_version') != VERSION:
        raise ValueError('This entry requires a new task/final plan; old task-only results cannot be resumed here')
    if plan['config']['algorithm'] != ALGORITHMS or plan['config']['objective'].get('compute_backend') != 'gpu':
        raise ValueError('Unsupported algorithm pair or backend')
    if source_hashes() != plan['source_hashes']:
        raise ValueError('Frozen source code changed')
    if digest(plan['scenario']['stl_file']) != plan['stl_sha256']:
        raise ValueError('Frozen STL changed')
    if len(plan['seeds']) != 30 or len(set(plan['seeds'])) != 30:
        raise ValueError('Expected 30 distinct paired seeds')
    expected = [dict(id=f'p{s:02d}_s{i:02d}', setting=s, seed_index=i, seed=seed, weights=list(w), safe_distance=d)
                for s, (w, d) in enumerate(((w, d) for w in WEIGHTS for d in (2, 4)), 1)
                for i, seed in enumerate(plan['seeds'], 1)]
    if plan['jobs'] != expected:
        raise ValueError('Expected the frozen 8 x 30 paired design')
    return folder, plan


def completed(folder, plan):
    rows = base.completed(folder, plan)
    jobs = {j['id']: j for j in plan['jobs']}
    for row in rows:
        j = jobs[row['job']]
        if (row.get('scoring_version') != VERSION or
                json.loads(row['task_weights']) != j['weights'] or
                json.loads(row['final_weights']) != j['weights'] or
                row['setting'] != j['setting'] or row['seed_index'] != j['seed_index'] or
                row['safe_distance_m'] != j['safe_distance']):
            raise ValueError('Completed case has incompatible task/final settings: ' + row['job'])
    return rows


def save_summary(folder, rows):
    path = folder / 'summary.csv'
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row['job']))
    temporary.replace(path)


def reference_score(result, config):
    """Fixed baseline weights AND 2 m, computed offline without search feedback."""
    from objective.conflict import conflict_cost
    metrics = result['final_metrics']
    cost, queries = metrics['conflict_cost'], 0
    if config['objective']['safe_distance'] != 2:
        settings = dict(config['objective'], safe_distance=2.)
        cost, _, queries = conflict_cost(result['final_paths'], result['scenario']['base_position'], settings)
    return final_score(metrics, result['reference'], len(result['final_paths']), WEIGHTS[0], conflict=cost), queries


def worker(folder, jobid):
    folder, plan = verify(folder)
    jobs = {job['id']: job for job in plan['jobs']}
    if jobid not in jobs:
        raise ValueError('Unknown frozen job ID')
    job = jobs[jobid]
    case = folder / 'cases' / jobid
    case.mkdir(parents=True, exist_ok=True)
    if (case / 'COMPLETE.json').exists():
        raise ValueError('Case is already complete')
    attempt = Path(tempfile.mkdtemp(prefix='attempt_', dir=case))
    started = time.perf_counter()
    try:
        import matplotlib
        matplotlib.use('Agg')
        from main import main
        from fast_runtime import accelerated_runtime
        config = base._restore_config(plan)
        config['random_seed'] = job['seed']
        config['objective']['safe_distance'] = job['safe_distance']
        config['sensitivity_task_weights'] = job['weights']
        config['sensitivity_final_weights'] = job['weights']
        config['sensitivity_scoring_version'] = VERSION
        config['output']['root'] = str(attempt / 'raw')
        with accelerated_runtime(), task_final_weights(job['weights']):
            result = main(copy.deepcopy(plan['scenario']), config)
        reference_cost, offline_queries = reference_score(result, config)
        metrics = result['final_metrics']
        minimum = metrics['minimum_inter_uav_distance']
        counts = result['evaluation_counts']
        row = dict(job=jobid, setting=job['setting'], seed_index=job['seed_index'], seed=job['seed'],
                   task_weights=json.dumps(job['weights']), final_weights=json.dumps(job['weights']), scoring_version=VERSION,
                   safe_distance_m=job['safe_distance'], total_length_m=metrics['total_length'], maximum_length_m=metrics['maximum_length'],
                   final_cost_native=result['final_fitness'], final_cost_reference=reference_cost, task_cost_native=result['task_fitness'],
                   terrain_feasible=bool(metrics['feasible']), separation_2m=bool(minimum >= 2 - 1e-9),
                   separation_4m=bool(minimum >= 4 - 1e-9), minimum_distance_m=minimum if math.isfinite(minimum) else None,
                   task_FE=counts['task'], path_FE=counts['path'], total_FE=counts['total'],
                   elapsed_seconds=time.perf_counter() - started, output_directory=result['output_directory'])
        if not all(math.isfinite(row[k]) for k in ('final_cost_native', 'final_cost_reference', 'task_cost_native', 'total_length_m', 'maximum_length_m')):
            raise ValueError('Nonfinite case result')
        write(attempt / 'offline_evaluation.json', dict(reference_weights=list(WEIGHTS[0]), reference_distance=2,
              additional_pair_distance_queries=offline_queries, online_search_feedback=False))
        write(case / 'row.json', row)
        write(case / 'COMPLETE.json', dict(job=jobid, row_sha256=digest(case / 'row.json'), attempt=attempt.name, scoring_version=VERSION))
    except BaseException as error:
        write(attempt / 'FAILED.json', dict(error=type(error).__name__ + ': ' + str(error)))
        raise


def run(folder, workers):
    import run_parameter_sensitivity_parallel as dispatcher
    # Reuse the tested dispatcher; its worker command is based on base.__file__.
    previous = dispatcher.base
    try:
        dispatcher.base = sys.modules[__name__]
        return dispatcher.run(folder, workers)
    finally:
        dispatcher.base = previous


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare').add_argument('--output')
    command = sub.add_parser('run')
    command.add_argument('directory')
    command.add_argument('--workers', type=int, default=8)
    sub.add_parser('status').add_argument('directory')
    command = sub.add_parser('_worker', help=argparse.SUPPRESS)
    command.add_argument('directory')
    command.add_argument('job')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        print(prepare(args.output))
        return 0
    if args.command == '_worker':
        worker(args.directory, args.job)
        return 0
    if args.command == 'run':
        try:
            return run(args.directory, args.workers)
        except KeyboardInterrupt:
            return 130
    folder, plan = verify(args.directory)
    print(json.dumps(dict(state=read(folder / 'state.json'), sealed_completed=len(completed(folder, plan)), scoring_version=VERSION), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(cli())
