"""Frozen LR studies implemented through ordinary glval plans and runners."""
import copy
import fcntl
import math
import shutil
import statistics
import time
from pathlib import Path

from .artifacts import new_run_directory, run_directory
from .common import ROOT, digest, file_hash, identifier, inside, inventory, load_ref, read_json, write_json
from .plans import make_plan, validate_recipe
from .results import finite, inspect_job


def metric_score(metrics, names):
    if not names or any(not finite(metrics.get(k)) for k in names):
        raise ValueError('Missing or nonfinite selection metrics')
    return statistics.mean(metrics[k] for k in names)


def select_lr(scores, grid, direction):
    if direction not in {'min', 'max'} or set(scores) != set(grid):
        raise ValueError('Selection requires a complete grid and min/max direction')
    valid = {lr: value for lr, value in scores.items() if finite(value)}
    if not valid:
        raise ValueError('No finite candidate; inspect failed trials')
    return min(valid, key=lambda lr: (valid[lr] if direction == 'min' else -valid[lr], lr))


def boundary_extension(grid, winner):
    grid = sorted(grid)
    if winner == grid[0]:
        return winner / 2
    if winner == grid[-1]:
        return winner * 2
    return None


def aggregate_seeds(values, search_seed):
    if not values or any(not finite(v) for v in values.values()):
        raise ValueError('Cannot aggregate missing/nonfinite seeds')
    return {'per_seed': {str(k): v for k, v in values.items()},
            'n': len(values), 'mean': statistics.mean(values.values()),
            'sample_std': statistics.stdev(values.values()) if len(values) > 1 else None,
            'search_seed': search_seed, 'independent_confirmation': False,
            'limitation': 'Search seed participates in LR selection; all reported GLUE outcomes use development data.'}


def recipe_identity(recipe):
    """Drop descriptive/tracker fields only; preserve every training/evaluation setting."""
    value = copy.deepcopy(recipe)
    for key in ('id', 'notes', 'tracking', 'required_paths', 'completion', 'metrics'):
        value.pop(key, None)
    args = value.get('args', {})
    for key in ('with_tracking', 'report_to', 'wandb_project'):
        args.pop(key, None)
    return value


def source_identity(job):
    # Include actual driver, optimizer, hook, model, adapter and executable runtime
    # bridge. Orchestration-only modules do not execute inside training workers.
    return {k: v for k, v in job['runtime_files'].items()
            if (not k.startswith('glval/') and (k.endswith('.py') or k.startswith('c4/configs/')))
            or k in {'glval/bridge.py', 'glval/worker.py', 'glval/common.py', 'glval/__init__.py', 'glval/budgets.py'}}


def compatible_sources(old, new, equivalences):
    accepted = {(e['path'], e['old_sha256'], e['new_sha256']) for e in equivalences if e.get('reason')}
    return all(old.get(k) == new.get(k) or (k, old.get(k), new.get(k)) in accepted for k in old.keys() | new.keys())


def _execution_identity(execution):
    return {k: v for k, v in execution.items() if k != 'tracking' and k != 'timeout_seconds'}


def validate_quality_equivalences(config):
    """Validate reviewed PowerSGD execution-only aliases and freeze their evidence."""
    evidence = {}
    for item in config.get('quality_method_equivalences', []):
        if (item.get('quality_only') is not True or item.get('workload') != 'llama'
                or item.get('dtype') != 'bfloat16' or not item.get('reason') or not item.get('evidence_files')):
            raise ValueError('Quality equivalence requires explicit BF16 Llama scope and reviewed evidence')
        old_path = load_ref(item['from_method'], 'methods')
        new_path = load_ref(item['to_method'], 'methods')
        old, new = read_json(old_path), read_json(new_path)
        if digest(old) != item['from_method_hash'] or digest(new) != item['to_method_hash']:
            raise ValueError('Quality-equivalent method metadata changed')
        expected = {**old['parameters'], 'orthogonalization_execution': 'cuda_graph_original_kernels'}
        if (old['parameters'].get('compressor') != 'powersgd' or new['parameters'] != expected
                or old['source_commit'] != new['source_commit']
                or inventory(old_path.parent / old['source']) != inventory(new_path.parent / new['source'])):
            raise ValueError('Only unchanged PowerSGD algorithms with graph-only execution may share quality metrics')
        adapter_sha = new.get('implementation_provenance', {}).get('adapter_sha256')
        if not adapter_sha or file_hash(new_path.parent / new['adapter']) != adapter_sha:
            raise ValueError('Optimized adapter no longer matches its reviewed provenance')
        bound_review = False
        for raw, checksum in item['evidence_files'].items():
            path = Path(raw).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file() or file_hash(path) != checksum:
                raise ValueError('Quality equivalence evidence missing or modified')
            evidence[str(path)] = checksum
            record = read_json(path)
            bound_review |= record.get('status') == 'approved' and record.get('adapter_sha256') == adapter_sha
        if not bound_review:
            raise ValueError('Quality evidence must include an approved review bound to the optimized adapter')
    return evidence


def quality_method_match(old, new, recipe, config):
    """Directional quality reuse; never identify timing or arbitrary implementations."""
    if old['method_id'] == new['method_id']:
        return old.get('method_hash') == new.get('method_hash')
    if (recipe.get('kind') == 'timing' or recipe.get('workload') != 'llama'
            or recipe.get('args', {}).get('dtype') != 'bfloat16'):
        return False
    return any(item.get('quality_only') is True and item.get('reason') and item.get('evidence_files')
               and item.get('workload') == 'llama' and item.get('dtype') == 'bfloat16'
               and item.get('from_method') == old['method_id'] and item.get('to_method') == new['method_id']
               and item.get('from_method_hash') == old.get('method_hash')
               and item.get('to_method_hash') == new.get('method_hash')
               for item in config.get('quality_method_equivalences', []))


def _input_snapshot(config):
    paths = set()
    for benchmark in config['benchmarks']:
        for raw in benchmark['recipe']['required_paths']:
            p = Path(raw)
            if not p.is_absolute():
                continue  # Relative baseline model configs are frozen by runtime inventory.
            if not p.exists():
                raise ValueError(f'Missing study input: {p}')
            paths.update(x for x in (p.rglob('*') if p.is_dir() else [p]) if x.is_file())
    result = {}
    for p in sorted(paths):
        stat = p.stat()
        result[str(p)] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if stat.st_size <= 2 * 1024 * 1024:
            result[str(p)]['sha256'] = file_hash(p)
    return result


def _validate_config(config):
    identifier(config['id'])
    if len(config['id']) > 48:
        raise ValueError('Study ID must be at most 48 characters to leave room for trial IDs')
    seeds = config.get('final_seeds', [])
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(type(x) is not int or x < 0 for x in seeds):
        raise ValueError('Exactly three distinct final seeds required')
    if type(config.get('search_seed')) is not int or config['search_seed'] not in seeds:
        raise ValueError('Search seed must be one of the final seeds')
    if not config.get('benchmarks'):
        raise ValueError('Empty study')
    seen = set()
    for b in config['benchmarks']:
        identifier(b['id'])
        if b['id'] in seen:
            raise ValueError('Duplicate benchmark')
        seen.add(b['id'])
        validate_recipe(b['recipe'])
        if b['recipe'].get('kind') == 'timing':
            raise ValueError('Timing is outside this study interface')
        if not b.get('methods') or len(set(b['methods'])) != len(b['methods']):
            raise ValueError('Methods must be nonempty and distinct')
        grid = b['learning_rates']
        if len(grid) < 2 or len(set(grid)) != len(grid) or any(not finite(x) or x <= 0 for x in grid):
            raise ValueError('LR grid requires distinct positive finite values')
        if b['direction'] not in {'min', 'max'} or not b.get('score_metrics'):
            raise ValueError('Selection metric and direction required')
        if b['lr_argument'] not in b['recipe']['args']:
            raise ValueError('LR argument missing from recipe')
        if b.get('search_fraction', 1) not in {0.3, 1}:
            raise ValueError('Search fraction must be 0.3 or 1')
        if b.get('validation_split') and b['recipe']['workload'] != 'resnet':
            raise ValueError('Holdout is supported only for CIFAR')
        for reference in b['methods']:
            if not load_ref(reference, 'methods').is_file():
                raise ValueError(f'Missing method: {reference}')
    python = Path(config['execution']['python'])
    if not python.is_file():
        raise ValueError('Study execution Python missing')
    for path in config.get('history', []):
        p = Path(path)
        if not p.is_file() or not p.resolve().is_relative_to(ROOT / 'runs'):
            raise ValueError('History must reference existing plan.json or cases.json under runs/')


def make_study(config_file):
    config = read_json(config_file)
    _validate_config(config)
    quality_evidence = validate_quality_equivalences(config)
    inputs = _input_snapshot(config)
    target = new_run_directory(config['id'])
    method_files = {}
    for b in config['benchmarks']:
        for reference in b['methods']:
            path = load_ref(reference, 'methods')
            method_files[str(path.parent)] = inventory(path.parent)
    for item in config.get('quality_method_equivalences', []):
        for key in ('from_method', 'to_method'):
            folder = load_ref(item[key], 'methods').parent
            method_files[str(folder)] = inventory(folder)
    history = {str(Path(p).resolve()): file_hash(p) for p in config.get('history', [])}
    payload = {'schema_version': 1, 'config': config, 'scaffold_files': inventory(ROOT / 'glval'),
               'method_files': method_files, 'inputs': inputs, 'history_files': history,
               'quality_equivalence_evidence': quality_evidence,
               'data_identity_scope': 'Paths, sizes and mtimes; SHA256 for files <=2MiB. Historical data bytes were not independently archived.'}
    payload['study_hash'] = digest(payload)
    target.mkdir(parents=True)
    write_json(target / 'study.json', payload)
    write_json(target / 'experiment.json', config)
    write_json(target / 'state.json', {'status': 'planned', 'cells': {}, 'trials': {}, 'reuse_audit': []})
    return {'status': 'planned', 'run': str(target), 'study_hash': payload['study_hash'],
            'cells': sum(len(b['methods']) for b in config['benchmarks']), 'training_executed': False}


def verify_study(run):
    run = run_directory(run)
    payload = read_json(run / 'study.json')
    expected = payload.pop('study_hash')
    if digest(payload) != expected:
        raise ValueError('Frozen study was modified')
    payload['study_hash'] = expected
    if inventory(ROOT / 'glval') != payload['scaffold_files']:
        raise ValueError('Scaffold changed; create a new study')
    for folder, files in payload['method_files'].items():
        if inventory(folder) != files:
            raise ValueError(f'Method source changed: {folder}')
    for path, checksum in payload['history_files'].items():
        if file_hash(path) != checksum:
            raise ValueError(f'Historical plan changed: {path}')
    for path, checksum in payload.get('quality_equivalence_evidence', {}).items():
        if file_hash(path) != checksum:
            raise ValueError('Quality equivalence evidence changed')
    # Do not repeatedly hash large data. Immutable cache paths plus stat identity
    # are an explicit practical limit, not a claim of archived data-byte identity.
    for path, info in payload['inputs'].items():
        stat = Path(path).stat()
        if stat.st_size != info['size'] or stat.st_mtime_ns != info['mtime_ns']:
            raise ValueError(f'Study input changed: {path}')
    return payload


def trial_recipe(benchmark, lr, phase):
    recipe = copy.deepcopy(benchmark['recipe'])
    recipe['args'][benchmark['lr_argument']] = lr
    recipe['id'] = identifier(benchmark['id'] + '-' + phase + '-' + digest(lr)[:8])
    if phase == 'search' and benchmark.get('search_fraction', 1) < 1:
        fraction = benchmark['search_fraction']
        recipe['search_budget'] = {'fraction': fraction}
        if recipe['workload'] == 'llama':
            target = math.ceil(recipe['args']['num_training_steps'] * fraction)
            recipe['completion'] = {'status': 'completed', 'update_step': target,
                                    'completed_steps': target, 'expected_steps': target}
        else:
            recipe['completion'] = {'status': 'completed'}
    if phase == 'search' and benchmark.get('validation_split'):
        recipe['validation_split'] = benchmark['validation_split']
        recipe['evaluation_split'] = 'validation'
        recipe['metrics'] = ['final_validation_accuracy', 'final_validation_loss']
        # CIFAR10/100 both have exactly 50k training examples; sampler pads ranks.
        fraction = benchmark['validation_split']['fraction']
        count = round(50000 * (1 - fraction))
        per_rank = math.ceil(count / recipe['world_size'])
        steps = math.ceil(per_rank / recipe['args']['batch-size']) * recipe['args']['epochs']
        recipe['completion'] = {'status': 'completed', 'epoch': recipe['args']['epochs'],
                                'update_step': steps, 'validation_samples': 50000 - count}
    validate_recipe(recipe)
    return recipe


def _frozen_plan(path):
    plan = read_json(path)
    unsigned = {k: v for k, v in plan.items() if k != 'plan_hash'}
    if digest(unsigned) != plan.get('plan_hash'):
        raise ValueError('Historical frozen plan integrity mismatch')
    return plan


def _history_entries(path, config):
    if path.name != 'cases.json':
        yield _frozen_plan(path), read_json(path.parent / 'state.json')
        return
    review = config.get('case_history_reviews', {}).get(str(path))
    if not review or not review.get('reason'):
        raise ValueError('Campaign history needs an explicit execution-protocol review')
    for case in read_json(path)['cases']:
        if case.get('phase') != 'full':
            continue
        runtime, output = Path(case['runtime']).resolve(), Path(case['output']).resolve()
        if not runtime.is_relative_to(ROOT / 'runs') or not output.is_relative_to(ROOT / 'runs'):
            raise ValueError('Campaign runtime/output outside archived runs')
        process = read_json(output / 'process.json')
        if (process.get('command') or [None])[0] != review['execution']['python']:
            raise ValueError('Campaign execution Python differs from reviewed environment')
        metadata = read_json(runtime / 'method.json')
        candidate = {**case, 'runtime': str(runtime), 'output': str(output), 'method_hash': digest(metadata)}
        ok = process.get('returncode') == 0 and process.get('valid') is True
        state = {'jobs': {case['id']: {'status': 'completed' if ok else 'failed', 'returncode': process.get('returncode')}}}
        yield {'recipe': case['recipe'], 'execution': review['execution'], 'jobs': [candidate]}, state


def find_reuse(plan, job, history_paths, config):
    rejected = []
    for path in history_paths:
        path = Path(path)
        try:
            entries = _history_entries(path, config)
            for old, old_state in entries:
                declared_pairs = {(e['from_method'], e['to_method']) for e in config.get('quality_method_equivalences', [])}
                matches = [j for j in old['jobs'] if j['seed'] == job['seed'] and (
                    j['method_id'] == job['method_id'] or (j['method_id'], job['method_id']) in declared_pairs)]
                if not matches:
                    continue
                reason = None
                old_recipe, new_recipe = recipe_identity(old['recipe']), recipe_identity(plan['recipe'])
                recipe_pairs = {(e['old_sha256'], e['new_sha256']) for e in config.get('recipe_equivalences', []) if e.get('reason')}
                if (old_recipe != new_recipe and (digest(old_recipe), digest(new_recipe)) not in recipe_pairs
                        or old['recipe'].get('search_budget') != plan['recipe'].get('search_budget')
                        or old['recipe'].get('validation_split') != plan['recipe'].get('validation_split')):
                    reason = 'training/evaluation recipe or budget differs'
                elif _execution_identity(old['execution']) != _execution_identity(plan['execution']):
                    reason = 'execution environment differs'
                for candidate in matches:
                    problem = reason
                    if problem is None and not quality_method_match(candidate, job, plan['recipe'], config):
                        problem = 'method parameters/provenance identity differs'
                    if problem is None and not compatible_sources(source_identity(candidate), source_identity(job), config.get('source_equivalences', [])):
                        problem = 'actual frozen sources differ without reviewed equivalence'
                    state = old_state['jobs'].get(candidate['id'], {})
                    if problem is None and (state.get('status') != 'completed' or state.get('returncode') != 0):
                        problem = 'historical process not successfully completed'
                    if problem is not None:
                        rejected.append({'run': str(path.parent), 'job': candidate['id'], 'reason': problem})
                        continue
                    inspected = inspect_job(path.parent, candidate, old['recipe'])
                    if inspected['status'] != 'verified':
                        rejected.append({'run': str(path.parent), 'job': candidate['id'], 'reason': inspected['errors']})
                        continue
                    # Verify payload and execution evidence have not drifted from frozen code.
                    runtime = path.parent / candidate['runtime']
                    if not runtime.exists():
                        rejected.append({'run': str(path.parent), 'job': candidate['id'], 'reason': 'raw frozen runtime unavailable for source verification'})
                        continue
                    if any(file_hash(inside(runtime, p)) != h for p, h in candidate['runtime_files'].items()):
                        raise ValueError('Historical runtime source integrity mismatch')
                    metadata = read_json(runtime / 'method.json')
                    runtime_recipe = read_json(runtime / 'recipe.json')
                    if digest(metadata) != candidate['method_hash'] or recipe_identity(runtime_recipe) != recipe_identity(old['recipe']):
                        raise ValueError('Historical runtime configuration integrity mismatch')
                    expected_binding = {**metadata['parameters'], 'start_compress_iter': old['recipe']['compression_start_step']}
                    for rank in range(old['recipe']['world_size']):
                        evidence = read_json(path.parent / candidate['output'] / f'runtime-rank-{rank}.json')
                        if evidence.get('parameters') != expected_binding:
                            raise ValueError('Historical actual bound parameters differ from frozen method/recipe')
                        effective = evidence.get('effective_state_configuration', {})
                        for field, parameter in [('matrix_approximation_rank', 'compress_rank'), ('update_proj_gap', 'update_proj_gap'), ('use_error_feedback', 'use_error_feedback')]:
                            if field in effective and parameter in expected_binding and effective[field] != expected_binding[parameter]:
                                raise ValueError('Historical effective hook state differs from configured parameters')
                    result_path = path.parent / candidate['output'] / 'all_results.json'
                    return {'run': str(path.parent), 'job': candidate['id'], 'metrics': inspected['metrics'],
                            'source_method_id': candidate['method_id'], 'target_method_id': job['method_id'],
                            'quality_only_equivalence': candidate['method_id'] != job['method_id'],
                            'plan_sha256': file_hash(path), 'results_sha256': file_hash(result_path),
                            'data_identity_limit': 'Historical data-byte identity is inferred from unchanged local input paths and protocol, not archived hashes.'}, rejected
        except (ValueError, OSError, KeyError) as error:
            rejected.append({'run': str(path.parent), 'reason': str(error)})
    return None, rejected


def _numerical_failure(run, job, metric_names):
    output = Path(run) / job['output']
    result = output / 'all_results.json'
    if result.exists():
        try:
            raw = read_json(result)
            if any(type(raw.get(k)) in {float, int} and not finite(raw[k]) for k in metric_names):
                return True
        except (ValueError, OSError):
            pass
    text = '\n'.join(p.read_text(errors='replace')[-40000:] for p in (output / 'stdout.log', output / 'stderr.log') if p.exists()).lower()
    return any(marker in text for marker in ('got an inf or nan loss', 'nonfinite training loss', 'nonfinite loss', 'nonfinite evaluation loss'))


def _execute_trial(study_run, payload, state, benchmark, method, lr, seed, phase, hardware):
    from .runner import run_plan
    config = payload['config']
    identity = [benchmark['id'], method, lr, seed, phase]
    trial_id = phase + '-' + digest(identity)[:14]
    old_record = state['trials'].get(trial_id)
    if old_record:
        if old_record['status'] in {'completed', 'reused', 'diverged'}:
            return old_record
        raise ValueError(f'Previously started trial {trial_id}; inspect failure before an explicit new study/attempt')
    recipe = trial_recipe(benchmark, lr, phase)
    input_dir = study_run / 'inputs' / trial_id
    write_json(input_dir / 'recipe.json', recipe)
    experiment = {'schema_version': 1, 'id': config['id'] + '-' + trial_id,
                  'recipe': str(input_dir / 'recipe.json'), 'methods': [method], 'seeds': [seed],
                  'execution': config['execution']}
    write_json(input_dir / 'experiment.json', experiment)
    child = make_plan(input_dir / 'experiment.json')
    plan = read_json(child / 'plan.json')
    job = plan['jobs'][0]
    histories = list(payload['history_files'])
    histories += [str(Path(t['run']) / 'plan.json') for t in state['trials'].values() if t['status'] == 'completed']
    reusable, rejected = find_reuse(plan, job, histories, config)
    state['reuse_audit'].extend({'trial': trial_id, **r} for r in rejected)
    record = {'benchmark': benchmark['id'], 'method': method, 'lr': lr, 'seed': seed,
              'phase': phase, 'run': str(child), 'job': job['id'],
              'recipe_hash': digest(recipe_identity(recipe)), 'status': 'planned'}
    state['trials'][trial_id] = record
    if reusable:
        record.update(status='reused', metrics=reusable['metrics'], reused_from=reusable)
        write_json(study_run / 'state.json', state)
        return record
    if shutil.disk_usage(ROOT).free < config.get('minimum_free_bytes', 4 * 1024**3):
        raise ValueError('Insufficient free disk for next trial; no artifacts were deleted')
    record.update(status='running', started_at=time.time())
    write_json(study_run / 'state.json', state)
    result = run_plan(child, ','.join(g['uuid'] for g in hardware), True, hardware_allocation=hardware)
    inspected = result['jobs'][0]
    if inspected['status'] != 'verified':
        record['status'] = 'diverged' if _numerical_failure(child, job, recipe['metrics']) else 'failed'
        record['errors'] = inspected.get('errors', [])
    else:
        record.update(status='completed', metrics=inspected['metrics'])
        # Tokenization is reproducible cache, not a scientific result. Only clean
        # files created by this successful new trial; never touch historical runs.
        for p in (child / job['output']).glob('tokenized-*.arrow'):
            p.unlink()
    record['finished_at'] = time.time()
    write_json(study_run / 'state.json', state)
    return record


def study_report(run):
    run = run_directory(run)
    payload, state = read_json(run / 'study.json'), read_json(run / 'state.json')
    config = payload['config']
    groups = {}
    for b in config['benchmarks']:
        for method in b['methods']:
            cell = state['cells'].get(b['id'] + '/' + method, {})
            if cell.get('status') != 'completed':
                continue
            records = [state['trials'][t] for t in cell['final_trials']]
            names = b.get('final_score_metrics', b['score_metrics'])
            scores = {t['seed']: metric_score(t['metrics'], names) for t in records}
            groups[b['id'] + '/' + method] = {'selected_lr': cell['selected_lr'],
                'score': aggregate_seeds(scores, config['search_seed']),
                'metrics': {name: aggregate_seeds({t['seed']: t['metrics'][name] for t in records}, config['search_seed'])
                            for name in records[0]['metrics']}, 'selection': cell}
    glue = {}
    glue_benchmarks = [b for b in config['benchmarks'] if b['recipe']['workload'] == 'glue']
    labels = config.get('method_labels', {})
    for label in set(labels.values()):
        values = {}
        for seed in config['final_seeds']:
            task_scores = []
            for b in glue_benchmarks:
                method = next((m for m in b['methods'] if labels.get(m) == label), None)
                group = groups.get(b['id'] + '/' + str(method))
                if group is None:
                    break
                task_scores.append(group['score']['per_seed'][str(seed)] * 100)
            if len(task_scores) == 8:
                values[seed] = statistics.mean(task_scores)
        if len(values) == 3:
            glue[label] = aggregate_seeds(values, config['search_seed'])
    result = {'status': state['status'], 'study_hash': payload['study_hash'], 'groups': groups,
              'glue_equal_task_mean_x100': glue,
              'counts': {status: sum(t['status'] == status for t in state['trials'].values())
                         for status in ['planned', 'running', 'completed', 'reused', 'diverged', 'failed']},
              'limitations': ['30% prefix metrics are a proxy, not proof of full-budget optimal LR.',
                             'Search seed participates in final three-seed results.',
                             'GLUE reports development metrics; no held-out test claim.', payload['data_identity_scope']]}
    write_json(run / 'summary.json', result)
    return result


def run_study(run, selection, execute=False):
    if not execute:
        raise ValueError('Explicit --execute required for study training')
    from .runner import gpu_lease
    run = run_directory(run)
    payload = verify_study(run)
    config = payload['config']
    with (run / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(run / 'state.json')
        if state['status'] != 'planned':
            raise ValueError('Study already started; no implicit retries or continuation')
        with gpu_lease(selection, 4) as hardware:
            write_json(run / 'hardware.json', {'gpus': hardware, 'selection': selection})
            state.update(status='running', started_at=time.time())
            write_json(run / 'state.json', state)
            try:
                for b in config['benchmarks']:
                    for method in b['methods']:
                        verify_study(run)
                        key = b['id'] + '/' + method
                        cell = {'status': 'searching', 'scores': {}, 'final_trials': []}
                        state['cells'][key] = cell
                        grid = sorted(b['learning_rates'])
                        def search(lr):
                            trial = _execute_trial(run, payload, state, b, method, lr, config['search_seed'], 'search', hardware)
                            if trial['status'] == 'failed':
                                raise ValueError(f'Infrastructure/execution failure in {key}; selection blocked')
                            score = None if trial['status'] == 'diverged' else metric_score(trial['metrics'], b['score_metrics'])
                            cell['scores'][str(lr)] = score
                            return score
                        scores = {lr: search(lr) for lr in grid}
                        winner = select_lr(scores, grid, b['direction'])
                        extra = boundary_extension(grid, winner)
                        if extra is not None:
                            scores[extra] = search(extra)
                            winner = select_lr(scores, [*grid, extra], b['direction'])
                            cell['boundary_extension'] = extra
                        cell.update(status='final_training', selected_lr=winner,
                                    optimum_bracketed=winner not in {min(scores), max(scores)})
                        write_json(run / 'state.json', state)
                        for seed in config['final_seeds']:
                            t = _execute_trial(run, payload, state, b, method, winner, seed, 'final', hardware)
                            identity = [b['id'], method, winner, seed, 'final']
                            cell['final_trials'].append('final-' + digest(identity)[:14])
                            if t['status'] not in {'completed', 'reused'}:
                                raise ValueError(f'Final-seed failure in {key}; all seeds retained, no replacement')
                        cell['status'] = 'completed'
                        write_json(run / 'state.json', state)
                        study_report(run)
                state.update(status='completed', finished_at=time.time())
            except BaseException as error:
                state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error), finished_at=time.time())
                write_json(run / 'state.json', state)
                study_report(run)
                raise
            write_json(run / 'state.json', state)
    return study_report(run)
