"""Read-only source-derived communication accounting; no torch/GPU imports."""
import bisect
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from glval.common import ROOT, read_json, write_json, file_hash

study = read_json(ROOT / 'runs/lrgrid-3seeds-20261120/state.json')
methods = {'DPAQ': 'v5-n033-research', 'GreedyLoRE': 'greedylore-engineer-streamfix'}
curves, sources, refresh_checks = {}, [], {}
for label, method in methods.items():
    curves[label] = {}
    cell = study['cells']['llama60m/' + method]
    assert cell['status'] == 'completed' and cell['selected_lr'] == .005
    for trial_id in cell['final_trials']:
        trial = study['trials'][trial_id]
        assert trial['status'] in {'completed', 'reused'}
        run = Path(trial['run'])
        plan = read_json(run / 'plan.json')
        job = plan['jobs'][0]
        runtime, output = run / job['runtime'], run / job['output']
        args = plan['recipe']['args']
        assert args['dtype'] == 'bfloat16' and args.get('muon_local_orthogonalization', False) is False
        assert args['num_training_steps'] == 8393 and plan['recipe']['compression_start_step'] == 1000
        raw = read_json(output / 'all_results.json')
        evidence = read_json(output / 'runtime-rank-0.json')
        assert raw['completed_steps'] == evidence['iter'] == 8393
        assert evidence['last_bucket_calls'] == 8393 and evidence['hook_calls'] == 41961
        log = (output / 'stderr.log').read_text(errors='replace')
        points = {int(s): float(v) for s, v in re.findall(r'Eval loss at step (\d+): ([0-9.eE+-]+)', log)}
        points[8393] = raw['final_eval_loss']
        assert sorted(points) == [1, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 8393]
        curves[label][trial['seed']] = points
        if label == 'GreedyLoRE':
            assert evidence['effective_state_configuration']['update_proj_gap'] == 200
            observed = [int(s) + 1 for s in re.findall(r'iter: (\d+), update projection matrix', log)]
            expected = list(range(1001, 8394, 200))
            if observed:
                assert observed == expected
            refresh_checks[str(trial['seed'])] = {'expected_steps': expected, 'logged_steps': observed,
                'evidence_scope': 'Inferred from frozen refresh rule, gap200, initial iter0 and final iter8393; refresh INFO messages are absent when logger filters them.'}
        cfg = read_json(runtime / 'c4/configs/llama_60m_table_iv.json')
        source_names = ['comm_hooks/' + ('sparse_q4_hook.py' if label == 'DPAQ' else 'subspace_hook.py'),
                        'optimizer/muon.py', 'optimizer/muon_utils.py', 'c4/configs/llama_60m_table_iv.json']
        sources.append({'method': label, 'seed': trial['seed'], 'run': str(run),
            'results_sha256': file_hash(output / 'all_results.json'), 'log_sha256': file_hash(output / 'stderr.log'),
            'source_files': {p: file_hash(runtime / p) for p in source_names}})

h, f, layers, vocab = (cfg[k] for k in ['hidden_size', 'intermediate_size', 'num_hidden_layers', 'vocab_size'])
matrices = [(h, h)] * (4 * layers) + [(f, h)] * (2 * layers) + [(h, f)] * layers
matrix_elements = sum(n * m for n, m in matrices)
norm_elements = (2 * layers + 1) * h
head_embedding_elements = 2 * vocab * h
N = matrix_elements + norm_elements + head_embedding_elements
assert N == 60682496 and all(n * m % 128 == 0 for n, m in matrices) and h % 128 == 0
world, rank = 4, 32
allreduce_factor, allgather_factor = 2 * (world - 1), world * (world - 1)
dense_gradient = N * 16 * allreduce_factor
dpaq_gradient = (256 * (N // 128)) * allgather_factor
coefficient_elements = sum(rank * max(n, m) for n, m in matrices)
dense_elements = head_embedding_elements + norm_elements
score_elements = sum(min(n, m) for n, m in matrices)
greedy_gradient = (16 * (coefficient_elements + dense_elements) + 32 * score_elements) * allreduce_factor
assert all(count % world == 0 for count in Counter(matrices).values())
# Muon matrices use BF16 Polar Express outputs; batch counts divide world size.
muon = (matrix_elements // world * 16 + len(matrices) * 8) * allgather_factor
assert (N, matrix_elements, dense_elements, coefficient_elements, score_elements) == (
    60682496, 44269568, 16412928, 5533696, 100352)

def cumulative(method, step):
    warm, compressed = min(step, 1000), max(step - 1000, 0)
    bits = warm * dense_gradient + step * muon
    if method == 'DPAQ':
        bits += compressed * dpaq_gradient
    else:
        refresh = 0 if step <= 1000 else (step - 1001) // 200 + 1
        bits += refresh * dense_gradient + (compressed - refresh) * greedy_gradient
    return bits


def interpolate(method, budget, seed):
    points = curves[method][seed]
    steps = sorted(points)
    bits = [cumulative(method, t) for t in steps]
    assert bits[0] <= budget <= bits[-1]
    i = bisect.bisect_left(bits, budget)
    if bits[i] == budget:
        return {'loss': points[steps[i]], 'equivalent_step': steps[i], 'bracket': [steps[i], steps[i]]}
    a = (budget - bits[i - 1]) / (bits[i] - bits[i - 1])
    return {'loss': points[steps[i - 1]] + a * (points[steps[i]] - points[steps[i - 1]]),
            'equivalent_step': steps[i - 1] + a * (steps[i] - steps[i - 1]),
            'bracket': [steps[i - 1], steps[i]]}

rows = []
for budget in [16 * 10**12, 24 * 10**12, 32 * 10**12]:
    row = {'cluster_sent_bits_budget': budget, 'methods': {}}
    for method in methods:
        per_seed = {seed: interpolate(method, budget, seed) for seed in [1243, 1244, 1245]}
        row['methods'][method] = {
            'estimated_validation_loss_mean': statistics.mean(v['loss'] for v in per_seed.values()),
            'sample_std': statistics.stdev(v['loss'] for v in per_seed.values()),
            'equivalent_step': per_seed[1243]['equivalent_step'],
            'interpolation_bracket': per_seed[1243]['bracket'], 'per_seed': per_seed}
    row['DPAQ_minus_GreedyLoRE'] = (row['methods']['DPAQ']['estimated_validation_loss_mean']
                                   - row['methods']['GreedyLoRE']['estimated_validation_loss_mean'])
    rows.append(row)
report = {
    'scope': '60M, Muon matrixLR.005/scalarLR.001, globalbatch512,8393steps,three seeds; no new training',
    'communication_definition': 'Ideal normalized cluster aggregate sent training tensor bits summed over four ranks; includes gradient collectives and distributed Muon. Excludes headers, initialization and evaluation. Not measured PCIe/NCCL wire traffic.',
    'allreduce_factor_cluster': allreduce_factor, 'allgather_factor_cluster': allgather_factor,
    'model_elements': N, 'assumptions': ['Untied embedding/head, no Linear bias, normal Llama configuration.',
        'DDP buckets contain complete parameter tensors, all element counts divisible by128, hence no packet padding.',
        'Muon shape-batch counts divide world_size4, hence no optimizer AllGather padding.'],
    'per_step_cluster_bits': {'dense_gradient': dense_gradient, 'dpaq_compressed_gradient': dpaq_gradient,
        'greedy_ordinary_gradient_including_scores': greedy_gradient, 'greedy_refresh_gradient': dense_gradient, 'muon_common': muon},
    'refresh_checks': refresh_checks,
    'final_cluster_bits': {m: cumulative(m, 8393) for m in methods},
    'raw_validation_loss_curves': curves, 'comparison': rows,
    'limitations': ['Communication reconstructed from frozen source and shapes, not measured.',
        'Losses at common bit budgets are linearly interpolated between1000step validation points, not directly evaluated.',
        'Same bits correspond to different training steps, data exposure and LR schedule positions.',
        'Seeds include1243 used in LR selection.'], 'sources': sources,
    'communication_reference': 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md'}
write_json(Path(__file__).parent / 'summary.json', report)
print(json.dumps({k: report[k] for k in ['per_step_cluster_bits', 'final_cluster_bits', 'comparison']}, indent=2))
