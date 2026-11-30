"""Matched estimated training communication budgets for historical130M seed1243."""
import bisect
from collections import Counter
from pathlib import Path
from glval.common import ROOT, read_json, write_json, file_hash

folder = Path(__file__).parent
histories = read_json(folder / 'history.json')
curves, sources, protocols = {}, [], []
for name, history in histories.items():
    run = Path(history['run'])
    plan = read_json(run / 'plan.json')
    job = next(j for j in plan['jobs'] if j['method_id'] == history['method'])
    runtime, output = run / job['runtime'], run / job['output']
    args = plan['recipe']['args']
    assert args['optimizer'] == 'muon' and args['lr'] == .01 and args['muon_scalar_lr'] == .001
    assert args['dtype'] == 'bfloat16' and args['num_training_steps'] == 20000
    assert args.get('muon_local_orthogonalization', False) is False
    assert plan['recipe']['compression_start_step'] == 1000 and plan['recipe']['world_size'] == 4
    protocols.append(args)
    raw = read_json(output / 'all_results.json')
    rank = read_json(output / 'runtime-rank-0.json')
    assert rank['iter'] == rank['last_bucket_calls'] == raw['completed_steps'] == 20000
    assert rank['hook_calls'] == 159993 and job['seed'] == history['seed'] == 1243
    if name == 'GreedyLoRE':
        assert rank['effective_state_configuration']['matrix_approximation_rank'] == 32
        assert rank['effective_state_configuration']['update_proj_gap'] == 200
    curve = {}
    for row in history['validation_history']:
        assert row['eval_tokens'] == raw['final_eval_tokens'] == 10048075
        step = row.get('update_step', row['_step'])
        assert step == row['_step'] == row['record_step']
        curve[step] = row['eval_loss']
    assert sorted(curve) == [1, *range(1000, 20001, 1000)]
    assert abs(curve[20000] - raw['final_eval_loss']) < 1e-12
    curves[name] = curve
    cfg = read_json(runtime / 'c4/configs/llama_130m.json')
    files = ['optimizer/muon.py', 'optimizer/muon_utils.py', 'c4/configs/llama_130m.json',
             'comm_hooks/' + ('subspace_hook.py' if name == 'GreedyLoRE' else 'sparse_q4_hook.py')]
    sources.append({'method': name, 'run': str(run), 'history_sha256': history['history_sha256'],
        'results_sha256': file_hash(output / 'all_results.json'),
        'source_files': {p: file_hash(runtime / p) for p in files}})
assert protocols[0] == protocols[1]
assert sources[0]['source_files']['optimizer/muon.py'] == sources[1]['source_files']['optimizer/muon.py']
h, f, layers, vocab = (cfg[k] for k in ['hidden_size', 'intermediate_size', 'num_hidden_layers', 'vocab_size'])
matrices = [(h, h)] * (4 * layers) + [(f, h)] * (2 * layers) + [(h, f)] * layers
M = sum(a * b for a, b in matrices)
D = 2 * vocab * h + (2 * layers + 1) * h
N = M + D
assert (N, M, D) == (134105856, 84934656, 49171200)
assert all((a * b) % 128 == 0 for a, b in matrices) and h % 128 == 0
assert all(n % 4 == 0 for n in Counter(matrices).values())
world, r = 4, 32
allreduce, allgather = 2 * (world - 1), world * (world - 1)
warm = N * 16 * allreduce
q4 = (256 * (N // 128)) * allgather
coefficients = sum(r * max(a, b) for a, b in matrices)
scores = sum(min(a, b) for a, b in matrices)
greedy = (16 * (coefficients + D) + 32 * scores) * allreduce
muon = (M // world * 16 + len(matrices) * 8) * allgather

def cumulative(method, steps):
    dense, compressed = min(steps, 1000), max(0, steps - 1000)
    total = dense * warm + steps * muon
    if method == 'DPAQ':
        total += compressed * q4
    else:
        refresh = 0 if steps <= 1000 else (steps - 1001) // 200 + 1
        total += refresh * warm + (compressed - refresh) * greedy
    return total


def interpolate(method, budget):
    curve = curves[method]
    steps = sorted(curve)
    bits = [cumulative(method, s) for s in steps]
    assert bits[0] <= budget <= bits[-1]
    i = bisect.bisect_left(bits, budget)
    if bits[i] == budget:
        return {'estimated_validation_loss': curve[steps[i]], 'equivalent_step': steps[i], 'bracket': [steps[i], steps[i]]}
    weight = (budget - bits[i - 1]) / (bits[i] - bits[i - 1])
    value = curve[steps[i - 1]] + weight * (curve[steps[i]] - curve[steps[i - 1]])
    assert min(curve[steps[i - 1]], curve[steps[i]]) <= value <= max(curve[steps[i - 1]], curve[steps[i]])
    return {'estimated_validation_loss': value,
        'equivalent_step': steps[i - 1] + weight * (steps[i] - steps[i - 1]), 'bracket': [steps[i - 1], steps[i]]}

rows = []
for budget in [64 * 10**12, 96 * 10**12, 128 * 10**12]:
    row = {'cluster_sent_bits_budget': budget, 'methods': {m: interpolate(m, budget) for m in ['DPAQ', 'GreedyLoRE']}}
    row['DPAQ_minus_GreedyLoRE'] = (row['methods']['DPAQ']['estimated_validation_loss'] - row['methods']['GreedyLoRE']['estimated_validation_loss'])
    rows.append(row)
report = {'scope': 'Historical130M seed1243 only, Muon matrixLR.01/scalarLR.001, BF16,rank32,20ksteps; not the current LR grid study.',
    'communication_definition': 'Ideal normalized aggregate sent training tensor bits across four GPUs. Includes gradient payload, Dense warmup/head/embedding/norms, GreedyLoRE FP32 scores and200step Dense refresh, and distributed Muon collectives. Excludes protocol headers, startup and evaluation. Not measured physical wire traffic.',
    'model_elements': N, 'per_step_cluster_bits': {'dense_gradient': warm, 'dpaq_compressed_gradient': q4,
        'greedy_ordinary_gradient_including_scores': greedy, 'muon_common': muon},
    'refresh_steps_inferred_from_frozen_rule': list(range(1001, 20001, 200)),
    'raw_validation_loss_curves': curves, 'comparison': rows,
    'final_cluster_bits': {m: cumulative(m, 20000) for m in curves},
    'final_validation_loss': {m: curves[m][20000] for m in curves}, 'sources': sources,
    'limitations': ['Only one historical seed.', 'Matched-budget losses are linearly interpolated between1000step evaluations.',
        'Source-derived theoretical traffic, not measured NCCL/PCIe bytes.', 'Equal bits correspond to different training steps and LR schedule positions.'],
    'references': ['https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md',
        'https://github.com/wandb/wandb/blob/v0.19.0/wandb/sdk/internal/datastore.py']}
write_json(folder / 'summary.json', report)
print({'per_step_cluster_bits': report['per_step_cluster_bits'], 'final_cluster_bits': report['final_cluster_bits']})
for row in rows:
    print(row)
