"""Read local W&B records in rb mode; extract only validation metrics, no sync."""
import json
import struct
import zlib
from pathlib import Path
from wandb.proto import wandb_internal_pb2
from glval.common import ROOT, read_json, write_json, file_hash


def records(path):
    with path.open('rb') as stream:
        assert stream.read(7) == b':W&B\xe1\xbe\x00'
        pending = None
        while True:
            room = 32768 - stream.tell() % 32768
            if room < 7:
                assert stream.read(room) == b'\x00' * room
            header = stream.read(7)
            if not header:
                assert pending is None
                return
            assert len(header) == 7
            checksum, size, kind = struct.unpack('<IHB', header)
            assert kind in {1, 2, 3, 4}
            assert size <= 32768 - stream.tell() % 32768 or stream.tell() % 32768 == 0
            data = stream.read(size)
            assert len(data) == size and zlib.crc32(bytes([kind]) + data) & 0xffffffff == checksum
            if kind == 1:
                assert pending is None
                yield data
            elif kind == 2:
                assert pending is None
                pending = data
            else:
                assert pending is not None
                pending += data
                if kind == 4:
                    yield pending
                    pending = None


targets = {'GreedyLoRE': ('greedylore-streamfix-130m-full-20261025', 'greedylore-engineer-streamfix'),
           'DPAQ': ('v5-final-four-130m-20261031-offline', 'v5-n033-research')}
result = {}
for name, (run_id, method) in targets.items():
    run = ROOT / 'runs' / run_id
    plan = read_json(run / 'plan.json')
    job = next(j for j in plan['jobs'] if j['method_id'] == method)
    assert job['seed'] == 1243
    output = run / job['output']
    files = list(output.rglob('*.wandb'))
    assert len(files) == 1
    path = files[0]
    before = file_hash(path)
    histories = []
    count = 0
    for packet in records(path):
        count += 1
        message = wandb_internal_pb2.Record()
        message.ParseFromString(packet)
        if not message.HasField('history'):
            continue
        row = {item.key or '.'.join(item.nested_key): json.loads(item.value_json) for item in message.history.item}
        if 'eval_loss' in row:
            selected = {k: v for k, v in row.items() if k in {'eval_loss', 'eval_ppl', 'eval_tokens', 'update_step', '_step'}}
            selected['record_step'] = message.history.step.num
            histories.append(selected)
    assert file_hash(path) == before
    result[name] = {'run': str(run), 'method': method, 'seed': 1243, 'history_file': str(path),
                    'history_sha256': before, 'records_parsed_with_crc': count, 'validation_history': histories}
    print(name, 'records', count, 'validation_points', len(histories), 'last_validation', histories[-1])
write_json(Path(__file__).parent / 'history.json', result)
