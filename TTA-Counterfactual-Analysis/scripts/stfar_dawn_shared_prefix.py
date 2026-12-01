"""Prepare and evaluate a GPU restart comparison from one STFAR DAWN prefix."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

from compare_stfar_dawn_restart import BRANCHES, compare, read
from source_edit import replace_once
from s1_checkpoint import atomic_write


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = ROOT / 'experiments/S1/runners'
FORMAL = ROOT / 'runners/formal50_stfar_dawn_sand.py'
RUNNER = RUNNERS / 'formal50_stfar_dawn_shared_prefix.py'
ANCHOR_PACKET = 4
LAST_PACKET = 7


def write(path, value):
    atomic_write(path, json.dumps(value, indent=2).encode('utf-8'))


def prepare():
    script = FORMAL.read_text(encoding='utf-8')
    script = replace_once(
        script, "R=Path(os.environ['TTA_S1_INPUT']);OUT=None",
        'from stfar_dawn_shared_prefix import (ANCHOR_PACKET, LAST_PACKET, anchor_fingerprint,\n'
        '    packet_fingerprint, snapshot, validate_start)\n' "R=Path(os.environ['TTA_S1_INPUT']);OUT=None")
    script = replace_once(
        script, 'args=parser.parse_args()',
        "parser.add_argument('--shared-phase', choices=('reference', 'restarted'), required=True);"
        'args=parser.parse_args()\n'
        '    if args.seed != 20261012 or args.stop_after_packet != LAST_PACKET:\n'
        '        raise ValueError("Shared-prefix pilot uses seed 20261012 through packet 7")')
    script = replace_once(
        script, "    if (OUT/'latest_state.pt').exists():",
        "    validate_start(OUT,args.shared_phase)\n    if (OUT/'latest_state.pt').exists():")
    script = replace_once(
        script, '    for index,batch in enumerate(packets,offset+1):\n',
        '    expected_offset=ANCHOR_PACKET if args.shared_phase=="restarted" else 0\n'
        '    if offset != expected_offset:raise ValueError("Unexpected shared-prefix cursor")\n'
        '    anchor=anchor_fingerprint(runner,v) if offset else None\n'
        '    trace=[]\n'
        '    for index,batch in enumerate(packets,offset+1):\n'
        '        if index>ANCHOR_PACKET:trace.append(packet_fingerprint(index,batch,v))\n')
    start = '        if index==args.stop_after_packet or (index in protocol'
    stop = '        if index==args.stop_after_packet:\n'
    original_save = script[script.index(start):script.index(stop, script.index(start))]
    script = replace_once(
        script, original_save,
        "        if index==ANCHOR_PACKET and args.shared_phase=='reference':\n"
        '            save_stfar(OUT,runner,cfg,protocol,events,v)\n'
        '            anchor=anchor_fingerprint(runner,v)\n'
        '        if index>ANCHOR_PACKET:trace[-1]["post_rng_sha256"]=v.digest(v.rng())\n')
    script = replace_once(
        script, '            return\n        if index%25==0:',
        '            snapshot(OUT,args.shared_phase,anchor,trace)\n'
        '            return\n        if index%25==0:')
    header = '# Shared-prefix diagnostic only. Formal source SHA-256: '
    script = header + sha256(FORMAL.read_bytes()).hexdigest() + '\n' + script
    compile(script, str(RUNNER), 'exec')
    RUNNER.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(RUNNER, script.encode('utf-8'))
    return sha256(RUNNER.read_bytes()).hexdigest()


def anchor_fingerprint(runner, validator):
    return dict(packet=runner.iter, rng_sha256=validator.digest(validator.rng()),
                components_sha256=sha256(json.dumps(validator.components(runner), sort_keys=True).encode()).hexdigest())


def packet_fingerprint(index, batch, validator):
    return dict(packet=index, input_sha256=validator.digest(batch), pre_rng_sha256=validator.digest(validator.rng()))


def validate_start(output, phase):
    checkpoint = output / 'latest_state.pt'
    reference = output / 'reference' / 'SHARED_TRACE.json'
    restarted = output / 'restarted' / 'SHARED_TRACE.json'
    if phase == 'reference' and (checkpoint.exists() or reference.exists() or restarted.exists()):
        raise ValueError('Reference needs a fresh shared-prefix workspace')
    if phase == 'restarted' and (not checkpoint.is_file() or not reference.is_file() or restarted.exists()):
        raise ValueError('Restart needs the saved packet 4 and its completed reference trace')


def snapshot(output, phase, anchor, trace):
    if anchor is None or anchor['packet'] != ANCHOR_PACKET:
        raise ValueError('Missing shared start state')
    if [row['packet'] for row in trace] != list(range(ANCHOR_PACKET + 1, LAST_PACKET + 1)):
        raise ValueError('Incomplete shared-prefix packet trace')
    destination = output / phase
    destination.mkdir(exist_ok=True)
    for name in ('PILOT_SEGMENT.json', 'events.json', 'execution_provenance.json', 'manifest.json'):
        copyfile(output / name, destination / name)
    for row in read(destination / 'events.json'):
        for branch in BRANCHES:
            name = f'event_{row["stream_index"]}_{branch}.json'
            copyfile(output / name, destination / name)
    write(destination / 'SHARED_TRACE.json', dict(phase=phase, anchor=anchor, packets=trace))


def compare_shared(output):
    left, right = (read(output / phase / 'SHARED_TRACE.json') for phase in ('reference', 'restarted'))
    expected = list(range(ANCHOR_PACKET + 1, LAST_PACKET + 1))
    if (left['phase'] != 'reference' or right['phase'] != 'restarted'
            or any(item['anchor']['packet'] != ANCHOR_PACKET
                   or [row['packet'] for row in item['packets']] != expected for item in (left, right))):
        raise ValueError('Unexpected shared-prefix trace layout')
    digest_fields = ('input_sha256', 'pre_rng_sha256', 'post_rng_sha256')
    comparisons = [dict(packet=a['packet'], **{f'{field}_matches': a[field] == b[field] for field in digest_fields})
                   for a, b in zip(left['packets'], right['packets'])]
    anchor_matches = left['anchor'] == right['anchor']
    trace_matches = all(all(row[f'{field}_matches'] for field in digest_fields) for row in comparisons)
    result = compare(output / 'reference', output / 'restarted', runner=RUNNER)
    native_status = result['status']
    if any(row['packet'] <= ANCHOR_PACKET for row in result['changed_branches']):
        raise ValueError('Shared prefix predictions changed before the restart boundary')
    result.update(status='exact_match' if anchor_matches and trace_matches and native_status == 'exact_match' else 'divergence',
                  protocol='shared_prefix', anchor_matches=anchor_matches, trace_matches=trace_matches,
                  packet_comparisons=comparisons, anchor_packet=ANCHOR_PACKET, native_end_status=native_status,
                  formal_script_sha256=sha256(FORMAL.read_bytes()).hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--compare', type=Path, nargs=2, metavar=('WORKSPACE', 'RECEIPT'))
    args = parser.parse_args()
    if args.prepare == bool(args.compare):
        parser.error('Choose --prepare or --compare WORKSPACE RECEIPT')
    if args.prepare:
        print(prepare())
        return 0
    workspace, receipt = args.compare
    result = compare_shared(workspace)
    write(receipt, result)
    print(result['status'], receipt)
    return 0 if result['status'] == 'exact_match' else 1


if __name__ == '__main__':
    raise SystemExit(main())
