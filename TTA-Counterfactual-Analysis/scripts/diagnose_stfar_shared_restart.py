"""Summarize the accepted readouts from the shared-prefix STFAR GPU comparison."""

from collections import Counter
import math

from stfar_dawn_shared_prefix import ANCHOR_PACKET, BRANCHES, LAST_PACKET, ROOT, read, write


AUDIT = ROOT / 'audit/stfar_dawn_loader'
REPORT = AUDIT / 'GPU_RESTART_SHARED_COMPARISON.json'
DIAGNOSTIC = AUDIT / 'GPU_RESTART_SHARED_DIAGNOSTIC.json'


def classify(update, skip, repeat):
    utility = update - skip
    repeat_utility = repeat - skip
    discrepancy = abs(update - repeat)
    uncertain = abs(utility) <= discrepancy + 1e-12 or utility * repeat_utility < 0
    category = 'uncertain' if uncertain else ('beneficial' if utility > 0 else 'harmful')
    return dict(utility_pp=utility, repeat_utility_pp=repeat_utility,
                repeat_discrepancy_pp=discrepancy, category=category)


def diagnose(report):
    packets = report['packet_comparisons']
    if (report['protocol'] != 'shared_prefix' or report['seed'] != 20261012 or report['cursor'] != LAST_PACKET
            or report['anchor_packet'] != ANCHOR_PACKET
            or [row['packet'] for row in packets] != list(range(ANCHOR_PACKET + 1, LAST_PACKET + 1))):
        raise ValueError('Unexpected shared-prefix scope')
    if any(row['packet'] <= ANCHOR_PACKET for row in report['changed_branches']):
        raise ValueError('Reported restart differences include the shared prefix')
    comparisons = []
    detections = report['changed_branches']
    for packet in sorted({row['packet'] for row in detections}):
        slots = [row for row in detections if row['packet'] == packet]
        if {row['branch'] for row in slots} != set(BRANCHES) or len(slots) != len(BRANCHES):
            continue
        scenarios = {}
        for role in ('uninterrupted', 'restarted'):
            ap = {row['branch']: row[f'ap_{role}'] for row in slots}
            if not all(math.isfinite(value) and 0 <= value <= 100 for value in ap.values()):
                raise ValueError('Unexpected AP values in the shared-prefix receipt')
            scenarios[role] = classify(ap['update'], ap['skip'], ap['repeat_update'])
        reference, restarted = scenarios['uninterrupted'], scenarios['restarted']
        comparisons.append(dict(packet=packet, **scenarios,
                                utility_delta_pp=restarted['utility_pp'] - reference['utility_pp'],
                                classification_matches=restarted['category'] == reference['category']))
    return dict(status=report['status'], seed=report['seed'], anchor_packet=ANCHOR_PACKET,
                anchor_matches=report['anchor_matches'],
                identical_input_packets=[r['packet'] for r in packets if r['input_sha256_matches']],
                identical_pre_update_rng_packets=[r['packet'] for r in packets if r['pre_rng_sha256_matches']],
                identical_post_update_rng_packets=[r['packet'] for r in packets if r['post_rng_sha256_matches']],
                terminal_rng_matches=report['rng_matches'],
                terminal_changed_components=dict(Counter(key.partition(':')[0] for key in report['changed_components'])),
                max_abs_branch_delta_pp=max((abs(r['ap_delta_pp']) for r in detections), default=0),
                utility_comparisons=comparisons)


if __name__ == '__main__':
    summary = diagnose(read(REPORT))
    write(DIAGNOSTIC, summary)
    print(f'Shared check: {summary["status"]}; {len(summary["utility_comparisons"])} paired utility comparison')
