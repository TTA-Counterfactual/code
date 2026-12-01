"""Run the predeclared second Oracle seed on the unchanged DAWN Sand split."""

import argparse
from hashlib import sha256
import json
from statistics import mean, stdev

from prepare_g1_dawn import G1, encoded, freeze, read
from recover_oracle_endpoint_controls import control_predictions, endpoint_metrics
from run_g1_amrod_dawn import choose, inputs, locked, run
from s1_checkpoint import atomic_write


SEED = 20261010
WORK = G1.with_name('dawn_amrod_seed20261010')
INPUTS = ('adaptation_images.json', 'decision_probe_gt.json', 'endpoint_images.json', 'endpoint_gt.json')


def prepare():
    primary, primary_hash, *_ = inputs()
    WORK.mkdir(parents=True, exist_ok=True)
    signatures = {}
    for name in INPUTS:
        locked(name, primary, G1)
        signatures[name] = freeze(WORK / name, (G1 / name).read_bytes())
    protocol = dict(primary, seed=SEED, primary_protocol_sha256=primary_hash, inputs_sha256=signatures)
    freeze(WORK / 'protocol.json', encoded(protocol))
    inputs(WORK, seed=SEED)
    print('Second seed frozen: same image order, split, positions, rules and config')
    return protocol, primary_hash


def inspect_run(directory, role, protocol, signature):
    receipt = read(directory / 'PREDICTIONS_SUCCESS.json')
    prediction = (directory / 'endpoint_predictions.json').read_bytes()
    decisions = receipt['decisions']
    expected = protocol['candidate_steps'] if role == 'oracle' else []
    if (receipt['status'] != f'{role}_predictions_complete' or receipt['protocol_sha256'] != signature
            or receipt['endpoint_predictions_sha256'] != sha256(prediction).hexdigest()
            or receipt['endpoint_images'] != protocol['endpoint_images']
            or receipt['completed_steps'] != protocol['adaptation_images']
            or [row['cursor'] for row in decisions] != expected
            or any(row['action'] not in ('update', 'skip') for row in decisions)):
        raise ValueError(f'Second-seed {role} receipt does not match the frozen protocol')
    if decisions:
        stream = locked('adaptation_images.json', protocol, WORK)
        for row in decisions:
            action = choose(row['update_ap5095_pp'], row['skip_ap5095_pp'], row['repeat_ap5095_pp'])
            if row['image_id'] != stream[row['cursor']-1]['id'] or action != (row['action'], row['reason']):
                raise ValueError(f"Invalid second-seed Oracle decision at position {row['cursor']}")
    return receipt, json.loads(prediction)


def paired_metrics(metrics):
    return {role: {metric: value - metrics[role][metric] for metric, value in metrics['oracle'].items()}
            for role in ('native', 'source')}


def describe(first, second):
    if first is None:
        return dict(n=1, mean=second, sample_sd=None)
    return dict(n=2, mean=mean((first, second)), sample_sd=stdev((first, second)))


def primary_metrics(source, n_images):
    first = G1 / 'matched_endpoint_metrics.json'
    if first.is_file():
        primary = read(first)
        if (primary['status'] != 'oracle_matched_endpoint_verified' or primary['endpoint_images'] != n_images
                or primary['metrics']['source'] != source or not all(primary['matched_ap5095'].values())):
            raise ValueError('Primary seed is not an accepted matched comparison')
        return primary['metrics'], primary['oracle_minus']

    accepted = read(G1 / 'endpoint_comparison.json')
    diagnostic = read(G1 / 'control_endpoint_candidates.json')
    match = diagnostic['matched_ap5095']
    if (accepted['seed'] != 20261009 or accepted['endpoint_images'] != n_images
            or diagnostic['endpoint_images'] != n_images or not match['source'] or not match['oracle']
            or match['native'] or diagnostic['metrics']['source'] != source
            or diagnostic['metrics']['oracle']['AP50_95'] != accepted['oracle_ap5095_pp']):
        raise ValueError('Primary-seed control mismatch is not confined to the recovered Native predictions')
    metrics = dict(source=source, oracle=diagnostic['metrics']['oracle'],
                   native=dict(AP50=None, AP50_95=accepted['native_ap5095_pp']))
    changes = {role: {metric: value - metrics[role][metric] if metrics[role][metric] is not None else None
                      for metric, value in metrics['oracle'].items()} for role in ('native', 'source')}
    return metrics, changes


def score(protocol, primary_hash):
    annotation = locked('endpoint_gt.json', protocol, WORK)
    ids = sorted(row['id'] for row in annotation['images'])
    if len(ids) != protocol['endpoint_images'] or set(ids) != {row['id'] for row in locked('endpoint_images.json', protocol, WORK)}:
        raise ValueError('Second-seed endpoint annotations do not match the frozen image list')
    signature = sha256((WORK / 'protocol.json').read_bytes()).hexdigest()
    categories = protocol['evaluation_category_ids']
    metrics, receipts = {}, {}
    for role, directory in (('oracle', WORK), ('native', WORK / 'native')):
        receipt, predictions = inspect_run(directory, role, protocol, signature)
        receipts[role] = receipt
        metrics[role] = endpoint_metrics(annotation, predictions, ids, categories)
    recovered, controls = control_predictions(primary_hash)
    if recovered['endpoint_images'] != len(ids):
        raise ValueError('Recovered fixed Source does not match the shared endpoint')
    metrics['source'] = endpoint_metrics(annotation, json.loads(controls['source']), ids, categories)
    if metrics['source']['AP50_95'] != read(G1 / 'endpoint_comparison.json')['source_ap5095_pp']:
        raise ValueError('Recovered fixed Source differs from the accepted AP50:95')

    decisions = receipts['oracle']['decisions']
    updates = sum(row['action'] == 'update' for row in decisions)
    report = dict(status='second_oracle_seed_evaluated', seed=SEED, endpoint_images=len(ids),
                  metrics=metrics, oracle_minus=paired_metrics(metrics), oracle_candidate_updates=updates,
                  oracle_candidate_skips=len(decisions)-updates, oracle_candidate_update_fraction=updates/len(decisions),
                  timing={role: {key: receipt[key] for key in ('process_start_cursor', 'process_elapsed_seconds')}
                          for role, receipt in receipts.items()})
    atomic_write(WORK / 'endpoint_metrics.json', encoded(report))

    primary, primary_changes = primary_metrics(metrics['source'], len(ids))
    summary = dict(seeds=[20261009, SEED], endpoint_images=len(ids), primary_metrics=primary,
                   primary_oracle_minus=primary_changes,
                   metrics={role: {metric: describe(primary[role][metric], value)
                                   for metric, value in values.items()} for role, values in metrics.items()},
                   oracle_minus={role: {metric: describe(primary_changes[role][metric], value)
                                        for metric, value in values.items()}
                                 for role, values in report['oracle_minus'].items()})
    atomic_write(WORK / 'two_seed_summary.json', encoded(summary))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'preflight', 'oracle', 'native', 'score'))
    stage = parser.parse_args().stage
    protocol, primary_hash = prepare()
    if stage in ('preflight', 'oracle', 'native'):
        run(stage == 'preflight', WORK, seed=SEED, native=stage == 'native')
    elif stage == 'score':
        score(protocol, primary_hash)
