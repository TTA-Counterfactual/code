"""Reproduce reported statistics and redraw all figures from released scores."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze_historical_events as historical
import audit_h1_horizons
import plan_s2_representative as endpoints
import plot_endpoint_ap50
import plot_oracle_decision_probe
import plot_revision_core_figures as figures
import render_monitor_condition_table
import render_utility_misses_table
import render_utility_threshold_table
import summarize_probe_bootstrap_conditions as bootstrap
import summarize_s1_streams as streams
from study_paths import REPOSITORY


DATA = REPOSITORY / 'data/reference'
PLOT_STYLE = {'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9.5, 'pdf.fonttype': 42}


def load_events():
    original = figures.read(DATA / 'events_historical.csv').assign(cohort='Historical')
    added = figures.read(DATA / 'events_added.csv').assign(cohort='Added')
    all_events = pd.concat([original, added], ignore_index=True)
    all_events['status'] = all_events.robust_sign.fillna('undefined')
    if (len(original) != 2100 or len(added) != 2100 or all_events.flow.nunique() != 84
            or all_events.duplicated(['flow', 'candidate']).any()
            or not all_events.groupby('flow').size().eq(50).all()
            or not all_events.status.eq('undefined').eq(~all_events.valid).all()):
        raise ValueError('Released event roster differs from the recorded 84-stream protocol')
    return original, all_events


def stream_tables(events, output):
    baseline = streams.read_csv(DATA / 's1_verified_stream_means.csv')
    groups = {label: frame for label, frame in events.groupby('flow')}
    for row in baseline:
        group = groups[row['flow']]
        valid = group.loc[group.valid]
        if int(row['valid']) != len(valid) or int(row['undefined']) != len(group) - len(valid):
            raise ValueError(f"Validity mismatch for {row['flow']}")
        for field in streams.METRICS.values():
            estimated = mean(valid[field])
            np.testing.assert_allclose(estimated, float(row[f'mean_{field}']), rtol=0, atol=1e-12)

    summary = streams.summarize(baseline, streams.exact_sign_flip_p)
    contrasts = streams.summarize_paired(baseline, streams.exact_sign_flip_p)
    if len(summary) != 28 or len(contrasts) != 7:
        raise ValueError('Expected the recorded 35-test family')
    family = [(x['method']+' within method', x) for x in summary] + [('AMROD minus STFAR', x) for x in contrasts]
    adjusted = []
    cumulative = 0.0
    for rank, (label, row) in enumerate(sorted(family, key=lambda entry: entry[1]['raw_exact_two_sided_p'])):
        factor = len(family)-rank
        raw = row['raw_exact_two_sided_p']
        cumulative = max(cumulative, min(1., raw*factor))
        adjusted.append(dict(test=label, condition=row['condition'], metric=row['metric'], raw_p=raw, holm_p=cumulative))
    streams.save_csv(output/'s1_verified_stream_means.csv', baseline)
    streams.save_csv(output/'s1_incremental_stream_summary.csv', summary)
    streams.save_csv(output/'s1_paired_native_utility_contrasts.csv', contrasts)
    streams.save_csv(output/'s1_holm_family.csv', adjusted)


def endpoint_tables(output):
    pairs = endpoints.read(DATA / 's2_representative_endpoints_by_seed.csv')
    for entry in pairs:
        entry['seed'] = int(entry['seed'])
        for key in ('source_pp','final_pp','gain_pp'):
            entry[key] = float(entry[key])
        np.testing.assert_allclose(entry['gain_pp'], entry['final_pp']-entry['source_pp'], rtol=0, atol=1e-12)
    summary = endpoints.complete_results(pairs)
    if len(pairs) != 66 or len(summary) != 22:
        raise ValueError('Incomplete representative endpoint results')
    endpoints.write(output/'s2_representative_endpoint_summary.csv', summary)
    (output/'s2_representative_rows.tex').write_text(endpoints.render_table(summary), encoding='utf-8')
    shutil.copyfile(DATA/'endpoints/native_performance_full_precision.csv', output/'table2_single_seed_endpoints.csv')


def bootstrap_tables(output, events):
    support = bootstrap.read(DATA/'probe_bootstrap_support_by_condition.csv')
    raw = {(row['flow'], str(row['candidate'])): row for row in bootstrap.read(DATA/'bootstrap_events.csv')}
    expected = {(row.flow, str(row.candidate)) for row in events.loc[events.valid].itertuples()}
    if len(raw) != 2073 or raw.keys() != expected:
        raise ValueError('Bootstrap records do not cover exactly the defined historical events')
    (output/'probe_bootstrap_support.tex').write_bytes(bootstrap.tex(support))
    for name in ('probe_bootstrap_support_by_condition.csv', 'probe_bootstrap_threshold_fates.csv',
                 'probe_bootstrap_monitor_joint_counts.csv', 'dawn_probe_size_sensitivity.csv'):
        shutil.copyfile(DATA/name, output/name)


def event_and_monitor_tables(events, output, event_filename, monitor_filename):
    utility_rows, monitor_rows = [], []
    for (condition, method), group in events.groupby(['condition', 'method']):
        signs = group.robust_sign
        stream_means = group.loc[group.valid].groupby('flow').U_AP95_pp.mean()
        utility_rows.append(dict(condition=condition, method=method, defined=int(group.valid.sum()),
                                 scheduled=len(group), beneficial=int(signs.eq('beneficial').sum()),
                                 harmful=int(signs.eq('harmful').sum()), uncertain=int(signs.eq('uncertain').sum()),
                                 mean_update_minus_skip_ap5095_pp=mean(stream_means)))
        if method == 'amrod':
            allow, reject = group.normal_monitor_skip.eq(False), group.normal_monitor_skip.eq(True)
            beneficial, harmful = signs.eq('beneficial'), signs.eq('harmful')
            monitor_rows.append(dict(condition=condition, beneficial_allowed=int((beneficial & allow).sum()),
                                     beneficial_rejected=int((beneficial & reject).sum()),
                                     harmful_allowed=int((harmful & allow).sum()),
                                     harmful_rejected=int((harmful & reject).sum()),
                                     uncertain=int(signs.eq('uncertain').sum())))
    streams.save_csv(output/event_filename, utility_rows)
    streams.save_csv(output/monitor_filename, monitor_rows)


def native_pilot_tables(output):
    probe = pd.read_csv(DATA/'dawn_probe_size_sensitivity.csv')
    probe_rows = []
    for step, group in probe.groupby('step'):
        rows = group.set_index('probe').loc[['smaller', 'larger']]
        cells = [str(step)]
        for row in rows.itertuples():
            cells.extend((rf'\({row.utility_pp:+.3f}\)', rf'\({row.repeat_gap_pp:.4f}\)', row.label.capitalize()))
        probe_rows.append(' & '.join(rf'\rev{{{cell}}}' for cell in cells) + r' \\')
    (output/'dawn_larger_probe_rows.tex').write_text('\n'.join(probe_rows)+'\n',encoding='utf-8')
    oracle = DATA/'oracle'
    primary = json.loads((oracle/'dawn_amrod'/'endpoint_comparison.json').read_bytes())
    secondary = json.loads((oracle/'dawn_amrod_seed20261010'/'endpoint_metrics.json').read_bytes())
    overview = json.loads((oracle/'dawn_amrod_seed20261010'/'two_seed_summary.json').read_bytes())
    results = ((primary['seed'], primary['endpoint_images'], overview['primary_metrics'],
                primary['candidate_updates'], primary['candidate_skips']),
               (secondary['seed'], secondary['endpoint_images'], secondary['metrics'],
                secondary['oracle_candidate_updates'], secondary['oracle_candidate_skips']))
    rows = []
    for seed, images, metrics, updates, skips in results:
        row = dict(seed=seed, endpoint_images=images, oracle_updates=updates, oracle_skips=skips)
        for role in ('source', 'native', 'oracle'):
            row[f'{role}_AP50'] = metrics[role]['AP50']
            row[f'{role}_AP50_95'] = metrics[role]['AP50_95']
        rows.append(row)
    streams.save_csv(output/'oracle_endpoint_table.csv', rows)


def supplemental_tables(original, events, out):
    for name, source in (
        ('table1_dataset_layout.csv', DATA/'historical/dataset_layout.csv'),
        ('appendix_historical_seed_tests.csv', DATA/'historical/archived_condition_seed_statistics.csv'),
        ('appendix_historical_paired_tests.csv', DATA/'historical/archived_paired_native_utility_contrasts.csv'),
        ('anchor_comparison.csv', DATA/'h1/anchor_comparison.csv'),
        ('oracle_two_seed_summary.json', DATA/'oracle/dawn_amrod_seed20261010/two_seed_summary.json'),
    ):
        shutil.copyfile(source, out/name)
    # Retain legacy filenames for the historical three-seed diagnostics.
    event_and_monitor_tables(original, out, 'table3_original_event_counts.csv',
                             'table4_original_monitor_counts.csv')
    # Current revised manuscript: Tables 4 and 5 use all six seeds.
    event_and_monitor_tables(events, out, 'table4_six_seed_event_counts.csv',
                             'table5_six_seed_monitor_counts.csv')
    native_pilot_tables(out)
    anchor_rows = audit_h1_horizons.csv.DictReader((out/'anchor_comparison.csv').read_text(encoding='utf-8').splitlines())
    anchors = list(anchor_rows)
    for anchor in anchors:
        anchor['packet'] = int(anchor['packet'])
        for field in ('archived_utility_pp', *(f'h{h}_utility_pp' for h in figures.HORIZONS)):
            anchor[field] = float(anchor[field])
    (out/'h1_replay_rows.tex').write_text(audit_h1_horizons.latex_rows(anchors), encoding='utf-8')


def plot_all(events, diagnostics, tables, out):
    figures.FIGURES, figures.TABLES, figures.RESULTS = out, tables, diagnostics
    with plt.rc_context(PLOT_STYLE):
        figures.event_distribution(events)
        figures.stream_utility(figures.read(tables/'s1_verified_stream_means.csv'))
        misses = figures.utility_misses(events)
        monitor = figures.monitor(events)
        paired = figures.read(DATA/'bootstrap_events.csv')
        bootstrap_totals = figures.bootstrap_support(paired, figures.read(DATA/'probe_bootstrap_support_by_condition.csv'))
        replay = figures.trajectories(figures.read(DATA/'h1/anchor_comparison.csv'))
    plot_endpoint_ap50.plot(plot_endpoint_ap50.endpoints(), out/'final_ap50_paired.pdf')
    oracle = DATA/'oracle'
    first, second = (oracle/name for name in ('dawn_amrod','dawn_amrod_seed20261010'))
    plot_oracle_decision_probe.plot(first/'protocol.json', first/'PREDICTIONS_SUCCESS.json', out/'oracle_decision_probe.pdf',
                                    (second/'protocol.json', second/'PREDICTIONS_SUCCESS.json'))
    dawn = tables/'dawn_paired_bootstrap.csv'
    paired.loc[paired.condition.eq('dawn_sand')].to_csv(dawn,index=False)
    subprocess.run([sys.executable, str(REPOSITORY/'scripts/plot_dawn_sensitivity.py'), str(dawn),
                    str(tables/'dawn_probe_size_sensitivity.csv'), str(out/'dawn_probe_sensitivity.pdf')],check=True)
    return {'episodes':len(events),'streams':events.flow.nunique(),'event_status':events.status.value_counts().to_dict(),
            'utility_misses':misses,'monitor':monitor,'bootstrap':bootstrap_totals,'replay':replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=REPOSITORY/'outputs/reproduction')
    parser.add_argument('--tables-only',action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == DATA or DATA in output.parents:
        parser.error('Choose an output outside the released input data')
    tables, diagnostics, plot_dir = (output/name for name in ('tables','historical','figures'))
    tables.mkdir(parents=True,exist_ok=True)
    diagnostics.mkdir(exist_ok=True)
    original, events = load_events()
    stream_tables(events,tables)
    endpoint_tables(tables)
    bootstrap_tables(tables,original)
    supplemental_tables(original,events,tables)
    historical.analyze(original, figures.read(DATA/'historical/archived_stream_statistics.csv'), diagnostics)
    for name, renderer, source in (
        ('utility_threshold_counts.tex', lambda records: render_utility_threshold_table.render(render_utility_threshold_table.totals(records)), 'utility_thresholds.csv'),
        ('utility_misses_relationships.tex', render_utility_misses_table.render, 'utility_relationships_by_condition.csv'),
        ('monitor_condition_diagnostics.tex', render_monitor_condition_table.render, 'monitor_diagnostics.csv'),
    ):
        (tables/name).write_text(renderer(streams.read_csv(diagnostics/source)),encoding='utf-8')
    if not args.tables_only:
        plot_dir.mkdir(exist_ok=True)
        result = plot_all(events,diagnostics,tables,plot_dir)
        (output/'figure_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f'Verified {len(events)} events in {events.flow.nunique()} streams, 42 representative endpoints, and 2,073 Bootstrap records.')


if __name__ == '__main__':
    main()
