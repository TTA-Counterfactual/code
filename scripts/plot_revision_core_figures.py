"""Render the revised paper figures from accepted scores and archived summaries."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from analyze_historical_events import count_matrix, metrics, relationship
from historical_prediction_inputs import EVENTS, ROOT
from plot_utility_fn import CONDITIONS


FIGURES = ROOT / 'manuscript/figures'
AUDIT = ROOT / 'audit/figure_update'
RESULTS = ROOT / 'results/historical_event_analysis'
TABLES = ROOT / 'tables'
METHODS = {'stfar': 'STFAR', 'amrod': 'AMROD'}
COLORS = {'beneficial': '#207D73', 'harmful': '#B65237', 'uncertain': '#8C96AB', 'undefined': '#E5E7EB'}
METHOD_COLORS = {'stfar': '#266692', 'amrod': '#A34F2C'}
HORIZONS = (0, 1, 5, 10, 20)
METRIC_LABELS = {'precision': 'Precision', 'recall': 'Recall', 'specificity': 'Specificity',
                 'f1': 'F1', 'balanced_accuracy': 'Balanced accuracy'}


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def save(figure, name):
    figure.savefig(FIGURES / name, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(figure)


def style(axis, grid='x'):
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis=grid, color='#E2E7ED', linewidth=.6)
    axis.set_axisbelow(True)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_events(streams):
    historical = read(EVENTS)
    work = ROOT / 'experiments/S1/results/formal50_event_analysis'
    new_streams = streams.loc[streams.source.eq('added')]
    check(len(new_streams) == 42, 'Expected 42 added streams')

    added = []
    for flow in new_streams.itertuples():
        event_path = work / flow.flow
        receipt = json.loads((event_path / 'SUCCESS.json').read_bytes())
        event_rows = read(event_path / 'candidate_events.csv')
        check(receipt['status'] == 'offline_event_errors_complete' and receipt['flow'] == flow.flow
              and receipt['candidates'] == len(event_rows) == 50 and event_rows.flow.eq(flow.flow).all()
              and 'score0.5,IoU0.5' in receipt['rules'], f'Unexpected scoring receipt for {flow.flow}')
        added.append(event_rows.assign(method=flow.method, condition=flow.condition, seed=flow.seed))

    events = pd.concat([historical.assign(cohort='Historical'),
                        pd.concat(added, ignore_index=True).assign(cohort='Added')], ignore_index=True)
    events['status'] = events.robust_sign.fillna('undefined')
    check(len(events) == 4200 and events.flow.nunique() == 84 and not events.duplicated(['flow', 'candidate']).any()
          and events.groupby('flow').size().eq(50).all() and events.groupby(['method', 'condition']).flow.nunique().eq(6).all(),
          'Incomplete or duplicated S1 events')
    check(set(events.status) == set(COLORS) and events.status.eq('undefined').eq(~events.valid).all()
          and events.loc[events.valid, 'status'].eq('uncertain').eq(events.loc[events.valid, 'uncertain']).all(),
          'Numerical-control labels do not match event validity')
    defined = events.loc[events.valid]
    check(np.isfinite(defined[['U_AP95_pp', 'delta_FN']]).all().all(), 'Missing utility or matched object count')
    actual = defined.groupby('flow').U_AP95_pp.agg(['size', 'mean']).reindex(streams.flow)
    np.testing.assert_array_equal(actual['size'], streams.valid)
    np.testing.assert_allclose(actual['mean'], streams.mean_U_AP95_pp, rtol=0, atol=1e-12)
    check(events.loc[events.cohort.eq('Historical')].groupby(['flow', 'method']).size().size == 42,
          'Historical event cohort does not match the accepted stream count')
    return events


def event_distribution(events):
    rows = np.arange(len(CONDITIONS))
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.45), sharey=True)
    figure.subplots_adjust(left=.22, right=.965, bottom=.27, top=.90, wspace=.19)
    for axis, (method, label) in zip(axes, METHODS.items()):
        counts = (events.loc[events.method.eq(method)].groupby(['condition', 'status']).size().unstack(fill_value=0)
                  .reindex(index=CONDITIONS, columns=COLORS, fill_value=0))
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(7, 300))
        left = np.zeros(len(rows))
        for status, color in COLORS.items():
            width = counts[status].to_numpy() / 300
            axis.barh(rows, width, left=left, height=.64, color=color, edgecolor='white', linewidth=.4)
            if status in ('beneficial', 'harmful'):
                for i, count in enumerate(counts[status]):
                    axis.text(left[i]+width[i]/2, rows[i], str(count), ha='center', va='center', color='white', fontsize=8)
            left += width
        style(axis)
        axis.set(title=label, xlim=(0, 1), xticks=np.arange(0, 1.01, .25))
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.tick_params(axis='y', length=0)
    axes[0].set(yticks=rows, yticklabels=list(CONDITIONS.values()))
    axes[0].invert_yaxis()
    figure.supxlabel('Share of candidate events', y=.16, fontsize=9)
    legend = [Patch(facecolor=color, label=label) for color, label in zip(
        COLORS.values(), ('Beneficial', 'Harmful', 'Numerically uncertain', 'Undefined'))]
    figure.legend(handles=legend, loc='lower center', bbox_to_anchor=(.55, .01), ncols=4, frameon=False)
    save(figure, 'event_outcomes_six_seeds.pdf')


def stream_utility(streams):
    summary = read(TABLES / 's1_incremental_stream_summary.csv').query("metric == 'AP50:95'")
    check(len(summary) == 14 and summary.n.eq(6).all() and summary.coverage.eq('complete').all(),
          'Expected 14 complete six-seed AP50:95 summaries')
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 4.0), sharex=True, sharey=True)
    figure.subplots_adjust(left=.22, right=.965, bottom=.22, top=.90, wspace=.16)
    limit = 1.08*max(streams.mean_U_AP95_pp.abs().max(), summary.t95_low_pp.abs().max(), summary.t95_high_pp.abs().max())
    for axis, (method, label) in zip(axes, METHODS.items()):
        for row, condition in enumerate(CONDITIONS):
            group = streams.loc[streams.condition.eq(condition) & streams.method.eq(method)].sort_values('seed')
            estimate = summary.loc[summary.condition.eq(condition) & summary.method.eq(method)].iloc[0]
            np.testing.assert_allclose([group.mean_U_AP95_pp.mean(), group.mean_U_AP95_pp.std(ddof=1)],
                                       [estimate.mean_pp, estimate.stream_sd_pp], rtol=0, atol=1e-12)
            axis.scatter(group.mean_U_AP95_pp.iloc[:3], row + np.array([-.27, -.14, -.01]),
                         marker='o', s=19, facecolors='white', edgecolors=METHOD_COLORS[method], linewidths=.9)
            axis.scatter(group.mean_U_AP95_pp.iloc[3:], row + np.array([-.27, -.14, -.01]),
                         marker='^', s=21, color=METHOD_COLORS[method], linewidths=0)
            axis.errorbar(estimate.mean_pp, row+.24, xerr=[[estimate.mean_pp-estimate.t95_low_pp],
                         [estimate.t95_high_pp-estimate.mean_pp]], fmt='D', color='#20272E', markersize=3.6, capsize=2.5)
        axis.axvline(0, color='#8391A0', linewidth=.85, zorder=1)
        style(axis, 'both')
        axis.set(title=label, xlim=(-limit, limit))
        axis.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        axis.tick_params(axis='y', length=0)
    axes[0].set(yticks=np.arange(len(CONDITIONS)), yticklabels=list(CONDITIONS.values()), ylim=(len(CONDITIONS)-.5, -.5))
    figure.supxlabel('Stream mean Update − Skip AP50:95 (percentage points)', y=.13, fontsize=9)
    handles = [Line2D([], [], marker='o', markerfacecolor='white', color='#455566', linestyle='None', label='Historical stream'),
               Line2D([], [], marker='^', color='#455566', linestyle='None', label='Added stream'),
               Line2D([], [], marker='D', color='#20272E', label='Six-stream mean and 95% t interval')]
    figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .018), ncols=3, frameon=False)
    save(figure, 'stream_utility_six_seeds.pdf')


def utility_misses(events):
    history = read(RESULTS / 'utility_relationships_by_condition.csv').set_index(['condition', 'method'])
    figure, axes = plt.subplots(4, 4, figsize=(7.25, 6.6), layout='constrained')
    stats = []
    for index, condition in enumerate(CONDITIONS):
        for j, method in enumerate(METHODS):
            axis = axes.flat[2*index+j]
            group = events.loc[events.valid & events.condition.eq(condition) & events.method.eq(method)]
            estimates = pd.DataFrame([dict(cohort=rows.cohort.iloc[0], **relationship(rows))
                                      for _, rows in group.groupby('flow')])
            previous = estimates.loc[estimates.cohort.eq('Historical'), 'spearman'].mean()
            check(len(estimates)==6 and estimates[['spearman', 'slope_fn_per_pp']].notna().all().all(),
                  f'Missing within-stream association for {method} {condition}')
            np.testing.assert_allclose(previous, history.loc[(condition, method), 'flow_mean_spearman'], rtol=0, atol=1e-12)
            current = estimates.spearman.mean()
            slope = estimates.slope_fn_per_pp.mean()
            for cohort, color, marker in (('Historical', '#8897A7', 'o'), ('Added', METHOD_COLORS[method], '^')):
                subset = group.loc[group.cohort.eq(cohort)]
                axis.scatter(subset.U_AP95_pp, subset.delta_FN, s=8, alpha=.44, color=color, marker=marker, linewidths=0)
            x, y = group.U_AP95_pp, group.delta_FN
            grid = np.array([x.min(), x.max()])
            axis.plot(grid, y.mean() + slope*(grid-x.mean()), color='#1B222B', linewidth=.95)
            axis.axhline(0, color='#B3BEC8', linewidth=.55, zorder=0)
            axis.axvline(0, color='#B3BEC8', linewidth=.55, zorder=0)
            title = CONDITIONS[condition].replace('Gaussian', 'Gauss.')
            axis.set_title(f'{title}\n{METHODS[method]} · n={len(group)}\nρ₃ {previous:+.2f}    ρ₆ {current:+.2f}',
                           loc='left', fontsize=7.5, linespacing=1.2)
            axis.spines[['top', 'right']].set_visible(False)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            axis.yaxis.set_major_locator(MaxNLocator(4))
            axis.tick_params(labelsize=7)
            stats.append(dict(condition=condition, method=method, n=len(group), rho_three=previous,
                              rho_six=current, within_stream_slope_mean=slope))
    for axis in axes.flat[14:]:
        axis.set_axis_off()
    figure.legend(handles=[Line2D([], [], marker='o', color='#8897A7', linestyle='None', label='Historical events'),
                           Line2D([], [], marker='^', color='#496C91', linestyle='None', label='Added events'),
                           Line2D([], [], color='#1B222B', label='Six-stream mean slope')],
                  loc='lower center', bbox_to_anchor=(.745, .10), frameon=False, fontsize=8)
    figure.supxlabel('Update − Skip AP50:95 (percentage points)', fontsize=9)
    figure.supylabel('Change in missed annotated objects', fontsize=9)
    save(figure, 'utility_vs_missed_six_seeds.pdf')
    return stats


def monitor(events):
    selected = events.loc[events.method.eq('amrod')].copy()
    check(selected.normal_monitor_skip.isin([0, 1, True, False]).all(), 'Missing native monitor decision')
    by_condition = {}
    history_counts = np.zeros(4, dtype=int)
    for condition, group in selected.groupby('condition'):
        flows = []
        for _, rows in group.groupby('flow'):
            confusion = count_matrix(rows, rows.status.eq('beneficial'), rows.status.eq('harmful'))
            if rows.cohort.iloc[0] == 'Historical':
                history_counts += confusion
            flows.append(confusion)
        by_condition[condition] = np.asarray(flows)
    counts_all = np.concatenate(list(by_condition.values())).sum(axis=0)
    archived = read(RESULTS / 'monitor_diagnostics.csv').query("condition == 'all_conditions' and policy == 'definite_only'").iloc[0]
    np.testing.assert_array_equal(history_counts, archived[['tp', 'fp', 'tn', 'fn']].to_numpy(dtype=int))
    check(counts_all.sum() == selected.status.isin(['beneficial', 'harmful']).sum(), 'Confusion counts do not cover every definite event')
    old = {m: [archived[m], archived[m+'_lo'], archived[m+'_hi']] for m in METRIC_LABELS}
    rng = np.random.default_rng(20261127)
    bootstrap = np.zeros((10000, 4), dtype=int)
    for stratum in by_condition.values():
        bootstrap += stratum[rng.integers(0, len(stratum), (len(bootstrap), len(stratum)))].sum(axis=1)
    drawn = metrics(bootstrap)
    pooled = metrics(counts_all)
    full = {m: [float(pooled[m]), *np.quantile(drawn[m], [.025, .975]).tolist()] for m in METRIC_LABELS}

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.3, 3.9), gridspec_kw={'width_ratios': [1.18, 1]})
    figure.subplots_adjust(left=.205, right=.99, top=.84, bottom=.25, wspace=.56)
    origin = np.zeros(len(CONDITIONS), dtype=int)
    confuse = [('Beneficial: Allow', '#207D73'), ('Harmful: Allow', '#B65237'),
               ('Harmful: Reject', '#476A97'), ('Beneficial: Reject', '#87719E')]
    for i, (_, color) in enumerate(confuse):
        width = np.array([by_condition[c][:, i].sum() for c in CONDITIONS])
        left.barh(np.arange(7), width, left=origin, height=.63, color=color, edgecolor='white', linewidth=.45)
        origin += width
    left.set(title='A  Six-seed decisions', yticks=np.arange(7), yticklabels=list(CONDITIONS.values()),
             xlim=(0, 300), xticks=(0, 100, 200, 300), xlabel='Definite events')
    left.invert_yaxis()
    style(left)
    figure.legend(handles=[Patch(facecolor=color, label=label) for label, color in confuse], ncols=2, frameon=False,
                  loc='lower left', bbox_to_anchor=(.05, .018), fontsize=8)
    right.set(title='B  Pooled diagnostic metrics', yticks=np.arange(5), yticklabels=list(METRIC_LABELS.values()),
              xlim=(29, 85), xticks=(30, 40, 50, 60, 70), xlabel='Percent')
    right.invert_yaxis()
    for i, name in enumerate(METRIC_LABELS):
        for values, shift, color, marker in ((old, -.16, '#6C7B8A', 'o'), (full, .16, '#266692', 'D')):
            center, low, high = np.array(values[name])*100
            right.errorbar(center, i+shift, xerr=[[center-low], [high-center]], color=color,
                           fmt=marker, capsize=2, markersize=3.8)
            right.text(84.2, i+shift, f'{center:.1f}%', va='center', ha='right', fontsize=7.8, color=color)
    style(right)
    right.axvline(72, linewidth=.6, color='#E2E7ED')
    figure.legend(handles=[Line2D([], [], marker='o', color='#6C7B8A', label='Historical 3 seeds'),
                           Line2D([], [], marker='D', color='#266692', label='All 6 seeds')], ncols=1, frameon=False,
                  loc='lower right', bbox_to_anchor=(.995, .018), fontsize=8)
    save(figure, 'amrod_monitor_six_seeds.pdf')
    return dict(candidates=len(selected), definite=int(counts_all.sum()),
                numerically_uncertain=int(selected.status.eq('uncertain').sum()), undefined=int(selected.status.eq('undefined').sum()),
                confusion=dict(zip(('tp','fp','tn','fn'), map(int, counts_all))), historical=old, six_seed=full)


def bootstrap_support(rows=None, archival=None):
    if archival is None:
        archival = read(TABLES / 'probe_bootstrap_support_by_condition.csv')
    labels = ['beneficial', 'harmful', 'inconclusive']
    if rows is None:
        rows = pd.concat([read(ROOT / f'results/{name}_bootstrap/paired_bootstrap.csv') for name in
                          ('clipart','coco_fog','coco_gaussian','dawn','exdark','pascal_fog','pascal_gaussian')], ignore_index=True)
    check(len(rows) == 2073 and not rows.duplicated(['flow', 'candidate']).any(), 'Bootstrap sample coverage differs')
    crossed = rows.lower_pp.le(0) & rows.upper_pp.ge(0)
    check(crossed.eq(rows.joint_label.eq('inconclusive')).all() and rows.joint_label.eq(rows.bootstrap_label).all(),
          'Joint classification is not equivalent to the zero-crossing partition')
    table = (rows.groupby(['condition', 'method', 'joint_label']).size().unstack(fill_value=0)
             .reindex(pd.MultiIndex.from_frame(archival[['condition', 'method']]))[labels])
    np.testing.assert_array_equal(table, archival[[f'joint_label_{label}' for label in labels]])
    pooled = table.groupby('condition').sum().reindex(CONDITIONS)
    totals = pooled.sum()
    figure, (axis, values) = plt.subplots(1, 2, figsize=(7.1, 3.35), gridspec_kw={'width_ratios': [3.3, 1.1]})
    figure.subplots_adjust(left=.24, right=.97, top=.78, bottom=.20, wspace=.07)
    bins = np.arange(7)
    for orientation, label in [(-1, 'harmful'), (1, 'beneficial')]:
        amount = pooled[label].to_numpy()
        axis.barh(bins, orientation*amount, height=.58, color=COLORS[label])
        for row, count in enumerate(amount):
            axis.text(orientation*(count+1.15), row, str(count), ha='left' if orientation==1 else 'right', va='center')
    extent = 1.24*max(pooled.harmful.max(), pooled.beneficial.max())
    axis.set(yticks=bins, yticklabels=list(CONDITIONS.values()), xlim=(-extent, extent), ylim=(6.55, -.55), xlabel='Supported events')
    axis.xaxis.set_major_locator(MaxNLocator(5, symmetric=True, integer=True))
    axis.xaxis.set_major_formatter(lambda x, pos: f'{abs(x):g}')
    axis.tick_params(axis='y', length=0)
    style(axis)
    axis.axvline(0, color='#6D7B89', linewidth=.8)
    axis.text(.24, 1.08, f'Harmful · {totals.harmful}', transform=axis.transAxes, ha='center', color=COLORS['harmful'], weight='bold')
    axis.text(.76, 1.08, f'Beneficial · {totals.beneficial}', transform=axis.transAxes, ha='center', color=COLORS['beneficial'], weight='bold')
    values.set(ylim=(6.55, -.55), xlim=(0, 1))
    values.axis('off')
    values.text(.5, 1.08, 'CI includes zero', transform=values.transAxes, ha='center', color='#465667', weight='bold')
    for row, count in enumerate(pooled.inconclusive):
        values.text(.5, row, f'{count} / {pooled.iloc[row].sum()}', ha='center', va='center', color='#465667')
    save(figure, 'bootstrap_joint_outcomes.pdf')
    return {key: int(value) for key, value in totals.items()}


def trajectories(source=None):
    if source is None:
        source = read(ROOT / 'experiments/H1/anchor_comparison.csv')
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.35), sharex=True, layout='constrained')
    group_keys = [(method, condition) for condition in ('dawn_sand', 'coco_fog_s5') for method in METHODS]
    for axis, (method, condition) in zip(axes.flat, group_keys):
        subset = source.loc[source.method.eq(method) & source.condition.eq(condition)].sort_values('packet')
        check(len(subset)==2 and len(subset.flow.unique())==1, f'Expected two representative anchors for {method} {condition}')
        style(axis, 'y')
        axis.axhline(0, color='#777D85', linestyle='--', linewidth=.85)
        for row, color, marker in zip(subset.itertuples(), ('#276B94', '#AC4E30'), ('o', 's')):
            outcomes = [getattr(row, f'h{h}_utility_pp') for h in HORIZONS]
            check(np.isfinite(outcomes).all(), 'Missing replay horizon utility')
            axis.plot(HORIZONS, outcomes, marker=marker, color=color, linewidth=1.35, markersize=4.2, label=f'Packet {row.packet}')
        axis.set(title=f'{CONDITIONS[condition]} · {METHODS[method]}', xlim=(-.65, 20.6), xticks=HORIZONS)
        axis.yaxis.set_major_locator(MaxNLocator(5))
        axis.legend(loc='best', frameon=False, fontsize=7.5)
    figure.supxlabel('Replay horizon (native packets after the anchor)', fontsize=9)
    figure.supylabel('Update − Skip AP50:95 (percentage points)', fontsize=9)
    save(figure, 'representative_replay_trajectories.pdf')
    return dict(anchors=len(source), flows=source.flow.nunique(), horizons=list(HORIZONS),
                sign_reversals=int(source.first_strict_sign_reversal_horizon.notna().sum()))


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9.5, 'pdf.fonttype': 42})
    AUDIT.mkdir(parents=True, exist_ok=True)
    streams = read(TABLES / 's1_verified_stream_means.csv')
    events = load_events(streams)
    event_distribution(events)
    stream_utility(streams)
    report = dict(candidate_events=len(events), streams=events.flow.nunique(),
                  event_status=events.status.value_counts().to_dict(),
                  historical_status=events.loc[events.cohort.eq('Historical'),'status'].value_counts().to_dict(),
                  utility_misses=utility_misses(events), monitor=monitor(events),
                  bootstrap=bootstrap_support(), replay=trajectories())
    (AUDIT / 'figure_data_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
