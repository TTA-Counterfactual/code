"""Audit submission events and summarize utility, monitor and detection trade-offs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (None, None)
    mean = values.mean()
    half_width = stats.t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean - half_width, mean + half_width


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator != 0)


def metrics(counts):
    tp, fp, tn, fn = np.moveaxis(counts, -1, 0)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return dict(precision=precision, recall=recall, specificity=specificity,
                f1=ratio(2 * tp, 2 * tp + fp + fn), balanced_accuracy=(recall + specificity) / 2,
                beneficial_reject=ratio(fn, fn + tn), odds_ratio=ratio(tp * tn, fp * fn))


def count_matrix(group, positive, negative):
    allow = group.normal_monitor_skip.eq(False)
    reject = group.normal_monitor_skip.eq(True)
    return np.array([(allow & positive).sum(), (allow & negative).sum(),
                     (reject & negative).sum(), (reject & positive).sum()])


def monitor(frame, output):
    amrod = frame.loc[frame.method.eq('amrod')].copy()
    assert amrod.normal_monitor_skip.isin([True, False]).all()
    by_stream = []
    summaries = []
    rng = np.random.default_rng(20261127)
    for policy in ('definite_only', 'uncertain_as_nonbeneficial', 'uncertain_by_raw_sign'):
        for flow, group in amrod.groupby('flow'):
            positive = group.robust_sign.eq('beneficial')
            negative = group.robust_sign.eq('harmful')
            if policy == 'uncertain_as_nonbeneficial':
                negative |= group.uncertain
            if policy == 'uncertain_by_raw_sign':
                positive |= group.uncertain & group.U_AP95_pp.gt(0)
                negative |= group.uncertain & group.U_AP95_pp.le(0)
            counts = count_matrix(group, positive, negative)
            by_stream.append(dict(policy=policy, flow=flow, condition=group.condition.iloc[0], seed=group.seed.iloc[0],
                                  tp=counts[0], fp=counts[1], tn=counts[2], fn=counts[3],
                                  uncertain=int(group.uncertain.sum()), undefined=int((~group.valid).sum()), **metrics(counts)))
        per_flow = pd.DataFrame(by_stream).query('policy == @policy')
        for label, batch in [('all_conditions', per_flow), *per_flow.groupby('condition')]:
            sets = [g[['tp', 'fp', 'tn', 'fn']].to_numpy() for _, g in batch.groupby('condition')]
            counts = np.concatenate(sets).sum(axis=0)
            draws = np.zeros((10000, 4), dtype=int)
            for stratum in sets:
                draws += stratum[rng.integers(0, len(stratum), (len(draws), len(stratum)))].sum(axis=1)
            tp, fp, tn, fn = counts
            row = dict(policy=policy, condition=label, streams=len(batch), tp=tp, fp=fp, tn=tn, fn=fn,
                       uncertain=int(batch.uncertain.sum()), undefined=int(batch.undefined.sum()),
                       fisher_iid_descriptive_p=stats.fisher_exact([[tp, fp], [fn, tn]]).pvalue,
                       **metrics(counts))
            for column, samples in metrics(draws).items():
                defined = samples[np.isfinite(samples)]
                lower, upper = np.quantile(defined, [.025, .975]) if len(defined) else (np.nan, np.nan)
                row.update({f'{column}_lo': lower, f'{column}_hi': upper, f'{column}_bootstrap_defined': len(defined)})
            summaries.append(row)
    pd.DataFrame(by_stream).to_csv(output / 'monitor_by_flow.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'monitor_diagnostics.csv', index=False)


def relationship(group):
    x, y = group.U_AP95_pp, group.delta_FN
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return dict(n=len(x), spearman=np.nan, pearson=np.nan, slope_fn_per_pp=np.nan)
    return dict(n=len(x), spearman=stats.spearmanr(x, y).statistic, pearson=stats.pearsonr(x, y).statistic,
                slope_fn_per_pp=stats.linregress(x, y).slope)


def analyze(frame, reference, output):
    keys = ['method', 'condition']
    assert len(frame) == 2100 and frame.groupby('flow').size().eq(50).all() and frame.flow.nunique() == 42
    assert not frame.duplicated(['flow', 'candidate']).any()
    core = frame.loc[frame.valid].copy()
    assert len(core) == 2073 and core.groupby(keys).flow.nunique().eq(3).all()
    branch = core.branch_metrics.map(json.loads)
    updated = branch.map(lambda value: value['update']['AP95_pp'])
    skipped = branch.map(lambda value: value['skip']['AP95_pp'])
    repeated = branch.map(lambda value: value['repeat_update']['AP95_pp'])
    np.testing.assert_allclose(updated - skipped, core.U_AP95_pp, rtol=0, atol=1e-12)
    np.testing.assert_allclose((updated - repeated).abs(), core.repeat_discrepancy_AP95_pp, rtol=0, atol=1e-12)
    uncertain = (updated - skipped).abs().le((updated - repeated).abs() + 1e-12) | (np.sign(updated - skipped) * np.sign(repeated - skipped)).lt(0)
    np.testing.assert_array_equal(uncertain, core.uncertain)
    flow_rows, summary, thresholds, objects = [], [], [], []
    for flow, group in core.groupby('flow'):
        flow_rows.append(dict(flow=flow, method=group.method.iloc[0], condition=group.condition.iloc[0], seed=group.seed.iloc[0],
                              mean_utility=group.U_AP95_pp.mean(), **relationship(group.dropna(subset=['delta_FN']))))
    by_flow = pd.DataFrame(flow_rows)
    check = by_flow.merge(reference[['flow', 'Spearman_U_vs_delta_FN']], on='flow', validate='one_to_one')
    assert len(check) == 42
    np.testing.assert_allclose(check.spearman, check.Spearman_U_vs_delta_FN, atol=1e-12)
    by_flow.to_csv(output / 'relationships_by_flow.csv', index=False)
    for (method, condition), group in core.groupby(keys):
        key = dict(method=method, condition=condition)
        streams = by_flow.loc[by_flow.method.eq(method) & by_flow.condition.eq(condition)]
        u = group.U_AP95_pp
        d = group.repeat_discrepancy_AP95_pp
        row = dict(**key, **relationship(group.dropna(subset=['delta_FN'])),
                   n_streams=len(streams), n_uncertain=int(group.uncertain.sum()),
                   utility_p05=u.quantile(.05), utility_median=u.median(), utility_p95=u.quantile(.95),
                   absolute_utility_median=u.abs().median(), repeat_median=d.median(), repeat_p95=d.quantile(.95))
        for value in ('mean_utility', 'spearman', 'pearson', 'slope_fn_per_pp'):
            lower, upper = interval(streams[value])
            row.update({f'flow_mean_{value}': streams[value].mean(), f'flow_mean_{value}_lo': lower, f'flow_mean_{value}_hi': upper})
        summary.append(row)
        for threshold in (0, .001, .005, .01, .025, .05, .1):
            for repeat_control in (False, True):
                keep = u.abs().gt(threshold)
                if repeat_control:
                    keep &= ~group.uncertain
                thresholds.append(dict(**key, threshold_pp=threshold, repeat_control=repeat_control,
                                       positive=int((keep & u.gt(0)).sum()), negative=int((keep & u.lt(0)).sum()),
                                       unresolved=int((~keep).sum())))
        for sign, subset in group.groupby('robust_sign'):
            fates = pd.DataFrame(subset.fates.map(json.loads).tolist())
            errors = pd.DataFrame(subset.tide_count_changes.map(json.loads).tolist())
            objects.append(dict(**key, sign=sign, events=len(subset),
                                any_newly_missed=int(fates.newly_missed.gt(0).sum()),
                                mean_newly_missed=fates.newly_missed.mean(), mean_recovered=fates.recovered.mean(),
                                mean_delta_FP=subset.delta_FP.mean(), mean_delta_FN=subset.delta_FN.mean(),
                                mean_delta_IoU=subset.mean_IoU_delta_shared.mean(),
                                **{f'mean_delta_{name}': val for name, val in errors.mean().items()}))
    pd.DataFrame(summary).to_csv(output / 'utility_relationships_by_condition.csv', index=False)
    pd.DataFrame(thresholds).to_csv(output / 'utility_thresholds.csv', index=False)
    pd.DataFrame(objects).to_csv(output / 'object_tradeoffs.csv', index=False)
    frame.groupby(['method', 'robust_sign'], dropna=False).size().rename('events').to_csv(output / 'event_count_audit.csv')
    monitor(frame, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    read = lambda path: pd.read_csv(args.evidence / 'data' / path, float_precision='round_trip')
    analyze(read('counterfactual/candidate_events.csv'), read('reference_statistics/stream_statistics.csv'), args.output)
