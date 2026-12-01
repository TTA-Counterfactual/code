"""All42-only conditional seed statistics; no event-IID inference or threshold fitting."""
import csv
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from integrate_formal50_completed import CONDITIONS, SEEDS

R = Path(__file__).resolve().parents[1]
B = R / 'results/formal50_integration'
O = R / 'results/formal50_statistics'


def write_csv(name, rows):
    keys = sorted(set().union(*(r.keys() for r in rows)))
    temp = O / (name + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})
    temp.replace(O / name)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def seed_interval(values):
    """Exact enumeration of resampled observed seeds; coarse conditional diagnostic."""
    if len(values) != 3:
        return dict(mean=mean(values), seed_bootstrap95_low=None, seed_bootstrap95_high=None)
    estimates = [np.mean([values[i] for i in indexes])
                 for indexes in itertools.product(range(3), repeat=3)]
    lo, hi = np.quantile(estimates, [.025, .975])
    # Student-t df2 quantile follows the closed-form df2 CDF; assumption is explicit.
    tcrit = math.sqrt(2*.95**2/(1-.95**2))
    half = tcrit*float(np.std(values, ddof=1))/math.sqrt(3)
    return dict(mean=mean(values), seed_bootstrap95_low=float(lo), seed_bootstrap95_high=float(hi),
                gaussian_seed_t95_low=mean(values)-half, gaussian_seed_t95_high=mean(values)+half)


def sign_flip_p(values):
    observed = abs(np.mean(values))
    null = [abs(np.mean(np.array(values) * signs))
            for signs in itertools.product([-1, 1], repeat=len(values))]
    return sum(v >= observed - 1e-12 for v in null) / len(null)


def rank(values):
    values = np.asarray(values)
    order = np.argsort(values, kind='stable')
    ranked = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranked


def spearman(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def classification_scores(labels, scores):
    labels, scores = np.array(labels, dtype=bool), np.array(scores)
    positive, negative = scores[labels], scores[~labels]
    if not len(positive) or not len(negative):
        return dict(AUROC=None, AUPRC_average_precision=None, harmful_prevalence=mean(labels.tolist()))
    comparisons = positive[:, None] - negative[None, :]
    auc = float(np.mean((comparisons > 0) + .5 * (comparisons == 0)))
    ap, prior_recall = 0., 0.
    for threshold in sorted(set(scores), reverse=True):
        selected = scores >= threshold
        tp = int(np.sum(labels & selected))
        recall, precision = tp / len(positive), tp / int(np.sum(selected))
        ap += (recall - prior_recall) * precision
        prior_recall = recall
    return dict(AUROC=auc, AUPRC_average_precision=ap, harmful_prevalence=float(np.mean(labels)))


def main():
    status = json.loads((B / 'INTEGRATION_STATUS.json').read_text())
    assert status['completed_flows'] == 42 and status['candidate_events'] == 2100
    rows = list(csv.DictReader((B / 'candidate_events.csv').open()))
    expected = {f'{m}_{c}_seed{s}' for c in CONDITIONS for m in ['stfar', 'amrod'] for s in SEEDS}
    assert {r['flow'] for r in rows} == expected
    for r in rows:
        r['seed'] = int(r['seed']); r['stratum'] = int(r['stratum'])
        r['valid'] = r['valid'] == 'True'
        if r['valid']:
            for k in ['U_AP95_pp', 'U_AP50_pp', 'delta_FP', 'delta_FN', 'delta_TP']:
                r[k] = float(r[k]); assert math.isfinite(r[k])
            for k in ['branch_metrics', 'fates', 'tide_count_changes']:
                r[k] = json.loads(r[k])
    streams, stage_rows, signals, monitors = [], [], [], []
    for flow in sorted(expected):
        allrows = [r for r in rows if r['flow'] == flow]
        assert len(allrows) == 50 and all(sum(r['stratum'] == s for r in allrows) == 10 for s in range(1, 6))
        valid = [r for r in allrows if r['valid']]
        r0 = allrows[0]
        result = dict(flow=flow, condition=r0['condition'], method=r0['method'], seed=r0['seed'],
                      candidates=50, valid=len(valid), undefined=50-len(valid),
                      mean_U_AP95_pp=mean([r['U_AP95_pp'] for r in valid]),
                      mean_U_AP50_pp=mean([r['U_AP50_pp'] for r in valid]))
        for sign in ['beneficial', 'harmful', 'uncertain']:
            count = sum(r['robust_sign'] == sign for r in valid)
            result[sign] = count
            result[sign + '_fraction_of_valid'] = count/len(valid) if valid else None
        beneficial = [r for r in valid if r['robust_sign'] == 'beneficial']
        result['beneficial_with_more_FP'] = sum(r['delta_FP'] > 0 for r in beneficial)
        result['beneficial_with_more_FN'] = sum(r['delta_FN'] > 0 for r in beneficial)
        result['beneficial_with_newly_missed_object'] = sum(r['fates']['newly_missed'] > 0 for r in beneficial)
        for key in ['TP', 'FP', 'FN']:
            result['mean_delta_' + key] = mean([r['delta_' + key] for r in valid])
            result['mean_delta_' + key + '_per100_annotated_GT'] = mean([
                100*r['delta_' + key]/(r['branch_metrics']['skip']['TP']+r['branch_metrics']['skip']['FN'])
                for r in valid if r['branch_metrics']['skip']['TP']+r['branch_metrics']['skip']['FN']])
        for key in ['Cls', 'Loc', 'Both', 'Dupe', 'Bkg', 'Miss']:
            result['mean_delta_TIDE_' + key] = mean([r['tide_count_changes'].get(key, 0) for r in valid])
        result['mean_recovered_objects'] = mean([r['fates']['recovered'] for r in valid])
        result['mean_newly_missed_objects'] = mean([r['fates']['newly_missed'] for r in valid])
        for key in ['delta_FP', 'delta_FN', 'delta_TP']:
            result['Spearman_U_vs_' + key] = spearman([r['U_AP95_pp'] for r in valid], [r[key] for r in valid])
        streams.append(result)
        for stage in range(1, 6):
            selected = [r for r in valid if r['stratum'] == stage]
            stage_rows.append(dict(flow=flow, condition=r0['condition'], method=r0['method'], seed=r0['seed'],
                                   stratum=stage, candidates=10, valid=len(selected),
                                   mean_U_AP95_pp=mean([r['U_AP95_pp'] for r in selected])))
        if r0['method'] == 'amrod':
            for sign in ['beneficial', 'harmful', 'uncertain']:
                selected = [r for r in valid if r['robust_sign'] == sign]
                rejected = sum(r['normal_monitor_skip'] == 'True' for r in selected)
                monitors.append(dict(flow=flow, condition=r0['condition'], seed=r0['seed'], utility_class=sign,
                                     candidates=len(selected), rejected=rejected, allowed=len(selected)-rejected,
                                     rejection_rate=rejected/len(selected) if selected else None))
        for field, risk_direction, timing in [
            ('native_student_parameter_update_L2', 1, 'Post-update diagnostic; not a prospective predictor'),
            ('native_student_relative_parameter_update_L2', 1, 'Post-update diagnostic; method-specific'),
            ('native_score_em_before', -1, 'Pre-event native monitor state'),
            ('native_score_em_after', -1, 'Post-native-event state; diagnostic only'),
            ('native_mean_output_confidence', -1, 'Native-event output; diagnostic only')]:
            selected = [r for r in valid if r.get(field) not in ['', None]]
            selected = [r for r in selected if math.isfinite(float(r[field]))]
            if not selected: continue
            resolved = [r for r in selected if r['robust_sign'] in ['beneficial', 'harmful']]
            metrics = classification_scores([r['robust_sign'] == 'harmful' for r in resolved],
                                            [risk_direction*float(r[field]) for r in resolved]) if resolved else {}
            signals.append(dict(flow=flow, condition=r0['condition'], method=r0['method'], seed=r0['seed'],
                                signal=field, available_valid=len(selected), available_resolved=len(resolved),
                                Spearman_signal_vs_U=spearman([float(r[field]) for r in selected],
                                                              [r['U_AP95_pp'] for r in selected]),
                                risk_direction=risk_direction, timing=timing, **metrics))
    summaries, paired, stage_summaries, signal_summaries = [], [], [], []
    for condition in CONDITIONS:
        for method in ['stfar', 'amrod']:
            group = [s for s in streams if s['condition'] == condition and s['method'] == method]
            assert len(group) == 3
            for metric in ['mean_U_AP95_pp', 'mean_U_AP50_pp', 'harmful_fraction_of_valid', 'beneficial_fraction_of_valid']:
                values = [g[metric] for g in group if g[metric] is not None]
                summaries.append(dict(condition=condition, method=method, metric=metric, seeds=len(values),
                                      seed_values=values, **seed_interval(values),
                                      exact_sign_flip_p=sign_flip_p(values) if metric.startswith('mean_U_') and len(values) == 3 else None))
            for stage in range(1, 6):
                values = [s['mean_U_AP95_pp'] for s in stage_rows if s['condition'] == condition and
                          s['method'] == method and s['stratum'] == stage and s['mean_U_AP95_pp'] is not None]
                stage_summaries.append(dict(condition=condition, method=method, stratum=stage,
                                            seeds=len(values), **seed_interval(values)))
            fields = sorted({s['signal'] for s in signals if s['condition'] == condition and s['method'] == method})
            for field in fields:
                for metric in ['Spearman_signal_vs_U', 'AUROC', 'AUPRC_average_precision']:
                    values = [s[metric] for s in signals if s['condition'] == condition and s['method'] == method and
                              s['signal'] == field and s.get(metric) is not None]
                    signal_summaries.append(dict(condition=condition, method=method, signal=field, metric=metric,
                                                 seeds=len(values), **seed_interval(values)))
        diffs = []
        for seed in SEEDS:
            lookup = {s['method']: s for s in streams if s['condition'] == condition and s['seed'] == seed}
            if all(lookup[m]['mean_U_AP95_pp'] is not None for m in ['stfar', 'amrod']):
                diffs.append(lookup['amrod']['mean_U_AP95_pp'] - lookup['stfar']['mean_U_AP95_pp'])
        paired.append(dict(condition=condition, contrast='AMROD-minus-STFAR native-stream mean utility; observational',
                           seeds=len(diffs), seed_differences_pp=diffs, **seed_interval(diffs),
                           exact_sign_flip_p=sign_flip_p(diffs) if len(diffs) == 3 else None))
    tests = [s for s in summaries+paired if s.get('exact_sign_flip_p') is not None]
    ordered = sorted(tests, key=lambda s: s['exact_sign_flip_p'])
    previous = 0.
    for i, test in enumerate(ordered):
        previous = max(previous, min(1., (len(ordered)-i)*test['exact_sign_flip_p']))
        test['Holm_adjusted_p_all_reported_AP_mean_tests'] = previous
    O.mkdir(parents=True, exist_ok=True)
    for name, data in [('stream_statistics.csv', streams), ('condition_seed_statistics.csv', summaries),
                       ('paired_native_utility_contrasts.csv', paired), ('stream_progress_statistics.csv', stage_rows),
                       ('condition_progress_statistics.csv', stage_summaries), ('monitor_decisions_by_stream.csv', monitors),
                       ('reliability_by_stream.csv', signals), ('reliability_seed_summaries.csv', signal_summaries)]:
        write_csv(name, data)
    receipt = dict(status='all42_conditional_seed_statistics_complete',
                   updated=datetime.datetime.now(datetime.timezone.utc).isoformat(), flows=42, candidates=2100,
                   integration_sha256=hashlib.sha256((B/'INTEGRATION_STATUS.json').read_bytes()).hexdigest(),
                   statistics_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   qualifications=[
                       'Primary mean utility includes every defined candidate, including numerically uncertain effects; no sign-based exclusion.',
                       'Intervals enumerate27 resamples of3 observed stream seeds, conditional on fixed shared data and Probe. Coarse percentile diagnostics, not calibrated population or domain confidence intervals.',
                       'Additional df2 Student-t intervals assume independent Gaussian seed-level summaries conditional on the fixed data/Probe. Normality cannot be assessed with n3; unbounded intervals for bounded rate/association metrics are assumption diagnostics, not calibrated binomial intervals.',
                       'Analysis specification was written during ongoing execution after partial descriptive results; it is not an external preregistration. All7 conditions and all3 seeds are retained, not selected for significance.',
                       'Sign-flip tests assume symmetric/exchangeable seed-level null effects; n3 two-sided resolution is limited (minimum attainable p0.25). Holm family includes all reported AP-mean tests. No event-IID inference.',
                       'No pooled cross-condition significance test: synthetic conditions share images/Probe and datasets differ in source models and native exposure budgets.',
                       'Signal associations/AUROC/AP are post-hoc diagnostics, no threshold fitting, no held-out predictive validation, no causal reliability claim. Harmful classification excludes uncertain/undefined events and reports coverage.',
                       'Larger parameter changes and lower native confidence/monitor score are fixed diagnostic risk directions; score-after and output signals are not pre-update predictors.',
                       'FP/background are unmatched to provided annotations; partial annotation limits true-background claims. TIDE Miss differs from standard FN. No per-object numerical IoU error bound is available.',
                       'STFAR empty-GT precision/recall log fields are not pseudo-label quality. Missing entropy/pseudo-label/teacher signals are not fabricated.',
                       'This success is derived statistics only; model/protocol audit, endpoint integration, figures and manuscript remain separate deliverables.'])
    temporary = O/'STATISTICS_SUCCESS.json.tmp'
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    temporary.replace(O/'STATISTICS_SUCCESS.json')
    print(json.dumps(dict(flows=42, events=2100, seed_tests=len(tests), reliability_rows=len(signals))))


if __name__ == '__main__':
    main()
