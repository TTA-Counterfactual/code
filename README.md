# TTA-Counterfactual-Analysis

Reproduction materials for **When Test-Time Updates Help or Hurt Object Detection: An Empirical Counterfactual Analysis**, by Shiyu Wang and Dae-Ki Kang.

This study measures the immediate utility of individual test-time adaptation (TTA) updates for object detection. At prespecified events in a native STFAR or AMROD adaptation stream, the harness restores the same pre-event state and input packet for three branches: **Update**, **Skip**, and **RepeatUpdate**. It scores each feasible branch on a disjoint, labeled probe. Utility is paired Update minus Skip AP; the two Update evaluations characterize numerical repeatability. The main stream follows its native trajectory. The continuation and Oracle experiments answer separate questions about short-horizon replay and a label-informed policy.

## Reproduce the analyses on CPU

Python **3.10.21** was used for the release check. In a Python 3.10 virtual environment, from the repository root:

```sh
python -m pip install -r requirements-analysis.txt
python -m pip check
python scripts/reproduce_results.py --tables-only --output outputs/smoke
python scripts/reproduce_results.py --output outputs/paper
```

The full command validates the event roster and endpoint pairs, recomputes the stream inference and selected diagnostics, and creates nine figure PDFs and their supporting tables. `outputs/paper/tables` contains CSV and LaTeX table rows, and `outputs/paper/figure_summary.json` records the plotted sample counts. Analyses that require image-level predictions, labels, or saved model state use archived numerical results in this CPU route. No external data, weights, or CUDA are needed.

## Experiments and scope

| Experiment | Released evidence and scope |
| --- | --- |
| Original counterfactual cohort | 3 seeds (20261009–20261011), 42 streams, 2,100 candidates. The original event-level diagnostics use this cohort. |
| Six-seed extension | Adds seeds 20261012–20261014 for both methods. In total, 84 streams and 4,200 candidates across seven conditions. Each stream contributes 50 prespecified events. |
| Original endpoint benchmark | Single-seed descriptive results for the original five-dataset Table 2, including its full corruption coverage. |
| Representative endpoint stability | 3 seeds and 42 method–condition–seed combinations across the seven conditions. Source AP, final Student AP, paired differences, sample SDs and intervals are available for the protocol-defined endpoints. |
| Paired image Bootstrap | 1,000 draws per event over the 2,073 defined events in the original cohort. All seven conditions are covered. |
| Supplemental analyses | DAWN probe-size sensitivity, RepeatUpdate diagnostics, target-level changes, and AMROD Monitor classification. Native continuation covers eight representative anchors at 0, 1, 5, 10, and 20 packets. Oracle covers two seeds for AMROD DAWN Sand. |

The seven conditions are COCO-C Fog S5, COCO-C Gaussian Noise S5, PASCAL-C Fog S5, PASCAL-C Gaussian Noise S5, Clipart, ExDark, and DAWN Sand. `configs/stream_matrix.csv` gives the full run roster. `protocol.json` records seeds and analysis settings. `configs/partitions.json` gives every ordered split fingerprint and the exact one-based packet positions for the two methods in each condition. See [reproducibility notes](docs/REPRODUCIBILITY.md) for observational units, numerical differences, and archived values.

## Re-run the native experiments

Use separate STFAR and AMROD environments. The recorded native setup uses Python 3.8.20, PyTorch 1.13.1 with CUDA 11.7, torchvision 0.14.1, and a single RTX 4090 with serial execution. The CPU workflows use the separate environment above.

1. Acquire the evaluation datasets, source checkpoints, and upstream code from the publishers. [Data, models, and environment setup](docs/DATA_AND_MODELS.md) gives the official sources, directory layout, preprocessing, and version information.
2. Stage the authored adapters in a writable local study directory. [Native run commands](docs/NATIVE_RUNS.md) covers the historical and added counterfactuals, original and representative endpoints, paired Bootstrap, probe sensitivity, replay, Oracle, and diagnostics.
3. Inspect the run matrices and verify inputs before execution:

```sh
python scripts/stage_study.py --study-root inputs/study
python scripts/run_matrix.py --study-root inputs/study --cohort all
python scripts/run_representative_endpoints.py --study-root inputs/study
```

The two matrix commands above are dry runs. Exact native reproduction retains the original checksum and full-state checks. Some archived study inputs, prediction files, and checkpoint or parity receipts are external prerequisites. A fresh checkout with only the public downloads will not pass every provenance check. The native run guide identifies these cases and the CPU workflow reproduces the corresponding released summaries.

## Paper outputs

| Paper output | Generator or reference input |
| --- | --- |
| Figure 1, single-seed endpoints | `scripts/plot_endpoint_ap50.py` |
| Figures 2–3, six-seed event status and per-stream utility | `scripts/plot_revision_core_figures.py` and `scripts/summarize_s1_streams.py` |
| Figure 4, DAWN sensitivity | `scripts/plot_dawn_sensitivity.py` and `scripts/summarize_dawn_sensitivity.py` |
| Figures 5–6, missed detections and AMROD Monitor | `scripts/plot_revision_core_figures.py` and `scripts/analyze_historical_events.py` |
| Figure A1, Oracle decision probes | `scripts/plot_oracle_decision_probe.py` |
| Figure A2, paired Bootstrap adjudication | `scripts/plot_revision_core_figures.py` and `scripts/summarize_probe_bootstrap_conditions.py` |
| Figure A3, replay trajectories | `scripts/plot_revision_core_figures.py` and `scripts/audit_h1_horizons.py` |
| Table 1 and original Table 2 | `data/reference/historical/dataset_layout.csv` and `data/reference/endpoints/native_performance_full_precision.csv` |
| Tables 3–4, historical event and Monitor counts | `scripts/reproduce_results.py` |
| Three-seed endpoints and paired stream tests | `scripts/plan_s2_representative.py`, `scripts/reproduce_results.py` and `scripts/summarize_s1_streams.py` |
| Utility thresholds, target-level summaries and Monitor diagnostics | `scripts/analyze_historical_events.py` and `scripts/render_*_table.py` |
| Supplemental Bootstrap, larger-probe, replay and Oracle tables | `scripts/reproduce_results.py`, `scripts/summarize_probe_bootstrap_conditions.py`, `scripts/audit_h1_horizons.py` and the Oracle summaries in `data/reference/oracle/` |

The aggregate Table 2 and Oracle endpoint receipts are inputs to the CPU build. Native recomputation requires the external assets listed in the run guide.

## Repository layout

- `configs/` — seed matrix, ordered partition fingerprints, corruption settings, and study protocol snapshots.
- `data/reference/` — lightweight numerical results, event utilities and counts, endpoints, Bootstrap scores, and replay and Oracle summaries.
- `runners/` — native adapters with isolated branch and checkpoint handling.
- `runtime/` — authored preparation, historical run, and scoring scripts staged alongside externally obtained native code.
- `scripts/` — experiment entry points, analysis, and paper output generation.

## Third-party code and citation

STFAR and AMROD are obtained separately from their authors. For project provenance, third-party licenses, and dataset terms, see [third-party notices](THIRD_PARTY_NOTICES.md). A license for the study-authored material is pending author approval.

```bibtex
@unpublished{wang_kang_tta_counterfactual,
  author = {Wang, Shiyu and Kang, Dae-Ki},
  title = {When Test-Time Updates Help or Hurt Object Detection: An Empirical Counterfactual Analysis},
  note = {Unpublished manuscript}
}
```
