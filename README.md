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

The numbering below follows the revised manuscript. Run `python scripts/reproduce_results.py --output outputs/paper` to generate the files listed below. Paths are relative to `outputs/paper/` unless otherwise stated.

| Paper output | Generated file or reference input |
| --- | --- |
| Figure 1 — Single-seed endpoint AP50 changes | `figures/final_ap50_paired.pdf` |
| Figure 2 — Six-seed event outcomes | `figures/event_outcomes_six_seeds.pdf` |
| Figure 3 — Per-stream immediate utility | `figures/stream_utility_six_seeds.pdf` |
| Figure 4 — DAWN Sand probe sensitivity | `figures/dawn_probe_sensitivity.pdf` |
| Figure 5 — Joint bootstrap and repeatability classification | `figures/bootstrap_joint_outcomes.pdf` |
| Figure 6 — Utility and missed objects | `figures/utility_vs_missed_six_seeds.pdf` |
| Figure 7 — AMROD monitor diagnostics | `figures/amrod_monitor_six_seeds.pdf` |
| Figure 8 — Representative replay trajectories | `figures/representative_replay_trajectories.pdf` |
| Figure A1 — Oracle decision probes | `figures/oracle_decision_probe.pdf` |
| Table 1 — Dataset and probe partitions | `tables/table1_dataset_layout.csv`; repository input `configs/partitions.json` |
| Table 2 — Single-seed endpoint results | `tables/table2_single_seed_endpoints.csv` |
| Table 3 — Three-seed endpoint stability | `tables/s2_representative_endpoint_summary.csv`, `tables/s2_representative_rows.tex` |
| Table 4 — Six-seed Update–Skip outcomes | `tables/table4_six_seed_event_counts.csv` |
| Table 5 — Six-seed AMROD monitor decisions | `tables/table5_six_seed_monitor_counts.csv` |
| Tables A1–A2 — Six-seed stream inference and Holm-adjusted tests | `tables/s1_incremental_stream_summary.csv`, `tables/s1_paired_native_utility_contrasts.csv`, `tables/s1_holm_family.csv` |
| Table A3 — Historical paired-image bootstrap | `tables/probe_bootstrap_support_by_condition.csv`, `tables/probe_bootstrap_support.tex` |
| Table A4 — Historical utility–miss associations | `historical/utility_relationships_by_condition.csv`, `tables/utility_misses_relationships.tex` |
| Table A5 — Historical utility magnitude thresholds | `historical/utility_thresholds.csv`, `tables/utility_threshold_counts.tex` |
| Table A6 — Historical monitor diagnostics | `historical/monitor_diagnostics.csv`, `tables/monitor_condition_diagnostics.tex` |
| Table A7 — DAWN larger-probe check | `tables/dawn_probe_size_sensitivity.csv`, `tables/dawn_larger_probe_rows.tex` |
| Table A8 — Archived and replay utility | `tables/anchor_comparison.csv`, `tables/h1_replay_rows.tex` |
| Table A9 — Oracle endpoint comparisons | `tables/oracle_endpoint_table.csv`, `tables/oracle_two_seed_summary.json` |

The legacy outputs `tables/table3_original_event_counts.csv` and `tables/table4_original_monitor_counts.csv` retain the historical three-seed results for comparison; their filenames do not refer to the revised manuscript's table numbers. The generated LaTeX fragments are intermediate table rows or tables; manuscript-specific formatting and revision markup may differ from the final manuscript.

The aggregate Table 2 and Oracle endpoint receipts are inputs to the CPU build. Native recomputation requires the external assets listed in the run guide.

## Repository layout

- `configs/` — seed matrix, ordered partition fingerprints, corruption settings, and study protocol snapshots.
- `data/reference/` — lightweight numerical results, event utilities and counts, endpoints, Bootstrap scores, and replay and Oracle summaries.
- `runners/` — native adapters with isolated branch and checkpoint handling.
- `runtime/` — authored preparation, historical run, and scoring scripts staged alongside externally obtained native code.
- `scripts/` — experiment entry points, analysis, and paper output generation.

## Third-party code and citation

STFAR and AMROD are obtained separately from their authors. For project provenance, third-party licenses, and dataset terms, see third-party notices.

```bibtex
@article{wang_kang_tta_counterfactual,
  author = {Wang, Shiyu and Kang, Dae-Ki},
  title = {When Test-Time Updates Help or Hurt Object Detection: An Empirical Counterfactual Analysis},
  journal = {Applied Sciences},
  year = {2026},
  note = {Accepted for publication}
}
```

## License

Unless otherwise stated, the original study-authored code and materials in this repository are released under the MIT License. See the [LICENSE](LICENSE) file for details.

Third-party code, datasets, pretrained models, and other external materials remain subject to their respective licenses and terms.
