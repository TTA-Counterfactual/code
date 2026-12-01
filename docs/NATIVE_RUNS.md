# Native reproduction commands

Run the CPU workflow in the [README](../README.md) first. This guide assumes the [native study tree](DATA_AND_MODELS.md) has been staged, the official source assets have been acquired, and the exact-run input checks listed in `native-inputs.json` can be satisfied. In particular, retain the original state validation, source parity, and archived reference artifacts wherever an entry point checks them. The official downloads alone do not supply those artifacts. Use a dedicated writable study tree for outputs.

The examples use PowerShell and Conda on the recorded Windows platform. From the release root, with the CPU environment active, bind the two native executables, then use the corresponding executable in each command:

```powershell
$Study = (Resolve-Path inputs/study).Path
$Stfar = conda run -n stfar_env python -c "import sys; print(sys.executable)"
$Amrod = conda run -n amrod_env python -c "import sys; print(sys.executable)"
$env:TTA_STUDY_ROOT = $Study
$env:PYTHONDONTWRITEBYTECODE = '1'
```

## Counterfactual streams

```powershell
python scripts/stage_study.py --study-root $Study --verify-manifests
python scripts/run_matrix.py --study-root $Study --cohort all --stfar-python $Stfar --amrod-python $Amrod
python scripts/run_matrix.py --study-root $Study --cohort added --stfar-python $Stfar --amrod-python $Amrod --preflight --method amrod --condition dawn_sand
python scripts/run_matrix.py --study-root $Study --cohort all --stfar-python $Stfar --amrod-python $Amrod --output outputs/native --execute
```

The second command lists 84 planned streams. `--cohort historical` and `--cohort added` run the cohorts independently. The `--method` and `--condition` selectors can constrain a run. The executor is serial. The historical code writes under the external study tree and the added cohort under the selected output root. See [known native differences](REPRODUCIBILITY.md) for four historical runs whose exact archived script bytes are unavailable.

The added-cohort adapters restore RNG and branch state before paired inference. AMROD supports validated resume from its committed cursor. STFAR validates branch restoration within each stream, and the checked launcher requires a fresh output directory for a formal run. Retain per-run outputs separately across restarts. Study-owned functions for serialization and restore are in `scripts/s1_checkpoint.py`, `scripts/stfar_s1_checkpoint.py`, `runtime/scripts/amrod_full_state.py`, and `runtime/scripts/validate_stfar_runner_state.py`. Saved native checkpoints and their unpickling require a trusted local source.

## Single-seed endpoints (original Table 2)

Use seed 20261009, the original full evaluation sets, and each method's own Source and final Student. The complete numerical reference is in `data/reference/endpoints/native_performance_full_precision.csv`, with the 1, 3 and 5 severity grid in `native_corruption_all_cells.csv`. The commands below select Fog as an example. Repeat the synthetic blocks for each corruption listed in `configs/corruptions/` and each of severities 1, 3 and 5.

```powershell
$Corruption = 'fog'
$Severity = 5
$Suffix = if ($Severity -eq 5) { '' } else { "_s$Severity" }
$env:PYTHONPATH = "$Study/STFAR/thirdparty/mmdetection;$Study/STFAR;$Study/scripts"
& $Stfar "$Study/scripts/configure_stfar_coco.py" --corruption $Corruption --severity $Severity
Push-Location "$Study/STFAR"
& $Stfar tools/train.py --config "$Study/configs/stfar_coco_c_${Corruption}$Suffix.py" --seed 20261009
Pop-Location
foreach ($Role in 'stfar_source','stfar_student') {
  & $Stfar "$Study/scripts/run_common_coco.py" --method $Role --corruption $Corruption --severity $Severity
}
& $Stfar "$Study/scripts/run_pascal_stfar.py" --mode full --corruption $Corruption --severity $Severity

$env:PYTHONPATH = "$Study/AMROD/detectron2;$Study/scripts"
foreach ($Role in 'amrod_source','amrod','amrod_student') {
  & $Amrod "$Study/scripts/run_common_coco.py" --method $Role --corruption $Corruption --severity $Severity
}
foreach ($Role in 'source','amrod','student') {
  & $Amrod "$Study/scripts/run_amrod_voc_dataset.py" --dataset pascal_c --method $Role --corruption $Corruption --severity $Severity
}
$env:PYTHONPATH = "$Study/STFAR/thirdparty/mmdetection;$Study/STFAR;$Study/scripts"
foreach ($Role in 'source','student') {
  & $Stfar "$Study/scripts/evaluate_amrod_voc_predictions.py" --dataset pascal_c --method $Role --corruption $Corruption --severity $Severity
}
```

For the Clipart STFAR endpoint, run `configure_stfar_clipart.py` with the STFAR interpreter, then from `$Study/STFAR` run `tools/train.py --config <study>/configs/stfar_clipart_windows.py --seed 20261009 --work-dir <study>/results/stfar/clipart_persistent_seed20261009`. Run `run_stfar_clipart_source.py` and `evaluate_stfar_final_snapshot.py --branch student` from the staged scripts. For AMROD, use the same VOC adaptation and scoring loops with `--dataset clipart` and omit corruption and severity. For DAWN and ExDark, use `configure_new_stfar.py --dataset dawn` or `--dataset exdark`, then train from the corresponding `configs/stfar_<dataset>_native.py`. Run `run_new_domain_endpoint.py --dataset <dataset> --method <role>` in the corresponding native environment with `stfar_source`, `stfar_student`, `amrod_source`, `amrod`, and `amrod_student`. Preserve the original ordered preparation and the scope of the fixed-endpoint evaluator.

## Three-seed representative endpoints

The reference roster contains 42 combinations. The planner marks 14 combinations that reuse already compatible reference endpoint results and runs the 28 supplemental combinations when explicitly asked. It verifies the same dataset, adaptation and scoring scope within each cell. The added-run scripts generate local configuration and model outputs under `experiments/S2`.

```powershell
$env:PYTHONPATH = "$Study/STFAR/thirdparty/mmdetection;$Study/STFAR;$Study/scripts"
& $Stfar scripts/prepare_stfar_s2_coco.py --corruption fog gaussian_noise --severity 5
& $Stfar scripts/prepare_stfar_s2_pascal.py --corruption fog gaussian_noise --severity 5
& $Stfar scripts/prepare_stfar_s2_clipart.py
foreach ($Seed in 20261009,20261010,20261011) {
  & $Stfar scripts/prepare_stfar_s2_real.py dawn_sand $Seed
}
foreach ($Seed in 20261010,20261011) {
  & $Stfar scripts/prepare_stfar_s2_real.py exdark $Seed
}
$env:PYTHONPATH = "$Study/AMROD/detectron2;$Study/scripts"
& $Amrod scripts/prepare_amrod_s2_synthetic.py COCO-C --corruption fog gaussian_noise --severity 5
& $Amrod scripts/prepare_amrod_s2_synthetic.py PASCAL-C --corruption fog gaussian_noise --severity 5
python scripts/run_representative_endpoints.py --study-root $Study --stfar-python $Stfar --amrod-python $Amrod
python scripts/run_representative_endpoints.py --study-root $Study --stfar-python $Stfar --amrod-python $Amrod --execute
```

The COCO and VOC preparation scripts require the source paths and verification receipts identified in their inputs. The DAWN Sand helper validates the archived scope of 323 ordered images against a path-independent annotation fingerprint. For an AMROD-only run, use `python scripts/prepare_stfar_s2_real.py dawn_sand --inputs-only` to prepare its Sand endpoint. Reuse of S1 checkpoints requires exact evaluation-protocol equivalence; the released plan uses the accepted native endpoint evidence.

## Paired Bootstrap, probe sensitivity, Monitor and target errors

The raw Bootstrap CLI requires the historical native stream manifests, fixed probe annotations, and saved Update, Skip, and RepeatUpdate image-level predictions in the native study layout. The 1,000 draws pair images across branches.

```powershell
$Conditions = (Get-Content protocol.json -Raw | ConvertFrom-Json).conditions
foreach ($Condition in $Conditions) {
  python scripts/bootstrap_probe.py data/reference/events_historical.csv $Study "outputs/bootstrap/$Condition" --condition $Condition --draws 1000 --workers 2
}
& $Amrod scripts/run_dawn_amrod_pilot.py
python scripts/score_stream.py --study-root $Study --flow-directory "$Study/results/update_utility_formal50/amrod_dawn_sand_seed20261009" --cohort historical --output outputs/score/dawn_example
python scripts/reproduce_results.py --output outputs/paper
```

The DAWN sensitivity runner constructs the duplicate-aware, disjoint source split and scores six positions against probes of 67 and 101 images. The historical Bootstrap and the larger-probe sensitivity remain separate. For per-condition postprocessing, `scripts/summarize_clipart_sensitivity.py --help` lists its three input files and condition selector. `scripts/summarize_dawn_sensitivity.py` takes a DAWN paired-event CSV, native B2 output folder, historical event CSV, and output folder. Its DAWN event CSV includes all 300 candidates with undefined events retained, as shown by the schemas in the released numerical reference. The figure driver reads the verified merged sensitivities.

`score_stream.py` regenerates per-event validity, COCO and TIDE diagnostics, and object changes from native branch predictions and the local annotations. Use `--cohort added` with the added native flow directories. The plotting and diagnostic routines also score AMROD Monitor Allow/Reject using the released event-level data, including the documented uncertain/undefined exclusions and whole-stream resampling.

For the restart comparison, `scripts/stfar_dawn_shared_prefix.py --prepare` materializes the study-owned diagnostic runner under `experiments/S1/runners`. With the repository's `scripts/` and native STFAR paths on `PYTHONPATH` and `TTA_S1_INPUT` set, use seed 20261012, `--stop-after-packet 7`, and `--shared-phase reference` followed by a separate `--shared-phase restarted` run initialized from the same committed packet-4 prefix. `scripts/stfar_dawn_shared_prefix.py --compare <workspace> <receipt>` compares the two recorded phases. See the archive limitations in [reproducibility notes](REPRODUCIBILITY.md).

## Native multistep and Oracle

The two AMROD combinations and two STFAR combinations below are the representative four flows behind the eight-anchor H1 analysis. The original AMROD full-state validation receipt is byte-pinned. Set `TTA_H1_STATE_RECEIPT` to its local location or place it under the study tree at `reports/h1/historical_state_validation.json`.

```powershell
python scripts/prespecify_h1_continuations.py
foreach ($Flow in 'amrod_dawn_sand_seed20261010','amrod_coco_fog_s5_seed20261009') {
  & $Amrod scripts/run_h1_amrod.py --preflight --check-native-input --flow $Flow
  & $Amrod scripts/run_h1_amrod.py --flow $Flow
  python scripts/summarize_h1_amrod.py $Flow
}
foreach ($Condition in 'dawn_sand','coco_fog_s5') {
  & $Stfar scripts/preflight_h1_stfar.py --condition $Condition
  & $Stfar scripts/run_h1_stfar_dawn.py --condition $Condition
  python scripts/summarize_h1_stfar.py --condition $Condition
}
python scripts/audit_h1_horizons.py --output outputs/anchor_comparison.csv
```

Oracle uses the verified DAWN sensitivity split and its frozen controls. Preserve the original seed-20261009 Native AP50:95 in the scientific reference, and treat the resumed scores as diagnostics. Accepted second-seed scoring requires the frozen first-seed evidence and its comparison artifacts.

```powershell
python scripts/prepare_g1_dawn.py
& $Amrod scripts/run_g1_amrod_dawn.py preflight
& $Amrod scripts/run_g1_amrod_dawn.py run
python scripts/run_g1_amrod_dawn.py evaluate
& $Amrod scripts/recover_oracle_endpoint_controls.py predict
python scripts/recover_oracle_endpoint_controls.py score
& $Amrod scripts/run_g1_second_seed.py oracle
& $Amrod scripts/run_g1_second_seed.py native
python scripts/run_g1_second_seed.py score
```

The seed-20261009 control-recovery scorer exits nonzero when the recovered Native AP50:95 differs from the archived value, and writes the candidate comparison. The released Oracle receipts and [numerical notes](REPRODUCIBILITY.md) preserve this outcome.
