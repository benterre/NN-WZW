# Evidence index

Paths are relative to this package. `original/git_recovery_manifest.json` supplies Git commit/blob/SHA256 identities; `SHA256SUMS` covers delivered files.

## tab:charged_projector_fits / eq:charged_projector_gap_closure

original optimized scalar evidence; fresh Hardy evaluation only

Keys: configuration=su2_3_m8+6 and su2_3_m10+6; chosen seeds in result rows

Sources:

- [original/cbf98f4/level-rank-metric/phase2f_charged_training/training_summary.json](original/cbf98f4/level-rank-metric/phase2f_charged_training/training_summary.json)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/direct_grassmann.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/direct_grassmann.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_training.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_training.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/oracle_bounds.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/oracle_bounds.csv)

Derivation: `scripts/run_phase2f_charged_training.py:main,train,evaluate,loss_fn`; `nnwzw/affine/compression.py:CompressedTask,stiefel`

Results:

- [corrected/compression_reconciled.json](corrected/compression_reconciled.json)
- [corrected/compression_checks.json](corrected/compression_checks.json)

## compression failed starts / parameter counts / norm distances

saved records preserved; actual sea flag independently demonstrated

Keys: side,m,seed; distances use first m_minus columns

Sources:

- [original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_training.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_training.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/cost_accounting.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/cost_accounting.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/subspace_angles.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/subspace_angles.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/random_grassmann.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/random_grassmann.csv)
- [original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_geometry_assisted.csv](original/cbf98f4/level-rank-metric/phase2f_charged_training/o9_geometry_assisted.csv)

Derivation: `run_phase2f_charged_training:O9Network,DirectGrassmann,main`

Results:

- [corrected/compression_reconciled.json](corrected/compression_reconciled.json)
- [corrected/flag_geometry_check.json](corrected/flag_geometry_check.json)

## grading 432,13/476,1/476

directional evidence retained; PSD/strict minimum withdrawn; full scan not rerun

Keys: configurations su2_3/su3_2 m6+6,m8+6; step1e-3,negative1e-9

Sources:

- [original/cbf98f4/level-rank-metric/hardy_criticality/hardy_criticality_evidence.json](original/cbf98f4/level-rank-metric/hardy_criticality/hardy_criticality_evidence.json)
- [original/cbf98f4/scripts/reproduce_hardy_criticality.py](original/cbf98f4/scripts/reproduce_hardy_criticality.py)

Derivation: `reproduce_hardy_criticality:main,build`

Results:

- [REMEDIATION_REPORT.md](REMEDIATION_REPORT.md)
- [manuscript/SECTION5_REVISED.tex](manuscript/SECTION5_REVISED.tex)

## eq:transfer_fusion_dataset_target / counts / eq:transfer_full_local_features / eq:transfer_symmetric_triple_map

recomputed exact tensors, array identity and symmetry checked

Keys: pair,sides; exact ordering in fusion_arrays_* and representatives_*

Sources:

- [original/nnwzw_experiments/experiments/run_sun_cominimal_level_rank_closure.py](original/nnwzw_experiments/experiments/run_sun_cominimal_level_rank_closure.py)
- [original/nnwzw_experiments/experiments/run_sun_level_rank_audit.py](original/nnwzw_experiments/experiments/run_sun_level_rank_audit.py)
- [original/cbf98f4/nnwzw/interface/level_rank_features.py](original/cbf98f4/nnwzw/interface/level_rank_features.py)
- [original/cbf98f4/campaigns/level_rank_learning_interface_v1/left_features.npz](original/cbf98f4/campaigns/level_rank_learning_interface_v1/left_features.npz)
- [original/cbf98f4/campaigns/level_rank_learning_interface_v1/right_features.npz](original/cbf98f4/campaigns/level_rank_learning_interface_v1/right_features.npz)
- [original/cbf98f4/scripts/run_level_rank_triple_learning_v1.py](original/cbf98f4/scripts/run_level_rank_triple_learning_v1.py)

Derivation: `_load_theory,_orbit_multiplicity`; `A.exact_tensor,A.side_features`; `full_local,quadratic_casimir,dynkin_index`; `T.MLP.fwd,T.triple_map,C.mlp_rows`

Results:

- [corrected/fusion_data_checks.json](corrected/fusion_data_checks.json)
- [corrected/saved_feature_checks.json](corrected/saved_feature_checks.json)
- [corrected/predictor_collision_checks.json](corrected/predictor_collision_checks.json)
- [new_grouped/trained_model_symmetry_checks.json](new_grouped/trained_model_symmetry_checks.json)

## tab:finite_level_rank_capacity / tab:finite_semantic_alignment

all numbers reproduced; true-specific quantifiers and privileged query-design access corrected

Keys: pair, exact true-specific minimum witness and rejection counts

Sources:

- [original/cbf98f4/campaigns/level_rank_alignment_atlas_v1/alignment_complexity.csv](original/cbf98f4/campaigns/level_rank_alignment_atlas_v1/alignment_complexity.csv)
- [original/cbf98f4/campaigns/level_rank_alignment_atlas_v1/random_calibration_curves.csv](original/cbf98f4/campaigns/level_rank_alignment_atlas_v1/random_calibration_curves.csv)

Derivation: `G.load_pair,G.analyse,G.greedy_cols`; `A.min_hitting_set,A.random_curve`

Results:

- [corrected/alignment_checks.json](corrected/alignment_checks.json)
- [corrected/random_alignment_curves.json](corrected/random_alignment_curves.json)

## tab:finite_gauge_transfer / original effects and constants

saved per-cell scores reconcile; corrected uncertainty and identical-mask constants; old checkpoints absent

Keys: pair,method,gauge,split_seed,init_seed; actual selected epoch and concrete maps

Sources:

- [original/cbf98f4/campaigns/level_rank_gauge_transfer_confirmation_v1/mlp_results.csv](original/cbf98f4/campaigns/level_rank_gauge_transfer_confirmation_v1/mlp_results.csv)
- [original/cbf98f4/campaigns/level_rank_gauge_transfer_confirmation_v1/paired_effects.csv](original/cbf98f4/campaigns/level_rank_gauge_transfer_confirmation_v1/paired_effects.csv)
- [original/cbf98f4/campaigns/level_rank_gauge_transfer_v1/gauge_trials.json](original/cbf98f4/campaigns/level_rank_gauge_transfer_v1/gauge_trials.json)
- [original/cbf98f4/campaigns/level_rank_gauge_transfer_v1/pair_learnability.json](original/cbf98f4/campaigns/level_rank_gauge_transfer_v1/pair_learnability.json)

Derivation: `C.run,C.fit,C.paired`; `G.ridge_cache,G.analyse,G.survivors_from`

Results:

- [corrected/original_score_means.json](corrected/original_score_means.json)
- [corrected/original_clustered_effects.json](corrected/original_clustered_effects.json)
- [corrected/confirmation_per_split_initialization.json](corrected/confirmation_per_split_initialization.json)
- [corrected/original_model_reuse.json](corrected/original_model_reuse.json)
- [corrected/gauge_mappings_and_masks.json](corrected/gauge_mappings_and_masks.json)
- [corrected/matched_mask_constants.json](corrected/matched_mask_constants.json)

## tab:finite_semantic_unseen_transfer

historical numbers preserved; unseen-input interpretation withdrawn

Keys: results[0/1],by_split_effect; 5 splits one initialization; no raw CSV recovered

Sources:

- [original/oct23/frozen_gauge_threeway.py](original/oct23/frozen_gauge_threeway.py)
- [original/oct23/frozen_gauge_threeway_summary.json](original/oct23/frozen_gauge_threeway_summary.json)
- [original/oct23/verification_manifest.json](original/oct23/verification_manifest.json)

Derivation: `frozen_gauge_threeway.py top-level driver; C.fit,C.predict_units`

Results:

- [corrected/partition_assertions.json](corrected/partition_assertions.json)
- [corrected/original_score_means.json](corrected/original_score_means.json)
- [corrected/original_clustered_effects.json](corrected/original_clustered_effects.json)

## tab:finite_grouped_transfer_correction

new correction executed; no reliable positive generalization claim

Keys: pair,split_seed,gauge,model_id; exact checkpoints and SHA256s

Sources:

- [new_grouped/initial_loader_verification_run/prospective_protocol.json](new_grouped/initial_loader_verification_run/prospective_protocol.json)
- [new_grouped/prospective_protocol.json](new_grouped/prospective_protocol.json)

Derivation: `scripts/run_grouped_correction.py`; `scripts/score_grouped.py`; `scripts/verify_grouped_execution.py`

Results:

- [new_grouped/summary.json](new_grouped/summary.json)
- [new_grouped/per_split_scores.json](new_grouped/per_split_scores.json)
- [new_grouped/scored_cells.json](new_grouped/scored_cells.json)
- [new_grouped/predictions.json](new_grouped/predictions.json)
- [new_grouped/model_manifest.json](new_grouped/model_manifest.json)
- [new_grouped/access_log.json](new_grouped/access_log.json)
- [new_grouped/scorer_access_log.json](new_grouped/scorer_access_log.json)
- [new_grouped/partition_checks.json](new_grouped/partition_checks.json)
- [new_grouped/access_hardening_comparison.json](new_grouped/access_hardening_comparison.json)

