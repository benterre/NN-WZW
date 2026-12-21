# Evidence index

## T0/T1 protected prediction and controls

| Field | Path / derivation |
|---|---|
| protocol | protocols/S5-T2.json |
| code | ['src/transfer_worker.py', 'src/transfer_model.py', 'src/public_alignment.py', 'src/capabilities.py', 'src/score_transfer.py'] |
| data | ['stage_a/partition_records', 'confirmatory/transfer_manifest.json', 'confirmatory/transfer', 'confirmatory/transfer_capabilities'] |
| results | ['scoring/transfer_cells.json', 'scoring/transfer_summary.json', 'scoring/transfer_inference.json', 'scoring/group_out_of_fold.json'] |
| replay | ['replay/transfer.json', 'replay/kernel_and_scores.json'] |
| keys | Q, partition_seed, init_seed, gauge, arm, student concrete map |

## T2 honest oracle budgets

| Field | Path / derivation |
|---|---|
| protocol | protocols/S5-T2.json |
| code | ['src/query_policy.py', 'src/query_broker.py'] |
| data | ['stage_a/query_capabilities', 'stage_a/oracle_calibration'] |
| results | ['confirmatory/query_transcripts.json', 'confirmatory/query_accounting.json', 'scoring/query_curves.json'] |
| replay | ['stage_a/capability_checks.json', 'replay/capability_materialization.json', 'replay/capability_negative_tests.json'] |
| keys | Q, partition_seed, gauge, policy, prefix m; requests sealed before broker answers |

## C0/C1/C2/C3 observable, flag and cost

| Field | Path / derivation |
|---|---|
| protocol | protocols/S5-C2.json |
| code | ['src/compression_v2.py', 'src/compression_jobs.py', 'src/score_compression.py', 'src/adjudicate.py'] |
| data | ['confirmatory/compression_manifest.json', 'confirmatory/compression', 'development/compression_results.json'] |
| results | ['scoring/compression_cells.json', 'scoring/compression_summary.json', 'scoring/cost_summary.json'] |
| replay | ['stage_a/compression_checks.json', 'stage_a/real_conventions.json', 'stage_a/reference_convergence.json', 'replay/compression.json', 'replay/active_reduction.json', 'replay/structure.json'] |
| keys | configuration, arm H/R/D/N/P, seed, grade, channel, node/block; selected frame and optimizer-state hashes |

## mathematical counts / historical controls

| Field | Path / derivation |
|---|---|
| protocol | preserved prior evidence |
| code | ['inputs/NNWZW_Section5_Remediation_20261104/original/cbf98f4/scripts/run_gauge_transfer_v1.py'] |
| data | ['inputs/NNWZW_Section5_Remediation_20261104'] |
| results | ['stage_a/old_replay_work/corrected/alignment_checks.json', 'OLD_VS_NEW_CONTROLS.json'] |
| replay | ['logs/old_alignment_replay.log', 'logs/old_hardy_replay.log', 'logs/old_grouped_replay.log'] |
| keys | four level-rank pairs; old manifests preserved |

## manuscript integration

| Field | Path / derivation |
|---|---|
| protocol | original canonical SHA256 and named unapproved candidate |
| code | ['src/integrate_manuscript.py', 'src/verify_manuscript.py'] |
| data | ['inputs/upgrade_packet/snapshots'] |
| results | ['manuscript/SECTION5_UPGRADED.tex', 'manuscript/METHODS_APPENDIX.tex', 'manuscript/CANONICAL_UPGRADED.tex'] |
| replay | ['replay/manuscript_checks.json'] |
| keys | both patch orders, candidate rebase, preserved outlook, both reader summaries, all Section5 labels |

