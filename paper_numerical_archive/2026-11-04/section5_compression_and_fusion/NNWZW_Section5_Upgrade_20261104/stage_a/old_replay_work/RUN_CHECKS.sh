#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
# Reanalysis/checks only. This script never calls run_grouped_correction.py.
python scripts/check_saved_provenance.py > logs/provenance_checks.log 2>&1
python scripts/audit_fusion_partitions.py > logs/fusion_partition_audit.log 2>&1
python scripts/check_features_and_reuse.py > logs/feature_reuse_checks.log 2>&1
python scripts/reanalyse_scores.py > logs/score_reanalysis.log 2>&1
python scripts/check_alignment.py > logs/alignment_checks.log 2>&1
python scripts/check_compression.py > logs/compression_checks.log 2>&1
python scripts/check_flag_geometry.py > logs/flag_geometry_check.log 2>&1
python scripts/check_frozen_inputs.py > logs/frozen_input_checks.log 2>&1
python scripts/score_grouped.py > logs/grouped_scoring.log 2>&1
python scripts/verify_grouped_execution.py > logs/grouped_execution_checks.log 2>&1
python scripts/revise_manuscript.py > logs/manuscript_generation.log 2>&1
python scripts/check_manuscript.py > logs/manuscript_checks.log 2>&1
python scripts/build_report.py > logs/report_generation.log 2>&1
