LOCAL PUBLIC POLYNOMIAL INPUTS AND MANUSCRIPT PATCH BASELINES

The two physical-capability NPZ files retain only fixed charged Riesz polynomial
coefficients and metadata: depth, width, sectors_json, labels_json and all cN_*
arrays. Prior training/evaluation node and response arrays are deliberately
omitted. No unknown-preparation coefficients or source/target learning labels
are introduced by these local polynomial inputs.

INPUT_PROVENANCE.json records the original source archive-relative paths, source
file SHA256, filtered-file SHA256, and every selected array's C-order byte digest,
shape and dtype. vendor/nnwzw is an exact copy of the public original numerical
backend, excluding bytecode caches and Finder metadata. Every file is hashed.

manuscript_baselines/ contains the exact prior capstone candidate and submitted
upgraded canonical source. Their SHA256 identities are in the provenance file;
portable patch application must check them before use.

From a disposable package copy:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python inputs/verify_inputs.py

The verifier redirects neural_mode_substitution.REFERENCE to these local arrays
in memory, without modifying any frozen source file. Identity-mode physical
coefficients are compared to the original frozen highwidth reference. It then
imports the local vendored KZ source and reconstructs the exact public pairing.
The verifier does not need historical absolute source paths. It writes only
INPUT_VERIFICATION.json in the working copy.

prepare_inputs.py is a one-time provenance extraction tool, not a portable replay
dependency. It needs the identified original releases, preserves their bytes,
and refuses to overwrite an existing vendor tree. Do not rerun it in immutable
evidence. Frozen scientific source and protocol hashes were not changed.
