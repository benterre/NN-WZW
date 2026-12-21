# Section 5 remediation — evidence and disposition

Completed 4 November 2026. This report separates original saved evidence (`original/`), corrected analysis of it (`corrected/`), and new deterministic grouped-split trials (`new_grouped/`). Original repository files and failed results have not been reset, edited, or deleted. No cloud allocation, architecture search, extra theory pairs, seed search, or compression optimization was performed.

## Findings that change the claims

The historical transfer numbers reconcile with the recovered records. They do **not** establish the manuscript's stronger generalization claim: every code-derived ordered split shares permutation-equivalent inputs across partitions, and the five-orbit source teacher uses exact true counterparts of some target test triples. The calibrated arm also reads the full target tensor to design its queries, before the oracle logs the advertised two or three reads. Its logged count cannot support a total calibration budget or a saving of exactly m*.

The authorized correction has now been executed with whole permutation groups, true transported source partitions, the same raw target and architecture, five fixed split seeds and one initialization per split. Its two paired intervals include zero. The stronger clean-generalization advantage is withdrawn, not rescued by choosing different seeds or a different target. Exact algebraic correspondence remains verified.

Compression scalar records reconcile. The reported values are relative RMS errors, not squared losses. The projector distances are Frobenius distances of **sea** projectors. A new independent check shows that the actual compressed observable depends on the polarized sea/particle flag, not just the total retained projector. Direct and O9 use different parameter charts; there is no demonstrated neural or end-to-end cost advantage. No original optimized frames were recovered, so only Hardy evaluations could be freshly reproduced.

## Source identities and evidence boundary

| Item | Recorded identity |
|---|---|
| Repository | /Users/brandonrobinson/Jupyter/NN-WZW |
| Branch | codex/same-theory-wakimoto |
| HEAD | 8094b5538dc8816278e7cbe27c3b37de3ee7467a |
| Initial dirty status | '?? test-output.xml\n' |
| Canonical manuscript SHA256 | 2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219 |
| Canonical line count | 2959 |
| Historical recovery commit | cbf98f4 (full commit, blob and SHA256 per file in original/git_recovery_manifest.json) |
| Original confirmation functions | AST-identical to commit 49a4d05 |
| Original compression functions | AST-identical to commit 895739e |

The canonical SHA256 agrees with the handoff. Its Section 5 is lines 1488–1706. The source repository was inspected before extraction and again after the work; the sole untracked `test-output.xml` remains unchanged in status. All remediation files are outside that checkout. `SOURCE_IDENTITIES.json`, `ENVIRONMENT.json`, the recovery manifests and the package SHA256 list provide the full identities. The backend is an unversioned local `nnwzw_experiments` tree; relevant source and certification records have been copied and hashed, rather than assigned a fictitious Git commit.

Searches covered every reachable local NN-WZW branch, the working trees in Jupyter and downloaded NN-WZW copies, relevant filenames in Downloads/Documents/Desktop and temporary storage, and twelve relevant top-level archives. See `logs/artifact_search_paths.txt` and `logs/archive_search.json`. The October scripts and summary were found in Downloads and match their saved verification-manifest hashes. That manifest references a `/mnt/data` execution environment unavailable here. Its original 280-row `frozen_gauge_threeway.csv`, original model checkpoints, and the separate dual-adjusted run's raw files were not recovered. Contemporary split manifests for the two fusion-learning drivers were also not recovered: the partitions below are explicitly **reconstructed now from saved driver bytes and deterministic seeds**, not presented as newly found old manifests. Reconstructions cannot certify unknown historical runtime state or preregistration chronology.

## Issue dispositions

| Issue | Disposition | Evidence/action |
|---|---|---|
| A6 — feature convention | Verified and clarified | Exact Fraction code gives C2=3/2 and index=1 for the SU(2) fundamental. Saved SU(3)4/SU(4)3 full_local arrays match generated inputs bit for bit. No inputs rescaled. |
| B1 — symmetric input partitions | Defect supported; claim narrowed; new correction run | All five ordered splits in each direction have multiset overlap. New grouped splits have no target group overlap or true source test-group labels in fitting/selection. |
| B2 — source access and selection | Defect supported and corrected prospectively | Original source uses same numerical labels as target, not true transported partitions. Teacher selection uses exact source labels; student selection uses teacher predictions. Original zero-label wording narrowed to fitting/selection, not all code access. |
| B3 — target symmetry | Verified; limitation retained | Raw five-orbit tensor is not fully symmetric. Full-table equal-orbit oracle MSE=0.07466666666666667, MAE=0.112; no dual-adjusted substitution. |
| B4 — eligibility and uncertainty | Reanalysed; chronology and equivalence claims withdrawn | Inherited ridge gate, threshold and all four scores recovered. Pooling gauges as independent bootstrap cells replaced by five paired split means. No statistical equivalence asserted. |
| B5 — constants | Corrected | Permitted source-fit median, fixed constants and evaluation-label optimal median separately scored on identical masks. Historical target-fit constant is not a zero-target-label fitted baseline. |
| B6 — counts, m*, random and Greedy | Numbers reproduced; quantifiers and access corrected | Old m* is true-specific. Greedy genuinely covers disagreement sets but constructs them using full target values. Rename privileged arm and withdraw total-budget claim. Source-only global greedy witnesses are separate upper bounds. |
| B7 — compression methods | Methods recovered; evaluation boundary disclosed | 48-mode reference, polarized ranks, representation channels, quotient/readout, exact node splits, optimizer, network and failed seeds documented. Saved optimized Q absent, so optimized records are not reported as fresh evaluations. |
| B8 — norms and eta | Corrected | Frobenius sea-projector norm verified from code. Gap uses unrounded RRMS errors, undefined for nonpositive denominator. Duplicate table label removed. |
| B9 — grading shells | Narrowed to supported directional evidence | 432/476 are kept-to-dropped real coordinate directions, not Hessian eigenmodes; full polarized-flag tangents include omitted sea-particle rotations. Minima reconciled from saved JSON. No PSD or strict-minimum conclusion. |
| B10/B11 — structure and definitions | Repaired | Compression theory/protocol/results grouped; fusion theory/protocol/results grouped. Algebraic and alignment tables remain in main text; labels preserved. Methods now define O9, error, nodes, rank and target access. |
| A12/C4 and dependent summaries | Consequential patches supplied | Abstract, introduction contribution structure and discussion retained while narrowing generalization/calibration/efficiency claims; separate central-term check and simple-current terminology restored. |
| Additional flag-geometry defect | Independently demonstrated; corrected interpretation | A retained-column rotation leaves total P unchanged but changes sea P and an observable coefficient. The executed object is a polarized flag, with block gauge, not a single Grassmannian point. |
| New loader access isolation | Repaired and deterministically verified | Initial loader verified the whole target tensor. Final rerun loads only label-free target metadata and source fusion data. No design changes; all predictions identical. Initial run and post-result amendment retained. |

An unavailable check is not counted as PASS. Narrowing a claim closes its manuscript disposition; it does not manufacture the missing experimental artifact.

## Fusion data, inputs, symmetry and weights

`original/nnwzw_experiments/experiments/run_sun_cominimal_level_rank_closure.py::_load_theory` uses the Kac–Peterson/Verlinde backend in `run_sun_level_rank_audit.py`. Primary coefficients are checked to nearest integers before adoption (tolerance 1e-6). Orbit targets are exact rational sums divided by the product of the two **input** orbit sizes; integrality is separately checked. The denominator does not include the output orbit size. `corrected/fusion_data_checks.json` records both primary rounding and orbit-float-versus-exact residuals, original partition ordering, simple-current generator/permutation, complete orbit membership, and charge-conjugate primary/orbit maps. `fusion_arrays_*.json` contains all four tensor pairs. `representatives_N_K.json` explicitly expands each ordered orbit triple into its primary representatives and canonical multiset.

The learning-pair counts reproduce exactly: SU(2)5/SU(5)2 has 27 entries, with 13 zeros and 14 ones; SU(3)4/SU(4)3 has 125, with 72 zeros, 52 ones and one two. The fixed-point SU(2)4 pair has nonuniform orbit sizes and must not inherit free-orbit weighting assumptions.

`full_local` uses Dynkin labels, affine label, Weyl dimension, C2=<lambda,lambda+2rho>, h=C2/[2(K+N)] and I=dim*C2/(N²−1), in that order. C2 and I are twice the common generator-trace convention; h compensates. There is **no** learned standardization or whitening, and no fusion targets enter feature construction. Every primary-representative tuple receives equal squared-loss weight during fitting and equal absolute-loss weight during checkpoint selection. Predictions are averaged over representatives before equal-orbit-triple scoring. On the two learning pairs all orbits on each side have the same size, so their orbit fitting weights agree. Source-only fitted constants use permitted source training labels, with that same representative weighting.

The encoder is shared between all three slots of a theory; the head receives the three componentwise elementary-symmetric polynomials of the encoded vectors. It is fully S3 invariant. Fresh all-six-permutation checks on every selected final model give a maximum residual of 2.1094237467877974e-15. No additional encoded collisions between orbit multisets occur at exact floating-point equality or rounding to 12 decimals in those 130 fitted models. The separate raw-feature polynomial check finds some collisions, but this polynomial is **before** the nonlinear encoder and is not the actual model input map; it is not evidence of additional architecture-forced overlap. The originals' fitted encoder arrays are unavailable, so their numerical saturation/collision behavior cannot be retrospectively certified.

For the learning three-orbit target the symmetry oracle floors are zero. For the full five-orbit raw output-index target, the constant-on-permutation-class mean/median gives MSE 0.07466666666666667 / MAE 0.112. These are approximation restrictions computed using evaluation labels, not trained baselines. The fixed-point three-orbit pair also has a nonzero raw-target floor (MAE 2/27), despite self-dual orbits. Exact per-mask floors are in `corrected/identical_mask_symmetry_floors.json` and the new per-split scores. The dual-adjusted symmetric-target experiment remains a different task; its unrecovered raw data are not replaced or mixed into the benchmark.

## Reconstructed original partitions and information flow

Confirmation uses seeds s=0..4, `default_rng(1000+s)`, round(0.70 Q³): 19/8 or 88/37 ordered fitting/selection triples. For each split, i=0..4 gives teacher seed 7000+100s+i and student seed 90000+100s+i. Thus there are 25 teacher problems per direction, not 900 or 500 independently fitted teachers. The later ordered-heldout experiment uses the same split generator with round(0.60 Q³), round(0.20 Q³), remainder test: **16/5/6** and **75/25/25**; i=0 only. Python's round is used; these products do not fall on half ties. All primary representatives of an ordered triple stay together.

`corrected/partition_assertions.json` lists every reconstructed partition, source partition, multiset key, true source counterpart, overlap and seed rule. `corrected/gauge_mappings_and_masks.json` lists each label permutation, concrete map for all four arms, calibration triples and identical scoring mask. `corrected/original_model_reuse.json` maps all 5600 confirmation rows to logical teacher/student IDs, saved selected epochs and concrete alignments. It does not claim checkpoint files exist. There are 50 teacher and 1075 distinct student training problems, plus twelve explicit relabeling-check fits in the driver. Gauges are repeated evaluations of reused models, not independent training trials.

| Direction | Split | Target fit/select/test | Fit/test shared multisets | True-source test tuples in labelled fit | True-source test equivalents in fit |
|---|---|---|---|---|---|
| SU(2)_5 <-> SU(5)_2 | 0 | 16/5/6 | 4 | 0 | 5 |
| SU(2)_5 <-> SU(5)_2 | 1 | 16/5/6 | 5 | 0 | 5 |
| SU(2)_5 <-> SU(5)_2 | 2 | 16/5/6 | 4 | 0 | 5 |
| SU(2)_5 <-> SU(5)_2 | 3 | 16/5/6 | 4 | 0 | 6 |
| SU(2)_5 <-> SU(5)_2 | 4 | 16/5/6 | 3 | 0 | 4 |
| SU(3)_4 <-> SU(4)_3 | 0 | 75/25/25 | 16 | 9 | 21 |
| SU(3)_4 <-> SU(4)_3 | 1 | 75/25/25 | 15 | 17 | 21 |
| SU(3)_4 <-> SU(4)_3 | 2 | 75/25/25 | 16 | 12 | 21 |
| SU(3)_4 <-> SU(4)_3 | 3 | 75/25/25 | 17 | 10 | 22 |
| SU(3)_4 <-> SU(4)_3 | 4 | 75/25/25 | 18 | 10 | 23 |

Ordinary target tuple intersections are empty in that ordered test protocol. This does not remove the architectural equivalence overlaps. The five-orbit map swaps source orbit indices 2 and 3, so numerically identical source/target partitions also expose exact true source counterparts. The initial manuscript's exclusion from selection did not establish exclusion from teacher fitting.

Original access tracing is a **static reconstruction** of saved code, not a contemporaneous runtime log:

- Source fitting: exact source coefficients in fitting representatives; source checkpoint selection: exact source coefficients in selection representatives. No learned preprocessing statistics.
- Teacher generation: predicts every source triple from features, including heldout positions; exact source labels at those positions are not needed for prediction but were separately read for diagnostic scoring in original code.
- Alignment design: Certified receives the exact map; Blind uses independently relabeled indices. Wrong is chosen outside the true automorphism class using exact tensors as a deliberate negative control. Privileged constructs wrong-versus-true disagreement sets from the **entire** target tensor, then queries a logging oracle. Thus its logger misses target access in query design. Evaluation exclusion masks inherit that full-target design.
- Target fitting and checkpoint selection: teacher pseudo-labels only. The original loader generates target ground truth; later scoring reads it. The October driver also fits a target-training-label median for a descriptive baseline, even though its field `n_exact_target_labels_read=0` counts learner access only. That field cannot describe the whole program.
- Final scoring: exact target coefficients on identical masks within each gauge. Ground-truth generation is distinct from permitted learner/adaptive access. Exact level-rank correspondence and orbit structure are declared target-theory side information; zero observed training coefficients does not mean no target information.

## Original transfer scores and corrected uncertainty

Unrounded values below come from the saved confirmation CSV or the saved October summary. They are **not** generated by rerunning original training. They all round to the manuscript anchors; no discrepancy beyond rounding was found.

| Experiment | Direction | Method | Unrounded MAE |
|---|---|---|---|
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | CERTIFIED | 0.34215280405905224 |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | BLIND_IDENTITY | 0.48158305753269226 |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | GREEDY_MSTAR | 0.34443104251884937 |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | WRONG_RANDOM | 0.48515986594618155 |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | CERTIFIED | 0.26413098531626999 |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | BLIND_IDENTITY | 0.43448577475878269 |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | GREEDY_MSTAR | 0.26413098531626999 |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | WRONG_RANDOM | 0.49519138704856142 |
| original_ordered_heldout | SU(5)_2 -> SU(2)_5 | CERTIFIED | 0.30490361905533803 |
| original_ordered_heldout | SU(5)_2 -> SU(2)_5 | BLIND_IDENTITY | 0.43970277474745173 |
| original_ordered_heldout | SU(4)_3 -> SU(3)_4 | CERTIFIED | 0.32832154527598267 |
| original_ordered_heldout | SU(4)_3 -> SU(3)_4 | BLIND_IDENTITY | 0.49889960930532212 |

The original confirmation's `paired()` routine resamples all gauge×split×initialization cells independently, 6000 bootstrap replicates with seed 17. Shared source teachers, shared student seeds and repeated concrete maps make that sampling unit inappropriate as independent fits. The replacement first averages relabelings and five initializations within each split, then forms a paired Student-t interval across five split effects (df=4). For the October follow-up there is one initialization per split. The intervals describe conditional variation over these partition trials and fixed gauge ensemble on one finite dataset; they are not population, architecture-family or equivalence guarantees. Few splits and overlapping datasets limit inferential precision. Per-initialization and per-split records are retained, with no independent-trial interpretation assigned to gauges.

| Experiment | Direction | Contrast | Mean effect | Corrected 95% interval | Per-split effects |
|---|---|---|---|---|---|
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | BLIND_IDENTITY - CERTIFIED | 0.13943025347364002 | [0.09350332041872855, 0.1853571865285515] | [0.11630973896374941, 0.19614390577746796, 0.10109813815782742, 0.13082396930337964, 0.15277551516577564] |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | WRONG_RANDOM - CERTIFIED | 0.14300706188712925 | [0.09876138654000229, 0.18725273723425623] | [0.12238753015436046, 0.19694166426469084, 0.10619930630222685, 0.13089408049578824, 0.15861272821857994] |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | GREEDY_MSTAR - CERTIFIED | 0.0022782384597971024 | [-0.0036703850842002865, 0.00822686200379449] | [8.428238666140509e-05, -0.0013061719627537839, 0.0030311593194329513, 0.010311514559253616, -0.0007295920036086756] |
| original_calibration_excluded | SU(4)_3 -> SU(3)_4 | WRONG_RANDOM - BLIND_IDENTITY | 0.0035768084134892532 | [-2.7657936933158603e-05, 0.0071812747639116645] | [0.006077791190611084, 0.0007977584872228816, 0.005101168144399411, 7.011119240858399e-05, 0.005837213052804307] |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | BLIND_IDENTITY - CERTIFIED | 0.17035478944251267 | [0.15919032716628728, 0.18151925171873806] | [0.17272451337593261, 0.1590820481673828, 0.1628902552985233, 0.17781998903077134, 0.17925714133995332] |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | WRONG_RANDOM - CERTIFIED | 0.23106040173229148 | [0.21307774770478705, 0.2490430557597959] | [0.23755693459065189, 0.2130299903903217, 0.21842401086223712, 0.239989983477962, 0.24630108934028472] |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | GREEDY_MSTAR - CERTIFIED | 0 | [0.0, 0.0] | [0.0, 0.0, 0.0, 0.0, 0.0] |
| original_calibration_excluded | SU(5)_2 -> SU(2)_5 | WRONG_RANDOM - BLIND_IDENTITY | 0.060705612289778818 | [0.05357918365890356, 0.06783204092065408] | [0.06483242121471927, 0.05394794222293891, 0.055533755563713844, 0.062169994447190624, 0.06704394800033142] |
| original_ordered_heldout | SU(5)_2 -> SU(2)_5 | BLIND_IDENTITY - CERTIFIED | 0.13479915569211368 | [0.03814540244904238, 0.23145290893518497] | [0.2042557091218152, 0.0847284163309639, 0.19826366537254841, 0.024648247518917272, 0.1620997401163236] |
| original_ordered_heldout | SU(4)_3 -> SU(3)_4 | BLIND_IDENTITY - CERTIFIED | 0.17057806402933937 | [0.13526286992337097, 0.20589325813530776] | [0.1773407257999598, 0.20679785707529025, 0.13740510898410055, 0.1847728595729218, 0.14657376871442454] |

The old blind-minus-certified intervals were [0.1611,0.1798] and [0.1313,0.1478]; their corrected counterparts are shown above. The five-orbit privileged-minus-certified interval changes from the pooled [0.0007,0.0040] to approximately [−0.00367,0.00823]. Small means inside a margin do not themselves establish equivalence. No paired equivalence result is promoted here. Likewise, wrong-minus-blind including zero is not evidence of equivalence; “statistically indistinguishable” has been removed.

The eligibility gate is inherited from the **earlier ridge pipeline**, not selected using a clean MLP test. Five seeds and primary-row fractions 40/60/80/100% give twenty source MAEs, scored on the full orbit table and averaged. The condition is constant-oracle MAE minus source MAE >0.02. The saved four scores/constants are 0.3759918083028243/0.375; 0.5921159922473337/0.5185185185185185; 0.3869604116370935/0.48148148148148145; 0.3821399961760628/0.432. Only the last two pass. Code and manifests call thresholds predeclared, but available Git first commits thresholds and results together. Independent pre-result chronology was not established, so prespecification wording is withdrawn. This 0.02 practical/equivalence reference is separate from the compression 10% relative-error criteria.

### Constants on identical masks

| Pair | Mask | Source-fitting median | Fixed zero | Fixed one | Evaluation-label median oracle |
|---|---|---|---|---|---|
| SU(2)_5 <-> SU(5)_2 | calibration_excluded | 0.48000000000000004 | 0.53333333333333288 | 0.46666666666666656 | 0.46666666666666656 |
| SU(2)_5 <-> SU(5)_2 | ordered_heldout | 0.56666666666666665 | 0.46666666666666662 | 0.53333333333333344 | 0.39999999999999997 |
| SU(3)_4 <-> SU(4)_3 | calibration_excluded | 0.41639344262295047 | 0.41639344262295047 | 0.58360655737704936 | 0.41639344262295047 |
| SU(3)_4 <-> SU(4)_3 | ordered_heldout | 0.504 | 0.41600000000000004 | 0.61599999999999999 | 0.40800000000000003 |

The fixed constants are explicitly identified descriptive references, not newly asserted historical preregistrations. The evaluation-label median is an oracle and must not be described as a baseline fitted with permitted information. The previous 13/27 and 54/125 values are full-table oracles; the calibration-excluded mean oracles are 0.4666666666666667 and 0.4163934426229508, respectively. Every per-gauge/per-split value and mask is retained. For the ordered five-orbit test, the **source-only** median scores 0.504, whereas the old script's **target-training-label** median scores 0.416; conflating them would falsely support a zero-label baseline comparison.

## Exact alignment and query counts

The action is postcomposition pi -> a o pi with source-tensor automorphism a. A class is correct if its transported exact tensor equals the target, equivalently the true map modulo this action. The old m* is a **true-alignment-specific nonadaptive hitting-set minimum**: there exists a set whose answers under the fixed canonical truth exclude every wrong class. It is not a single set separating every pair of classes, an adaptive worst-case count, or an average over unknown truths.

| Pair | Q | Classes | Aut order | m* true-specific | Minimum witness | Random95 | Source-only all-class greedy upper bound |
|---|---|---|---|---|---|---|---|
| SU(2)_3 <-> SU(3)_2 | 2 | 2 | 1 | 1 | [[0, 0, 1]] | 2 | 1 |
| SU(2)_4 <-> SU(4)_2 | 3 | 6 | 1 | 1 | [[1, 2, 1]] | 7 | 2 |
| SU(2)_5 <-> SU(5)_2 | 3 | 6 | 1 | 2 | [[0, 0, 1], [1, 1, 1]] | 21 | 4 |
| SU(3)_4 <-> SU(4)_3 | 5 | 60 | 2 | 3 | [[0, 0, 0], [1, 2, 0], [1, 2, 4]] | 17 | 7 |

`check_alignment.py` independently encodes disagreement sets as integer bitsets, enumerates every set below and at the returned minimum, records the number rejected/successful, and supplies finite witnesses. Automorphisms, all inequivalent maps, elementary channel/current/bilinear/integrable-sector counts and tensor intertwinement are recomputed from actual fusion data. All saved random-curve probabilities reproduce exactly, including thresholds 2,7,21,17.

The random experiment draws nonadaptive uniform subsets of all Q³ ordered triples, **without replacement within a subset**, conditional on the canonical true alignment. It exhaustively enumerates subsets when choose(Q³,m)≤400000; otherwise it uses 20000 independent subset draws with Python Random seed 20260808+Q, carried across increasing m. It reports the first m with normal-approximation lower 95% confidence bound ≥0.95, and stops once estimated success≥0.999 and m≥m*+2. There is no distribution over true alignments in this experiment. These are finite conditional identification probabilities; Monte Carlo normal bounds are not exact coverage guarantees.

The original function really is greedy (maximum covered remaining wrong-versus-true disagreement sets, first lexicographic tie); it is not secretly exhaustive set optimization. Its defect is **information access**. Its query witnesses are in `alignment_checks.json`, as are actual per-gauge queries/survivors in `gauge_mappings_and_masks.json`. The logged recovery rate is one on the archived gauges, but full target access occurred beforehand. The new source-only fixed greedy witnesses separate candidate-tensor pairs without reading target answers and give upper bounds 1,2,4,7; no global optimality is claimed. They are exact enumeration diagnostics, not replacement trained-calibrated results. Both original algebraic/alignment tables remain in the revised main text with corrected quantifiers and access interpretation.

## Compression reconciliation and reproducibility

The implementation and CSVs, not the stale prose protocol, govern the methods. The actual basis is mode-major, eight half-integer NS modes times six flavours, width-per-sign M=4 and dimension 48. Q has m− declared filled columns and m+ empty columns. Reference currents shift modes and act on row/column flavour factors. SU(2)3 uses charge-two external (2,2,3,3), channels j=0,1 and D=3; SU(3)2 uses (3,3,3bar,3bar), channels 3bar,6 and D=2. D is N_max. Ward covectors, exponents and reference primary normalization stay fixed.

The reference affine quotient retains eigenvalues of the normalized Gram above 1e−9 max(1,max|lambda|); compressed real Gram contractions use G(G²+epsilon² I)^−1 with epsilon=0.01 max|G_II|, scale floored at 1e−30. This same soft readout defines the reference coefficients. It is a finite regularized operator-sewing task; Hermitian Fock geometry does not replace the general complex-bilinear chiral form. The code includes a pre-training regularization-scan narrative, but no independent chronology or raw scan records were recovered; the manuscript states the executed value rather than inventing scan evidence.

The grid is linspace(0.1,0.9,161), blocks with endpoints 0.1/0.26/0.42/0.58/0.74/0.9, boundary on the left. Blocks 0,1,3 give 97 fitting nodes; 2,4 give 64 evaluation nodes. Full node arrays are recovered in `cross_ratio_protocol.json`. Both channels and orthonormal singlet components have equal Euclidean weights. Optimization minimizes the sum-squared residual divided by sum-squared reference on fitting nodes; the reported number is its **square root**, recomputed with the evaluation denominator on evaluation nodes. The proxy fits the full 161-node grid at the same rank; “all nodes” never meant retaining all 48 modes. It is an achievable, evaluation-informed reference, not an optimum or lower-bound certificate.

Direct uses sign-fixed QR of a real 48×m parameter matrix. The old DirectGrassmann docstring says polar retraction, but actual CP.stiefel uses QR. Nonzero-seed direct noise is entrywise Gaussian standard deviation 0.2, not Frobenius-normalized 0.2 as prose suggested. O9 is an 8→32→(48−m)m tanh/linear network with fixed input and a matrix-exponential skew chart followed by a completed Hardy frame. Its initial B Frobenius norm is 0 or 0.2. Neither construction restricts Q− to original negative modes. Only internal O(m−)×O(m+) rotations are gauge; arbitrary retained-column mixing changes sea polarization. The direct parameterization can also move that internal sea/particle flag, whereas the stated O9 chart chooses its frame differently; same retained rank does not establish identical feasible charts or effective parameter dimension.

Adam lr 0.03, clip 10, steps 250 and seeds 0/1/2 on SU(2)3, steps 150 and seeds 0/1 on SU(3)2 are the executed budgets. Guided O9 first fits the direct frame for 200 steps, then fits observables. Seed and trajectory selection use training error; a pre-update loss saves a post-update Q, a one-step checkpoint mismatch retained as an implementation limitation. No compression optimization has been rerun. All direct/O9/random/guided scalar rows, including failures, are copied; the unpublished first confirmation cache failure is described in the historical report but its discarded raw rows were not recovered and are not invented.

| Configuration | Hardy RRMS | Direct RRMS | O9 RRMS | Full-target proxy RRMS | eta direct | eta O9 | Direct/O9 selected seeds |
|---|---|---|---|---|---|---|---|
| su2_3_m10+6 | 0.51142559850411817 | 0.30977480900915133 | 0.29719473786539197 | 0.29733338154450639 | 0.9418875303300166 | 1.0006475886002926 | (2, 1) |
| su2_3_m6+6 | 0.15426461263552038 | 0.15426461263552038 | 0.15426461263552038 | 0.15426461263552038 | None | None | (0, 0) |
| su2_3_m8+6 | 0.68806993319324039 | 0.32777025387167741 | 0.43719040367654599 | 0.11229955039414716 | 0.62576973405609226 | 0.43572843795307759 | (0, 2) |
| su3_2_m6+6 | 0.48857618912187517 | 0.48845948234120978 | 0.48857618912187517 | 0.48846334804037628 | 1.0342579060316093 | 0 | (0, 0) |
| su3_2_m8+6 | 0.65384022383818652 | 0.64167059597111831 | 0.65384726586676978 | 0.62160258565568771 | 0.37749750146630989 | -0.00021844120662296257 | (1, 0) |

The m=14 SU(2)3 row has 672 direct and 15996 O9 parameters; m=16 has 768 and 17184. The former 576/14544 counts belong to m=12. The saved failed O9 evaluations 46.410715138946564 (m=12, seed2) and 16.595430054107997 (m=16, seed2) remain in the evidence. At m=16 the sea-projector Frobenius distances are 3.3458000122868308 (O9/proxy) and 0.6509174537556112 (direct/proxy), from unnormalized numpy.linalg.norm of 2D matrices. They are not operator norms. A Frobenius difference can exceed one.

eta_gap=(R_Hardy−R)/(R_Hardy−R_proxy), using unrounded **RRMS** records. It is undefined if the denominator is nonpositive; the m=12 SU(2)3 denominator is zero. It can exceed one because the proxy is not optimal (and fits a different node set). All numbers and original-minus-recomputed differences are in `compression_reconciled.json`. The 10% “neural value” check compares O9 to 0.9×direct, while the separate “learns” check compares to 0.9×Hardy. No tested configuration meets the former. Pre-result chronology is not independently established.

Fresh evaluation reconstructs all five Hardy tasks and both affine diagnostics. Maximum discrepancy with the old Hardy RRMS records is 3.1086244689504383e-15. The original optimized frames/checkpoints/per-node predictions were never written by the recovered training driver, so selected optimized RRMS errors and distances are reconciled saved scalar evidence, not fresh checkpoint evaluations. This limitation remains explicit.

Independent complex linear-algebra tests verify Q†Q=I, projector idempotence, retained Fock CAR, the displayed compressed commutator identity and its Hermitian operator bound. The small 4-mode Fock CAR residual is exactly zero; the commutator identity residual is 1.4458497151625688e-14. The independent flag test leaves the total retained projector exactly unchanged, changes the sea projector by 0.19470917115432523 in max-entry norm, and changes a sewn coefficient by 0.15753721929696796.

The reported structure residual is a worst max-entry difference divided by max(max-entry commutator, max-entry Lie-prediction), skipping denominators <1e−12. The separate central diagnostic compares the polarized Schwinger trace with −Kp tr(t^a t^b), normalized by the nonzero reference magnitude. Both reproduce 1 for every tested Hardy configuration; scored/vacuous relation counts are in `compression_checks.json`. Finite one-particle commutator leakage alone does not establish the central term. Exact CAR does not imply affine closure.

## Grading-shell result

h=diag(n)⊗I6, n=−7/2,…,7/2, and U_alpha=exp(i alpha h). Complete shells retain all six flavours at selected modes, partial shells only some. In a differentiable U(1)_h-invariant objective, no invariant nongauge tangent at a complete-shell fixed point forces stationarity. The source's grading identity [h,A_p]=−pA_p reproduces exactly. The real numerical family is interpreted through that graded extension; no untested all-grade result follows.

The saved experiment uses Q(t)=exp(t Omega_ab)Q_H with one retained and one dropped coordinate, ||Qdot||F=1 and ||Omega||F=sqrt2. It computes central differences of the **squared fitting** objective with step 1e−3; negative curvature is <−1e−9. Autograd supplies an ambient/Stiefel projected first derivative. The scan counts 432=12(48−12) or 476=14(48−14) real coordinate directions. It is neither a Hessian spectrum nor the whole polarized-flag tangent: retained sea/particle mixing directions are omitted. Positive diagonal directional curvatures do not imply a PSD Hessian, even within the scanned subspace.

Saved minima: SU(2)3 (6,6) +0.0024411660297374294 (0/432 negative); SU(3)2 (6,6) +0.027119352208337943 (0/432); SU(2)3 (8,6) −0.24109671370453611 (13/476); SU(3)2 (8,6) −0.00048757226034368273 (1/476). Their printed scientific-notation versions reconcile. The 60-direction random control misses all negative cases. In SU(2)3 the saved JSON explicitly says not all negative directions lie in partial shells, contradicting an overly strong historical narrative. No “strict local minimum”/PSD claim is retained, and partial-shell numerical stationarity is not attributed to the complete-shell argument. Full curvature arrays were not saved, and the expensive full scan was not rerun; source configurations, formula, tolerances and saved minima are supplied without claiming new spectral evidence.

## New grouped correction, including the access-isolation repair

The initial prospective protocol is preserved with timestamp and hashes **before** initial training. It freezes raw orbit targets, raw full_local inputs, shared encoder24/head32 architecture, Adam500 lr0.02, selection every25 by representative pseudo-label MAE, split seeds 0..4, i=0, original 36/20 gauges, and equal ordered-triple scoring. The partition keys are sorted multisets shuffled by default_rng(1000+s); round(0.6G)/round(0.2G)/remainder gives 6/2/2 or 21/7/7 groups. Source partitions are transported through true theta and never depend on Blind's wrong map. All true source test groups are excluded from labelled fit and selection.

The initial shared loader constructed and verified the whole target tensor. This did not enter fit, selection or tuning, but violated strict target-label access isolation. That run is preserved under `initial_loader_verification_run/`. A disclosed implementation-only amendment replaces it with separately hashed public metadata (weights, orbits, exact map; no target coefficients) and source-only fusion construction. Initial results were known at this amendment; it is **not** represented as a second preregistration. Identical deterministic training problems were reexecuted, with no changes to seeds, masks, features, architecture, optimizer, criterion or outcomes sought. The final runner has no target fusion tensor. The separate scorer reads target test values only after every prediction is saved. The two runs' predictions agree **bit for bit**. This is a repair repeat of one experiment, not additional independent trials.

There are six or eighteen distinct student correspondences per split, plus one teacher: 130 distinct training problems. Actual fit executions, including the repair repeat, are 260, not 130. Total training wall/CPU seconds are 487.99218487739563 / 487.58317399999999. All use one OpenBLAS/OMP thread locally in foreground sessions. There are 20 checkpoint evaluations per fit; final scoring has 280 paired gauge cells but only five independent split units per direction. `execution.json`, `model_manifest.json`, `access_log.json`, `scorer_access_log.json`, `partition_checks.json` and the repair comparison record provide actual counts and identities. Original experiments are not overwritten.

| Direction | Split | Groups fit/select/test | Ordered fit/select/test | Certified | Blind mean | Blind−Certified | Source-only constant | Eval-oracle constant |
|---|---|---|---|---|---|---|---|---|
| SU(5)_2 -> SU(2)_5 | 0 | 6/2/2 | 17/4/6 | 0.67080649460296027 | 0.67120091896803236 | 0.000394424365072088 | 1 | 0 |
| SU(5)_2 -> SU(2)_5 | 1 | 6/2/2 | 17/4/6 | 0.55633013286870869 | 0.76156158669914786 | 0.20523145383043917 | 1 | 0 |
| SU(5)_2 -> SU(2)_5 | 2 | 6/2/2 | 14/9/4 | 0.57990394120866839 | 0.57734661231401352 | -0.0025573288946548756 | 0.75 | 0.25 |
| SU(5)_2 -> SU(2)_5 | 3 | 6/2/2 | 17/4/6 | 0.4741527626642868 | 0.49173425661265963 | 0.017581493948372828 | 0.5 | 0.5 |
| SU(5)_2 -> SU(2)_5 | 4 | 6/2/2 | 19/6/2 | 0.71144496126056378 | 0.56726533030712811 | -0.14417963095343567 | 0.5 | 0.5 |
| SU(4)_3 -> SU(3)_4 | 0 | 21/7/7 | 78/23/24 | 0.62912947518424411 | 0.53099729239047022 | -0.098132182793773892 | 0.29166666666666669 | 0.29166666666666669 |
| SU(4)_3 -> SU(3)_4 | 1 | 21/7/7 | 72/29/24 | 0.54999224482247333 | 0.56369748042189094 | 0.013705235599417609 | 0.66666666666666663 | 0.33333333333333331 |
| SU(4)_3 -> SU(3)_4 | 2 | 21/7/7 | 88/19/18 | 0.40482768882171222 | 0.49944516575526565 | 0.094617476933553435 | 0.3888888888888889 | 0.3888888888888889 |
| SU(4)_3 -> SU(3)_4 | 3 | 21/7/7 | 80/20/25 | 0.42266746631781488 | 0.44002328845189859 | 0.017355822134083709 | 0.28000000000000003 | 0.28000000000000003 |
| SU(4)_3 -> SU(3)_4 | 4 | 21/7/7 | 75/22/28 | 0.32127436113638785 | 0.46046514845376418 | 0.13919078731737633 | 0.39285714285714285 | 0.39285714285714285 |

| Direction | Certified | Blind | Paired effect | Split-t 95% CI | Positive splits |
|---|---|---|---|---|---|
| SU(5)_2 -> SU(2)_5 | 0.59852765852103762 | 0.61382174098019626 | 0.015294082459158708 | [-0.13935911285974492, 0.16994727777806232] | 3 |
| SU(4)_3 -> SU(3)_4 | 0.46557824725652647 | 0.49892567509465791 | 0.033347427838131438 | [-0.07923608745394257, 0.14593094313020544] | 4 |

Both corrected intervals include zero. The mean advantage is only 0.0153/0.0333 and reverses in some prescribed splits. The five-orbit certified mean 0.4656 is worse than the permitted source-fit constant 0.4040. The mean evaluation-label constant oracles are 0.25/0.33734920634920634; the grouped five-orbit symmetry MAE floor is 0.11453968253968254. These oracle values are not trained baselines or attainable-network guarantees. All negative/poor outcomes are reported. No generalized sample-complexity, symmetry-repaired-target or runtime claim is inferred.

## Manuscript outputs and verification limits

`manuscript/SECTION5_REVISED.tex` is the complete replacement. Compression and transfer now form coherent subsections; original algebraic/alignment tables and all original Section5 labels are retained, the duplicate charged table label is removed, and a new grouped table has its own label. The methods distinguish loss squared from RRMS, flag geometry, Frobenius distance, raw-target symmetry, masks, oracle constants and permitted information.

`SECTION5.patch` applies only the Section5 replacement to the exact named canonical baseline. `SUMMARY_CLAIMS.patch` separately changes only Section5-dependent abstract/introduction/discussion claims and preserves the introduction's reader summaries and contribution structure. `COMBINED.patch` and `CANONICAL_REMEDIATED.tex` provide their composition. A separate Section5-only full source is supplied for review. No rebase to an unidentified live manuscript is claimed.

All three patches were actually applied to fresh copies of the verified baseline and compared byte for byte with the generated sources; the narrow and Section5 patches compose in either disjoint order. All original Section5 labels survive, with one charged-projector table label. A minimal LaTeX syntax harness compiles without errors or overfull boxes. This is not a full manuscript/figure/bibliography build; unrelated preexisting references, labels, author notes and assets remain outside scope. No all-grade neural conformal-block proof, Section4 campaign, denominator stress construction or AppendixD proof campaign was performed.

## Reproduction commands and unresolved artifacts

Use `bash RUN_CHECKS.sh` inside the extracted package to repeat the static checks, saved-score reanalysis, Hardy evaluations, exact alignment enumeration, final prediction scoring, checkpoint symmetry checks and manuscript checks. It performs **no neural training**. `COMMANDS.md` lists individual commands and the explicitly separate training command. The final small checkpoints are included so model/score checks can execute; duplicate initial-run checkpoints and the copied nested evidence ZIP are omitted from the source package. Their identities remain in manifests and the workspace.

Not executable from recovered old artifacts: original optimized compression frame evaluation; original confirmation checkpoint replay; original heldout per-cell/per-arm-per-split score reconstruction; exact historical runtime read logs; pre-result threshold chronology; old full curvature-spectrum inference. Required missing inputs are respectively original Q/predictions, original fitted parameter arrays, original 280-row CSV/checkpoints, contemporaneous manifests/logs, a pre-outcome protocol record, or an actual full Hessian calculation. The package has runnable original source for method inspection, but rerunning original optimization/training would create **new** results and is deliberately not presented as recovering old ones. The stronger associated claims have been narrowed or withdrawn, so no further campaign is required to make the manuscript honest.
