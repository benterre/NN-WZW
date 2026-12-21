from paths import *
import re,difflib
M=ROOT/'manuscript';original=ROOT/'inputs/upgrade_packet/snapshots/ORIGINAL_CANONICAL_DRAFT_20261104.tex';text=original.read_text();assert sha(original)=='2b5e542c2e650aa00b748e60a80e7fa8b0a897dad09501ce2094ec0c4bfd7219';lines=text.splitlines(keepends=True);old=''.join(lines[1487:1706]);tpl=(M/'SECTION5_TEMPLATE.tex').read_text();cs=json.loads((ROOT/'scoring/compression_summary.json').read_text());ts=json.loads((ROOT/'scoring/transfer_summary.json').read_text());ledger=json.loads((ROOT/'CLAIM_LEDGER.json').read_text())
def number(x):return f'{x:.4f}' if abs(x)<100 else f'{x:.3g}'
def condition(tag):
 name,rank=tag.split('_m');return ('$SU(2)_3$' if name=='su2_3' else '$SU(3)_2$')+' $('+rank.replace('+',',')+')$'
compression_rows='\n'.join(condition(r['configuration'])+' & '+' & '.join(number(v) for v in [r['Hardy'],r['Random_mean'],r['Direct']['mean'],r['Neural']['mean'],r['Proxy_mean']])+r' \\' for r in cs)
transfer_rows=[]
for q in [3,5]:
 by={r['arm']:r for r in ts if r['Q']==q};transfer_rows.append(str(q)+' & '+' & '.join(number(by[a]['mean_group_MAE']) for a in ['Exact','Blind','Wrong','SourceKernel','SourceMedian','S3Control'])+r' \\')
passed=[r['configuration'] for r in cs if any(r['C1_finite_seed_gate'].values())];neural=[r['configuration'] for r in cs if r['C2_finite_seed_gate']]
adapt=('Both D and N meet this criterion at '+', '.join(condition(p) for p in passed)+', while the other three conditions do not.' if len(passed)==2 else 'The passing conditions are '+', '.join(condition(p) for p in passed)+'.')
neu='No condition meets that neural-value criterion.' if not neural else 'It is met at '+', '.join(condition(p) for p in neural)+'.'
physical='The finite reference has truncation test RRMS '+number(cs[0]['reference_truncation_test_RRMS'])+' for $SU(2)_3$ and '+number(cs[-1]['reference_truncation_test_RRMS'])+' for $SU(3)_2$. The physical-accuracy prerequisite fails, and no end-to-end physical-block cost advantage is established.'
query='Neither direction reaches the frozen risk criterion within the tested budgets; both query-complexity curves are right-censored.'
transfer='The three-orbit neural predictor is worse than the source kernel and median baselines; the five-orbit predictor has a lower reported mean error than both. Correcting symmetry removes a forced approximation restriction, but does not itself guarantee better generalization: the matched $S_3$ control has lower mean error in both directions.'
# Keep the two exact count tables in the main text, with corrected alignment quantifiers.
cap=old[old.index('\\begin{table}',old.index('\\paragraph{Algebraic counts')):];cap=cap[:cap.index('\\end{table}')+len('\\end{table}')]
a=old.index('\\label{tab:finite_level_rank_capacity}');align=old[old.index('\\begin{table}',a):];align=align[:align.index('\\end{table}')+len('\\end{table}')]
align=align.replace('minimum number of target fusion entries required to identify a class','minimum for the particular true alignment, not a global separating-set minimum').replace('and classes counts','and the column headed classes counts').replace('The last column reports the separately computed $95\\%$ success threshold for randomly observed target entries.','The last column conditions on that fixed true alignment: nonadaptive uniformly sampled subsets without replacement, exact enumeration below $400000$ subsets or $20000$ samples, with the first budget whose normal-approximation lower $95\\%$ bound reaches $0.95$. These mathematical budgets are separate from S5-T2 predictive query costs.')
values={'@@COMPRESSION_ROWS@@':compression_rows,'@@TRANSFER_ROWS@@':'\n'.join(transfer_rows),'@@ADAPTIVE_SENTENCE@@':adapt,'@@NEURAL_SENTENCE@@':neu,'@@PHYSICAL_SENTENCE@@':physical,'@@TRANSFER_SENTENCE@@':transfer,'@@QUERY_SENTENCE@@':query,'@@CAPACITY_TABLE@@':cap,'@@ALIGNMENT_TABLE@@':align}
for a,b in values.items():tpl=tpl.replace(a,b)
assert '@@' not in tpl
(M/'SECTION5_UPGRADED.tex').write_text(tpl)
# Numerical methods appendix: formulas and complete per-condition secondary metrics.
methods=r'''\section{Methods for the finite-resource experiments}
\label{app:s5_upgrade_methods}

The S5-T2 group universes are sorted unordered multisets, including multiplicities. The calibration pool is selected without fusion responses: the all-distinct multiset for $Q=3$, and seven groups from a fixed permutation with seed $440211+Q$ for $Q=5$. Partition permutations use \texttt{default\_rng}$(52100+s)$, $s=0,\ldots,29$. Teacher selection groups are carved from target fitting groups, keeping all true target selection/test/calibration counterparts out of labelled source fitting and selection. Teacher and student initialization seeds are $710000+100s+i$ and $910000+100s+i$, $i=0,\ldots,4$. Primary features are centered/scaled over distinct primaries occurring in fitting groups; scale below $10^{-12}$ is set to one. The encoder is averaged over orbit representatives before the triple head. Each ordered triple in a multiset of size $n_g$ has fitting weight $1/(|\mathcal G|n_g)$, giving equal group weight.

The non-neural source predictor averages $32$ fixed cosine random features over each orbit (seed $4152026$), uses the same input-pair sum/product and distinguished output map, and fits a Gaussian-kernel ridge model. The kernel scale is the median positive mean-square fitting-feature distance and the ridge is $0.01$ with the same group weights. It receives no target coefficients. The source median minimizes the corresponding weighted source fitting absolute loss. These are permitted fitted baselines, unlike an evaluation-label median oracle.

All numerical initialization, relabeling, partition and query identities are in the release. The primary uncertainty calculation averages relabelings and initializations within partition, then uses $10000$ paired partition resamples (seed $609401$) and a simultaneous maximum-deviation bound for the prespecified contrasts and risks. It describes the frozen partition mechanism on fixed tensors, not new independent semantic or physical data. Group out-of-fold errors and all reuse counts are given separately. An identical E/S selected state is an algebraic/software identity; it does not require or establish statistical equivalence of two independently trained methods.

For real S5-C2 coordinates, the common flag chart has $m_-m_++m(48-m)$ parameters: every skew block between sea, particle and unused coordinates is represented. The quotient of the compact orthogonal group with its normal metric admits horizontal minimizing geodesics, giving the common exponential image; the coordinates are nonunique and can have cut-locus singularities. D and N have exactly the same image because N's unconstrained output bias can emit any D coordinate. Their parameter metrics and optimization trajectories can differ. Both use prescribed generator Frobenius norm $0.2$, with seed $9200+i$; random flags use Haar QR with seed $55200+i$.

If a reduced basis changes from $L$ to $LR$, its reference metric and compressed Gram transform by congruence, and both covectors by $R^T$. Whitening with the transformed reference metric makes the declared soft inverse covariant. This is tested for nonorthogonal changes, in addition to within-block flag gauge rotations. A separate complex-symmetric fixture uses transpose-bilinear sewing and detects replacing it by a conjugate-Hermitian contraction. In the actual real family these distinctions are fixed by the supplied Ward conventions; raw complex components are checked before taking real arrays.

Reference null vectors can acquire nonzero compressed state norms and overlaps, so the fixed lift is part of the Galerkin functional. Raw primary norm, reduced spectra, null overlaps, lift sensitivity and affine residuals are retained; no Q-dependent rank cut or fitted output/channel adapter removes difficult directions. The structure diagnostic uses a worst max-entry relative mixed-mode commutator defect, skipping denominators below $10^{-12}$. The separate central check compares the polarized Schwinger trace with $-Kp\operatorname{tr}(t^at^b)$ and reports nonzero reference denominators and skipped cases. Exact full retained-Fock CAR is distinguished from the finite numerical excitation window.

\begin{table}[t]\centering\small
\begin{tabular}{lrrr}\toprule
condition & reference/KZ & D/KZ mean & N/KZ mean\\\midrule
@@PHYSICAL_ROWS@@
\bottomrule\end{tabular}
\caption{Total final-block RRMS against independent KZ series, separate from compression error against the finite Galerkin reference. The low-grade reference is not an accurate physical block near the right endpoint.}
\label{tab:s5c2_physical_errors}
\end{table}

\begin{table}[t]\centering\small
\begin{tabular}{lrr}\toprule
$Q$ & E/S ordered-triple MAE & kernel ordered-triple MAE\\\midrule
@@ORDERED_ROWS@@
\bottomrule\end{tabular}
\caption{Secondary equal-ordered-triple scoring on the same S5-T2 cases. These values have a different estimand from equal-multiset-group MAE.}
\label{tab:s5t2_ordered_errors}
\end{table}

Every selected model/frame, optimizer state for compression, prediction, query prefix and failure is retained with hashes. Clean-process self-replay reconstructs neural outputs independently with NumPy, compression frames with SciPy, reduced contractions independently, and errors with separate metric code. This is self-reproduction; independent collaborator reproduction remains pending. Compression wall and CPU timings cover setup, tuning, all starts, selection, final evaluation and replay; selected artifact sizes are retained. Transfer worker wall times are retained, but training CPU and per-fit peak memory were not collected. No transfer efficiency claim is made. A reduced rank or parameter count alone is not a speedup; the same polynomial caching convention is used for reference and compressed queries.
'''
cells=json.loads((ROOT/'scoring/compression_cells.json').read_text());physical_rows=[]
for r in cs:
 cfg=r['configuration'];average=lambda a:sum(x['total_physical_test_RRMS'] for x in cells if x['configuration']==cfg and x['arm']==a)/5
 physical_rows.append(condition(cfg)+' & '+' & '.join(number(v) for v in [r['reference_truncation_test_RRMS'],average('D'),average('N')])+r' \\')
ordered=[]
for q in [3,5]:
 d={r['arm']:r for r in ts if r['Q']==q};ordered.append(str(q)+' & '+number(d['Exact']['mean_ordered_MAE'])+' & '+number(d['SourceKernel']['mean_ordered_MAE'])+r' \\')
methods=methods.replace('@@PHYSICAL_ROWS@@','\n'.join(physical_rows)).replace('@@ORDERED_ROWS@@','\n'.join(ordered));(M/'METHODS_APPENDIX.tex').write_text(methods)
sectionfull=text.replace(old,tpl,1).replace('\\bibliographystyle{JHEP}',methods+'\n\\bibliographystyle{JHEP}',1)
# Only sentence replacements in dependent prose. Avoid paragraph deletion or blanket geometry rewrites.
summary=text
replacements=[
('Finite-mode compression further reveals differences in approximation efficiency, while exact level-rank information improves prediction on previously unseen fusion triples and reduces target-label calibration.','Matched polarized-flag optimization improves a specified finite Galerkin approximation in two tested conditions. In the fusion-transfer benchmark, the supplied correspondence matches a source-only algebraic construction, so no additional prediction or target-query advantage is established.'),
('Compression can therefore improve a chosen conformal-block approximation without producing a finite-rank WZW model.','Compression is tested through an explicitly fixed-lift Galerkin sewing approximation, without producing a finite-rank WZW model.'),
('In the tested $\\mf{su}(2)_3\\leftrightarrow \\mf{su}(3)_2$ charged-block problems, adapted subspaces improve on generic projections, while a learned orthogonal projector parameterization does not establish a systematic advantage over direct Grassmann-manifold optimization.','Matched real polarized-flag experiments give adaptive improvements in two of five declared finite conditions, while the tested neural overparameterization does not establish added value over direct optimization of the same flag.'),
('For two of the four pairs studied, level--rank duality improves predictions of fusion coefficients without requiring known fusion values from the second theory. The average errors decrease by $0.1704$ and $0.1394$ compared with matching the theories\' labels without using duality.  The experiments show how algebraic correspondence improves prediction across paired sets of fusion-labels; sampled Fourier--Berezin weights and total runtime were outside this transfer comparison.','For the two prediction directions, a new grouped experiment protects target test classes and their true source counterparts. Public representation data and the available Young-transpose construction already determine the match, so receiving the correspondence gives no added accuracy over that source-only construction. Historical blind-alignment improvements do not establish an advantage against this stronger comparator. Sampled Fourier--Berezin weights are not transferred.'),
('Adapted mode subspaces improve selected charged-block approximations relative to generic projections, while the tested neural projector parameterizations do not establish a systematic advantage over direct Grassmannian optimization.','A fixed-lift reference-reduced Galerkin readout and matched polarized-flag families permit a reproducible comparison. Adaptation passes the declared finite-seed gate in two conditions; the neural parameterization does not pass the separate added-value gate.'),
('A predictor trained on the source theory\'s fusion data supplies training targets for the paired theory, allowing prediction on previously unseen orbit triples without observing exact target fusion labels. In both tested directions, the certified correspondence improves prediction relative to an arbitrary alignment of the labels.','A capability-separated grouped benchmark tests source-trained fusion predictions with a repaired input-pair-invariant model. In the declared public-information regime, a source-only Young-transpose construction and the supplied exact map give identical predictions, so no extra generalization or query saving is established.'),
('We then use these structures to study finite-mode approximations and show that level--rank duality improves predictions of fusion coefficients across paired theories.','We then test fixed-lift finite-mode approximation and fusion prediction under protected grouped partitions. The supplied orbit map does not improve over its computation from available representation data.'),
('and that choosing suitable subspaces of fermionic modes improves the approximation of selected observables.','and that adapted polarized subspaces improve the declared finite Galerkin approximation in specified conditions.'),
('In the tested examples, this improves predictions on previously unseen data without requiring known fusion coefficients from the target theory.','With protected grouped inputs, supplying the exact map does not improve prediction over the source-only public algebraic construction; the result does not establish an additional target-observation saving.'),
('Isometric reduction of the one-particle mode space preserves the retained canonical anticommutation relations, but excursions outside the chosen subspace obstruct preservation of the current commutators and affine central term.','Isometric mode reduction preserves full retained-Fock CAR but generally changes current commutators; the affine central term is checked separately through polarized normal ordering.'),
('The experiments optimize finite-rank approximations to declared operator-sewn or affine/KZ observables.  Adapted subspaces can improve those approximations, but the tested learned projector parameterization does not outperform direct Grassmannian optimization consistently.','The new experiments optimize a fixed-lift reference-reduced Galerkin sewing observable and report its separate physical truncation error. Adapted flags meet the finite-seed improvement criterion in two conditions; the tested neural parameterization does not establish added value over the same directly optimized flag.'),
('The transfer study uses level--rank duality as exact information about cominimal labels and fusion constraints.','The transfer study separates supplied correspondence, public representation data, observed coefficients and evaluation labels for simple-current orbit fusion.'),
('For the two pairs meeting the predeclared source-prediction accuracy criterion, the certified correspondence requires no target fusion observations to identify the label match and improves prediction on previously unseen orbit triples compared with matching labels by their arbitrary indices. A generic method attains comparable calibration-excluded accuracy once it has observed enough target fusion entries to recover the alignment. The demonstrated gain concerns algebraic side information and zero-label transfer; end-to-end runtime and neural-weight transfer were outside the experimental protocol.','In the new protected grouped experiments, the public Young-transpose construction already supplies the exact map, and matches the predictions obtained by receiving it. The comparison is not between possessing duality knowledge and its absence. The complete honest query curves therefore establish no additional observation saving against the strongest source-only comparator. Historical ordered-triple and privileged-query results remain controls, not the new primary evidence. Neural weights are not transferred, and no end-to-end physical-block cost advantage is established.'),
('The primitive fermion channel count remains','The number of elementary fermionic channels remains')]
for a,b in replacements:
 assert a in summary,a[:100];summary=summary.replace(a,b)
# Remove stale commented Section5-dependent claims as well, preserving reader-summary paragraphs.
summary=summary.replace('In the transfer tests, exact fusion data supply a semantic alignment and improve prediction on unseen triples with zero exact target fusion labels.','In the new transfer test, Exact matches the source-only public construction under the declared information regime.')
# This deprecated commented narrative is not primary evidence; replace only its claim sequence.
summary=re.sub(r'%In the two pairs meeting the source-prediction accuracy criterion fixed before transfer testing[^\n]*','% Historical calibration-excluded and ordered-triple results are retained as controls in Section 5.',summary)
summary=summary.replace('The benefit is the transfer of algebraic information, rather than neural weights or sampled field configurations, and does not imply a general reduction in end-to-end computational cost.', 'The interface transfers source predictions under declared algebraic information rather than neural weights or sampled fields; it does not establish a runtime advantage.')
# Original final analytical outlook must survive byte for byte.
outlook=next(line for line in text.splitlines() if line.startswith('The immediate analytical problem is'))
assert outlook in summary
assert old in summary
combined=summary.replace(old,tpl,1).replace('\\bibliographystyle{JHEP}',methods+'\n\\bibliographystyle{JHEP}',1)
(M/'CANONICAL_SECTION5_AND_METHODS_ONLY.tex').write_text(sectionfull);(M/'CANONICAL_UPGRADED.tex').write_text(combined)
def patch(a,b,name,base='CANONICAL_DRAFT_20261104.tex'):
 (M/name).write_text(''.join(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),fromfile='a/'+base,tofile='b/'+base)))
patch(text,sectionfull,'SECTION5_AND_METHODS.patch');patch(text,summary,'DEPENDENT_CLAIMS.patch');patch(text,combined,'COMBINED.patch')
candidate=ROOT/'inputs/upgrade_packet/snapshots/REMEDIATED_CANDIDATE_WITH_KNOWN_INTEGRATION_ISSUES.tex';patch(candidate.read_text(),combined,'REBASE_FROM_UNAPPROVED_CANDIDATE.patch',candidate.name)
dump(M/'BASELINES.json',{'original':{'path':str(original.relative_to(ROOT)),'sha256':sha(original)},'unapproved_candidate':{'path':str(candidate.relative_to(ROOT)),'sha256':sha(candidate),'status':'not an approved final manuscript; rebase restores original unrelated outlook'},'preserved_outlook_sha256':hashlib.sha256(outlook.encode()).hexdigest(),'both_reader_summaries_repaired':True,'Section5_label_policy':'all original unique labels retained; duplicate charged label removed; legacy transfer labels mark a historical-control table'})
print('Section 5 and methods generated; outlook preserved')
