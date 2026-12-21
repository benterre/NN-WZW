"""Generate a reviewable capstone candidate against identified submitted bytes."""
from pathlib import Path
import hashlib,json,difflib,subprocess,tempfile
ROOT=Path(__file__).resolve().parent
BASE=(Path(__file__).resolve().parent / '../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/manuscript')
OUT=ROOT/'manuscript'
original=(BASE/'CANONICAL_UPGRADED.tex').read_text()
section=(BASE/'SECTION5_UPGRADED.tex').read_text()
assert original.count(section)==1
before=section
old='The $161$ equally spaced cross ratios in $[0.1,0.9]$ are partitioned into five contiguous blocks with endpoints $0.1$, $0.26$, $0.42$, $0.58$, $0.74$, $0.9$, assigning boundaries to the left. Fitting uses blocks $0,1$ ($65$ nodes), selection block $3$ ($32$), and final scoring blocks $2,4$ ($64$).'
new='The $161$ equally spaced cross ratios in $[0.1,0.9]$ use the frozen zero-based index blocks $0$--$32$, $33$--$63$, $64$--$96$, $97$--$128$, and $129$--$160$. Fitting uses blocks $0,1$ ($64$ nodes), selection block $3$ ($32$), and final scoring blocks $2,4$ ($65$).'
assert section.count(old)==1;section=section.replace(old,new)
physical=r'''
\paragraph{A null-preserving reference-state alternative.}
An additional finite-grade construction addresses the lift dependence directly.
Let $S_n$ contain the physical reference descendant vectors as its rows, so that
$G_n=S_nS_n^T$. For Ward arrays $C_n,D_n$, their physical Riesz vectors are
$u_n=S_n^TG_n^+C_n$ and $v_n=S_n^TG_n^+D_n$. A linear contraction $T_U$ on
particle/hole excitation Fock space then gives the projected coefficient
$\phi_n[(T_Uv_n)^T(T_Uu_n)]$. Genuine null vectors remain zero under this map.
At grades through two, reference Fock and affine Grams agree within
$2.84\times10^{-14}$ and null residuals after compression are at most
$4.37\times10^{-15}$. The polarization is essential: an ordinary electron-wedge
projection would annihilate the charge-two states in the tested dimensions.
The new window has $36$ electron modes; retaining six hole and six particle
quasiparticle modes gives $360$ excitation states from a $1107$-state reference.
These are different resources from the earlier full-flag experiment.

This defines a grade-diagonal projected reference-state approximation, not a
new affine representation. On a separately declared shorter domain, its grade-two
reference passes the sampled $5\%$ physical-accuracy check. A three-start,
source-to-target pilot in a flavour-preserving radial family returns Hardy-level
accuracy, rather than an adaptive improvement. Arbitrary per-grade projectors
onto the Ward ket-support can instead reproduce fixed-coupling sewing exactly
at ranks at most four or nine; that analytic baseline prevents treating such
unconstrained fixed-observable compression as a learning result. The physical
construction and its neutral pilot are retained separately from the preceding
fixed-lift optimization results.

'''
anchor=r'\subsection{Fusion-label transfer}'
assert section.count(anchor)==1;section=section.replace(anchor,physical+anchor)
last='The new experiments separate correct algebraic identification, predictive performance, observation cost and mode approximation. They establish neither a generic learning advantage from a supplied duality certificate over available representation data nor end-to-end physical-block efficiency. Neural weights and sampled fields are not transferred. The compression conclusions concern the declared finite Galerkin observable and prescribed starts; a direct neural identification of individual conformal blocks remains a separate problem.'
assert section.count(last)==1
conclusion='The experiments separate algebraic identification from learning an unknown preparation. A supplied and a publicly computed fusion map give the same predictions. In the paired-preparation task, the exact relation instead converts measured source information into target predictions for a state-dependent quantity not fixed by metadata. These results concern the limiting operator completion and the declared preparation protocol; direct identification of finite-neural charged correlators with individual blocks and end-to-end physical-block efficiency remain separate questions.'
section=section.replace(last,(OUT/'CAPSTONE_INSERT.tex').read_text()+'\n'+conclusion)
full=original.replace(before,section)
replacements=[
('In the fusion-transfer benchmark, the supplied correspondence matches a source-only algebraic construction, so no additional prediction or target-query advantage is established.',
 'In a controlled paired-preparation task in the certified operator completion, source-trained neural readouts predict unknown preparations in the paired theory with zero target observations and mean held-out RRMS errors below $3\\%$ in both directions. Exact Gaussian estimators are more accurate; no general reduction in total acquisition or computation is established.'),
('Historical blind-alignment improvements do not establish an advantage against this stronger comparator. Sampled Fourier--Berezin weights are not transferred.',
 'Historical blind-alignment improvements do not establish an advantage against this stronger comparator. We therefore also learn an unknown charged-probe preparation, whose actual coefficients are not determined by the public KZ equations. The exact pairing transfers its learned source readout to target observations, with no target observations used in fitting or selection. This controlled state-preparation experiment concerns the limiting operator completion; sampled Fourier--Berezin weights are not transferred.'),
('In the declared public-information regime, a source-only Young-transpose construction and the supplied exact map give identical predictions, so no extra generalization or query saving is established. The interface transfers source predictions under declared algebraic information rather than neural weights or sampled fields; it does not establish a runtime advantage.',
 'In the declared public-information regime, a source-only Young-transpose construction and the supplied exact map give identical predictions. A separate controlled experiment learns unknown paired preparations from source measurements and uses the exact block-space pairing to predict held-out target responses with zero target observations. All ten prescribed neural preparations meet the fixed accuracy criterion. Strong Gaussian estimators remain more accurate, and no universal total-acquisition or runtime advantage is established.'),
('The supplied orbit map does not improve over its computation from available representation data. Together,',
 'The supplied orbit map does not improve over its computation from available representation data. A separate paired-preparation experiment uses the exact block-space pairing to predict an unknown target preparation from a learned source readout, with no target observations. This probes the operator completion rather than direct finite-neural charged correlators. Together,'),
('Finally, we use level--rank duality to transfer predictions of fusion coefficients between paired theories. With protected grouped inputs, supplying the exact map does not improve prediction over the source-only public algebraic construction; the result does not establish an additional target-observation saving.',
 'Finally, we distinguish a fixed fusion-label matching task from learning an unknown probe preparation. Public representation data already determines the former match. In the latter controlled task, a source-trained neural readout predicts held-out paired-theory responses without target observations. The exact pairing supplies the output relation, while the unknown preparation requires data; stronger Gaussian estimators and direct target acquisition remain more accurate.'),
]
for old,new in replacements:
    assert full.count(old)==1,(old[:70],full.count(old))
    full=full.replace(old,new)
outlook=next(line for line in original.splitlines() if line.startswith('The immediate analytical problem is'))
assert full.count(outlook)==1
discussion='The controlled paired-preparation experiment provides a different use of duality from label matching. Public equations determine propagation but not the actual preparation. Learning the latter from source measurements and applying the perfect block-space pairing yields target predictions without target observations in the tested families. This is an incremental target-information benefit conditional on source acquisition, rather than evidence of lower total acquisition cost or neural superiority. Both independent-state and nonlinear preparation-family checks retain this distinction.\n\n'
full=full.replace(outlook,discussion+outlook)
(OUT/'SECTION5_CAPSTONE_CANDIDATE.tex').write_text(section)
(OUT/'CANONICAL_CAPSTONE_CANDIDATE.tex').write_text(full)
patch=''.join(difflib.unified_diff(original.splitlines(keepends=True),full.splitlines(keepends=True),fromfile='a/CANONICAL_UPGRADED.tex',tofile='b/CANONICAL_UPGRADED.tex'))
(OUT/'CAPSTONE_FROM_UPGRADE.patch').write_text(patch)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'CANONICAL_UPGRADED.tex';p.write_bytes((BASE/'CANONICAL_UPGRADED.tex').read_bytes())
    run=subprocess.run(['patch','-s','-p1','-i',str(OUT/'CAPSTONE_FROM_UPGRADE.patch')],cwd=d,capture_output=True,text=True)
    assert run.returncode==0,run.stderr
    assert p.read_bytes()==(OUT/'CANONICAL_CAPSTONE_CANDIDATE.tex').read_bytes()
build=OUT/'syntax_check';build.mkdir(exist_ok=True)
wrapper='\\documentclass{article}\n\\usepackage[margin=0.75in]{geometry}\n\\usepackage{amsmath,amssymb,mathrsfs,booktabs,graphicx}\n\\newcommand{\\mf}[1]{\\mathfrak{#1}}\n\\begin{document}\n\\input{'+str(OUT/'SECTION5_CAPSTONE_CANDIDATE.tex')+'}\n\\end{document}\n'
(build/'check.tex').write_text(wrapper)
run=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=build,capture_output=True,text=True)
if run.returncode==0:
    run=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=build,capture_output=True,text=True)
(build/'stdout.log').write_text(run.stdout+run.stderr)
assert run.returncode==0,run.stdout[-2000:]
assert 'Overfull' not in run.stdout
report={'baseline':str(BASE/'CANONICAL_UPGRADED.tex'),'baseline_sha256':hashlib.sha256((BASE/'CANONICAL_UPGRADED.tex').read_bytes()).hexdigest(),
        'candidate_sha256':hashlib.sha256((OUT/'CANONICAL_CAPSTONE_CANDIDATE.tex').read_bytes()).hexdigest(),
        'patch_byte_composition_verified':True,'unrelated_outlook_preserved':True,
        'section_syntax_harness_returncode':run.returncode,'syntax_harness_overfull_boxes':0,'full_manuscript_build':'NOT_RUN: prior canonical graphic assets missing',
        'scope':'Reviewable capstone candidate; synthetic paired-preparation benchmark explicitly distinguished from native finite-width NNFT observables'}
(OUT/'INTEGRATION_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
