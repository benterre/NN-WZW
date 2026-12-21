"""Compose a scoped crown candidate and reviewable byte-checked patches."""
from pathlib import Path
import hashlib,json,difflib,tempfile,subprocess,shutil

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'manuscript'
PREVIOUS=ROOT.parent/'section5_finite_neural_20261104/manuscript'
old=(PREVIOUS/'CANONICAL_FINITE_NEURAL_CANDIDATE.tex').read_text()
old_section=(PREVIOUS/'SECTION5_FINITE_NEURAL_CANDIDATE.tex').read_text()
old_insert=(PREVIOUS/'REALIZED_PREPARATIONS.tex').read_text()
assert old.count(old_section)==1 and old_section.count(old_insert)==1
prefix=old_insert.split('\\paragraph{Finite-width expectation and physical accuracy.}')[0]
prefix=prefix.split('At $L=131072$')[0]
prefix += 'The following tests refine this charged probe-pair family and separately construct a pure charged preparation.\n\n'
results=(OUT/'CROWN_RESULTS.tex').read_text()
d4=json.loads((ROOT/'continuum/GRADE4_RESULTS.json').read_text())
for name,label in [('su2_3','A'),('su3_2','B')]:
    row=next(r for r in d4['rows'] if r['side']==name and r['depth']==2)
    results=results.replace('@@D2MAX'+label+'@@',f"{100*row['max_node_relative']:.3f}")
assert '@@' not in results
new_insert=prefix+results
(OUT/'CROWN_PREPARATIONS.tex').write_text(new_insert)
section=old_section.replace(old_insert,new_insert)
closing='The experiments separate algebraic identification from learning an unknown preparation.'
section=section[:section.index(closing)]+('The experiments separate algebraic identification from learning an unknown preparation. A supplied fusion map and its public computation give the same labels. For charged preparations, the pairing instead transfers measured information about an unknown state. Actual finite-neural probe-pair and pure radial families realize this task, with explicit physical approximation and resource limits.\n')
full=old.replace(old_section,section)
changes=[
('Source-trained neural readouts predict unknown paired-sector preparations with zero target preparation observations and mean held-out RRMS below $0.4\\%$ for the specified neural observables.',
 'Without refitting, source-trained neural readouts predict refined paired-sector preparations with zero target preparation observations and mean RRMS below $0.5\\%$ against full KZ transport in both directions. A separate pure charged-probe construction supports nonlinear preparation transfer with and without instrument noise. Controlled fixed-grade limits and an explicit descendant-tail bound specify an angular approximation sequence.'),
('Whether these more general probes recover both WZW blocks remains open.',
 'Section~\\ref{sec:duality_preparation_learning} constructs such angular charged preparation readouts and tests controlled approximations of both channels. This does not identify the original bare pointwise charge-six functional with an individual block.'),
('Recovering individual WZW blocks directly from neural correlators at all grades remains open. This requires charge-balancing probes beyond the local $SU(6)$-invariant family, compatible descendant null quotients, and convergence of the composite correlators. The finite-width corrections derived above concern the parent neural correlators; their effect on individual WZW blocks has not been established.',
 'Section~\\ref{sec:duality_preparation_learning} and Appendix~\\ref{app:crown_controlled_preparations} supply explicit charged angular probe families, physical null descent and controlled fixed-grade width/regulator limits. With specified compatible affine Ward data, a descendant-tail bound gives an angular approximation sequence for the selected blocks. This uses the stated sewing input; a direct identification of the original bare pointwise charge-six functional is separate.'),
('The original bare pointwise and all-grade block identification remains open.',
 'Controlled angular approximations use specified Ward/sewing data; the original bare pointwise identity is separate.'),
('A direct neural realization of individual conformal blocks remains open: it requires mode-resolved, charge-balanced probes that distinguish the transported channels, controlled composite limits, and compatible null quotients.',
 'The charged angular construction now supplies mode-resolved probe families, compatible physical null descent and a controlled approximation sequence with specified affine Ward input. Exact finite-cutoff bare-point conformal blocks remain outside this construction.'),
('The construction is a finite-grade angular sewing readout with explicit approximation errors.',
 'The construction has compatible grade-three and grade-four physical realizations, explicit width/regulator errors, a pure coherent charged alternative and an ordered approximation theorem.'),
('The immediate analytical problem is to connect finite-neural charged correlators to individual WZW conformal blocks. This requires a sufficiently rich family of charged probes, identification of their continuum descendant couplings and null-state quotients, and control of the width, regulator and grade limits used in sewing.',
 'The remaining analytical problem is to identify bare point correlators or primary-field probes without inserting the specified affine Ward/sewing data. The present angular construction supplies rich charged preparations and a controlled approximation sequence under that explicit input, while the finite-regulator holomorphy obstruction explains why an exact bare-point identity cannot hold in the tested class.'),
('The necessary all-grade normalization and null-kernel statements are not yet established.',
 'For the original bare pointwise charge-six functional, the necessary all-grade normalization and null-kernel identification remain unestablished. Appendix~\\ref{app:crown_controlled_preparations} gives a separate angular-polynomial approximation theorem using specified physical Ward/sewing data.')]
for before,after in changes:
    assert full.count(before)==1,(before[:60],full.count(before));full=full.replace(before,after)
appendix=('\\section{Controlled charged preparations and approximation limits}\n'
          '\\label{app:crown_controlled_preparations}\n'
          +(ROOT/'audit/ORDERED_LIMIT_AND_TAIL.tex').read_text()+'\n'
          +(ROOT/'theory/POINTWISE_HOLOMORPHY_OBSTRUCTION.tex').read_text()+'\n')
appendix += r'''
\paragraph{The actual shared-bank pairing.}
For the grade-two study at its original regulator, we also evaluated the
shared-bank expectation
\[
 \mathbb E[f(x)A_L(x)^TPB_L(x)].
\]
The same frequency bank is used on both sides.
This requires degree-twelve moments, rather than multiplying the two means.
At $L=131072$ the RRMS defect is $5.249\%$, compared with $5.373\%$ for the
product of means. The single-bank joint response fluctuation at $x_0$ is
$3.633\%$ RMS relative to its mean. These distinct quantities are not flatness
or concentration certificates for an individual block.

The exact collision recurrence distinguishes one slot of a monomial with
multi-index $n$. Summing its same-feature block $b$, including that slot,
gives
\[
 M_n(L)=\sum_{b\ni i}\binom{n-e_i}{b-e_i}\mu_b
 L^{1-|b|}(1-L^{-1})^{|n|-|b|}M_{n-b}(L-1).
\]
Conjugate modes reverse their angular harmonics. An independent multivariate
exponential-generating-function calculation verifies every delivered pairing
and covariance exponent; direct frequency Monte Carlo checks are retained.
The release documents a corrected missing elementary radial factor in an
initial Monte Carlo verifier. The production collision formula was unchanged.
'''
appendix=appendix.replace('KnizhnikZamolodchikov1984','Knizhnik:1984nr')
(OUT/'CROWN_TECHNICAL_APPENDIX.tex').write_text(appendix)
assert full.count('\\bibliographystyle{JHEP}')==1
full=full.replace('\\bibliographystyle{JHEP}',appendix+'\n\\bibliographystyle{JHEP}')
full=full.replace('NNWZW_RELATED_WORK_realdata_v1_2026-09-11}',
                  'NNWZW_RELATED_WORK_realdata_v1_2026-09-11,CROWN_REFERENCES}')
references=(ROOT/'audit/ORDERED_LIMIT_REFERENCES.bib').read_text()
# The original manuscript already cites KZ under its existing key.
references=references[references.index('@incollection{TsuchiyaKanie1988'):]
(OUT/'CROWN_REFERENCES.bib').write_text(references)
(OUT/'SECTION5_CROWN_CANDIDATE.tex').write_text(section)
target=OUT/'CANONICAL_CROWN_CANDIDATE.tex';target.write_text(full)
baselines=OUT/'baselines';baselines.mkdir(exist_ok=True)
checks=[]
for baseline,name in [(PREVIOUS/'CANONICAL_FINITE_NEURAL_CANDIDATE.tex','FROM_FINITE_NEURAL_RELEASE.patch'),
                      (ROOT.parent/'section5_finite_neural_20261104/inputs/manuscript_baselines/CANONICAL_UPGRADED.tex','FROM_UPGRADE_RELEASE.patch')]:
    stored=baselines/baseline.name;shutil.copyfile(baseline,stored)
    patch=''.join(difflib.unified_diff(baseline.read_text().splitlines(keepends=True),full.splitlines(keepends=True),
                                     fromfile='a/'+baseline.name,tofile='b/'+baseline.name))
    (OUT/name).write_text(patch)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/baseline.name;p.write_bytes(baseline.read_bytes())
        result=subprocess.run(['patch','-s','-p1','-i',str(OUT/name)],cwd=tmp,capture_output=True,text=True)
        assert result.returncode==0,result.stderr;assert p.read_bytes()==target.read_bytes()
    checks.append({'patch':name,'baseline':str(stored.relative_to(ROOT)),
                   'baseline_sha256':hashlib.sha256(stored.read_bytes()).hexdigest(),'byte_composition':True})
syntax=OUT/'syntax';syntax.mkdir(exist_ok=True)
wrapper=r'''\documentclass{article}
\usepackage[margin=.75in]{geometry}
\usepackage{amsmath,amssymb,mathrsfs,booktabs,graphicx}
\newcommand{\mf}[1]{\mathfrak{#1}}
\begin{document}
'''+section+'\n'+appendix+'\n\\end{document}\n'
(syntax/'check.tex').write_text(wrapper)
for _ in range(2):
    p=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=syntax,capture_output=True,text=True)
    assert p.returncode==0,p.stdout[-4000:]
(syntax/'stdout.log').write_text(p.stdout+p.stderr)
overfull=p.stdout.count('Overfull')
assert overfull==0,p.stdout
record={'target':'manuscript/'+target.name,'target_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'patches':checks,'section_and_appendix_syntax_returncode':0,'overfull_boxes':overfull,
        'related_changes':'Abstract, affected reader summary, Section3 boundary, discussion and appendix interface updated',
        'unrelated_cost_outlook_preserved': 'On the finite-resource side, the natural next step is a cost-aware comparison' in full,
        'full_manuscript_build':'NOT_RUN missing original graphic/bibliography assets',
        'bibliography_addition':'manuscript/CROWN_REFERENCES.bib',
        'scope':'Controlled angular charged preparations with specified Ward/sewing input, not exact finite-cutoff barepoint blocks'}
(OUT/'INTEGRATION_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
