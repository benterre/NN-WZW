"""Compose actual finite-neural realization candidate, preserving both baselines."""
from pathlib import Path
import hashlib,json,difflib,tempfile,subprocess
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'manuscript'
PRIOR=ROOT.parent/'section5_capstone_20261104/manuscript'
UPGRADE=(Path(__file__).resolve().parent / '../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/manuscript')
old=(PRIOR/'CANONICAL_CAPSTONE_CANDIDATE.tex').read_text()
old_section=(PRIOR/'SECTION5_CAPSTONE_CANDIDATE.tex').read_text()
insert=(PRIOR/'CAPSTONE_INSERT.tex').read_text();replacement=(OUT/'REALIZED_PREPARATIONS.tex').read_text()
assert old_section.count(insert)==1 and old.count(old_section)==1
section=old_section.replace(insert,replacement)
old_end='These results concern the limiting operator completion and the declared preparation protocol; direct identification of finite-neural charged correlators with individual blocks and end-to-end physical-block efficiency remain separate questions.'
new_end='The finite-grade angular probe-pair construction realizes the tested preparations in actual Fourier--Berezin correlators. Its accuracy and resource claims are restricted to the stated mode bank, grade, regulator and domain. Identification of the original bare point correlator at all grades and end-to-end physical-block efficiency remain separate questions.'
assert section.count(old_end)==1;section=section.replace(old_end,new_end)
full=old.replace(old_section,section)
changes=[
('In a controlled paired-preparation task in the certified operator completion, source-trained neural readouts predict unknown preparations in the paired theory with zero target observations and mean held-out RRMS errors below $3\\%$ in both directions. Exact Gaussian estimators are more accurate; no general reduction in total acquisition or computation is established.',
 'Explicit charged angular probe-pair readouts realize a finite-grade preparation family in the Fourier--Berezin networks. Source-trained neural readouts predict unknown paired-sector preparations with zero target preparation observations and mean held-out RRMS below $0.4\\%$ for the specified neural observables. Exact source estimators remain stronger, and no general reduction in total acquisition or computation is established.'),
('This controlled state-preparation experiment concerns the limiting operator completion; sampled Fourier--Berezin weights are not transferred.',
 'Explicit angular charged probe-pair polynomials implement this experiment at finite neural width, with supplied grade evolution and a separate KZ accuracy check. The paired sector readouts share the fermionic parent; sampled Fourier--Berezin weights are not transferred.'),
('A separate controlled experiment learns unknown paired preparations from source measurements and uses the exact block-space pairing to predict held-out target responses with zero target observations. All ten prescribed neural preparations meet the fixed accuracy criterion. Strong Gaussian estimators remain more accurate, and no universal total-acquisition or runtime advantage is established.',
 'A separate experiment realizes unknown preparations as actual finite-neural angular charged probe-pair readouts. Source observations determine their transfer to paired-sector expectations without measurements of the unknown target preparations. All ten prescribed neural fits meet the fixed native-observable accuracy criterion. Exact source estimators are more accurate, and no universal total-acquisition or runtime advantage is established.'),
('A separate paired-preparation experiment uses the exact block-space pairing to predict an unknown target preparation from a learned source readout, with no target observations. This probes the operator completion rather than direct finite-neural charged correlators.',
 'A separate paired-preparation experiment constructs actual charged angular probe-pair polynomials in the finite neural fields. Their source measurements permit prediction of the unknown paired target preparations. The measured correlators include finite-width frequency collisions; their finite-grade KZ error is reported separately. The original bare pointwise and all-grade block identification remains open.'),
('In the latter controlled task, a source-trained neural readout predicts held-out paired-theory responses without target observations. The exact pairing supplies the output relation, while the unknown preparation requires data; stronger Gaussian estimators and direct target acquisition remain more accurate.',
 'In the latter task, explicit finite-neural charged probe-pair readouts realize a two-direction preparation family, and source-trained networks predict unknown paired-sector expectations without target preparation observations. The exact preparation relation and basis operators are supplied, while the unknown preparation requires data. Exact source estimators are stronger, and equal-count direct target acquisition is competitive.'),
('The controlled paired-preparation experiment provides a different use of duality from label matching. Public equations determine propagation but not the actual preparation. Learning the latter from source measurements and applying the perfect block-space pairing yields target predictions without target observations in the tested families. This is an incremental target-information benefit conditional on source acquisition, rather than evidence of lower total acquisition cost or neural superiority. Both independent-state and nonlinear preparation-family checks retain this distinction.',
 'The charged probe-pair experiment provides a different use of duality from label matching. Actual finite Fourier--Berezin angular polynomials realize the tested preparation readouts, with full frequency expectations rather than Gaussianized mean-kernel contractions. Public response operators do not determine the unknown preparation map; learning it through source observations supplies paired target predictions. The construction is a finite-grade angular sewing readout with explicit approximation errors. It does not imply an exact finite-width WZW theory or an all-grade identity for the bare point correlator. The acquisition benefit is conditional on source information, with no neural-specific or total-cost advantage established.')
]
for a,b in changes:
    assert full.count(a)==1,(a[:60],full.count(a));full=full.replace(a,b)
outlook=next(line for line in old.splitlines() if line.startswith('The immediate analytical problem is'))
assert outlook in full
(OUT/'SECTION5_FINITE_NEURAL_CANDIDATE.tex').write_text(section)
(OUT/'CANONICAL_FINITE_NEURAL_CANDIDATE.tex').write_text(full)
checks=[]
for base,name in [(PRIOR/'CANONICAL_CAPSTONE_CANDIDATE.tex','FROM_CAPSTONE_CANDIDATE.patch'),(UPGRADE/'CANONICAL_UPGRADED.tex','FROM_UPGRADE_RELEASE.patch')]:
    before=base.read_text();target=base.name
    patch=''.join(difflib.unified_diff(before.splitlines(keepends=True),full.splitlines(keepends=True),fromfile='a/'+target,tofile='b/'+target))
    (OUT/name).write_text(patch)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/target;p.write_bytes(base.read_bytes())
        proc=subprocess.run(['patch','-s','-p1','-i',str(OUT/name)],cwd=d,capture_output=True,text=True)
        assert proc.returncode==0,proc.stderr
        assert p.read_bytes()==(OUT/'CANONICAL_FINITE_NEURAL_CANDIDATE.tex').read_bytes()
    checks.append({'patch':name,'baseline':str(base),'baseline_sha256':hashlib.sha256(base.read_bytes()).hexdigest(),'byte_composition':True})
build=OUT/'syntax';build.mkdir(exist_ok=True)
wrapper='\\documentclass{article}\n\\usepackage[margin=.75in]{geometry}\n\\usepackage{amsmath,amssymb,mathrsfs,booktabs,graphicx}\n\\newcommand{\\mf}[1]{\\mathfrak{#1}}\n\\begin{document}\n\\input{'+str(OUT/'SECTION5_FINITE_NEURAL_CANDIDATE.tex')+'}\n\\end{document}\n'
(build/'check.tex').write_text(wrapper)
for _ in range(2):
    proc=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=build,capture_output=True,text=True)
    assert proc.returncode==0,proc.stdout[-3000:]
(build/'stdout.log').write_text(proc.stdout+proc.stderr)
assert 'Overfull' not in proc.stdout
record={'patches':checks,'section_syntax_returncode':proc.returncode,'overfull_boxes':0,
        'outlook_preserved':True,'full_manuscript_build':'NOT_RUN: original graphic assets remain missing',
        'scope':'Actual finite-grade angular neural charged probe-pair readouts; original barepoint/allgrade question remains open'}
(OUT/'INTEGRATION_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
