from paths import *
import tempfile,subprocess,re,collections,shutil
M=ROOT/'manuscript';base=ROOT/'inputs/upgrade_packet/snapshots/ORIGINAL_CANONICAL_DRAFT_20261104.tex';candidate=ROOT/'inputs/upgrade_packet/snapshots/REMEDIATED_CANDIDATE_WITH_KNOWN_INTEGRATION_ISSUES.tex';checks=[]
for patches,source,expected in [(['SECTION5_AND_METHODS.patch'],base,M/'CANONICAL_SECTION5_AND_METHODS_ONLY.tex'),(['COMBINED.patch'],base,M/'CANONICAL_UPGRADED.tex'),(['DEPENDENT_CLAIMS.patch','SECTION5_AND_METHODS.patch'],base,M/'CANONICAL_UPGRADED.tex'),(['SECTION5_AND_METHODS.patch','DEPENDENT_CLAIMS.patch'],base,M/'CANONICAL_UPGRADED.tex'),(['REBASE_FROM_UNAPPROVED_CANDIDATE.patch'],candidate,M/'CANONICAL_UPGRADED.tex')]:
 with tempfile.TemporaryDirectory() as d:
  filename='CANONICAL_DRAFT_20261104.tex' if source==base else candidate.name;p=Path(d)/filename;p.write_bytes(source.read_bytes())
  for patch in patches:
   cmd=subprocess.run(['patch','-s','-p1','-i',str(M/patch)],cwd=d,capture_output=True,text=True);assert cmd.returncode==0,(patch,cmd.stdout,cmd.stderr)
  assert p.read_bytes()==expected.read_bytes();checks.append({'patch_order':patches,'baseline_sha256':sha(source),'byte_composition_matches':True})
def active(s):return re.sub(r'(?<!\\)%[^\n]*','',s)
def labels(s):return re.findall(r'\\label\{([^}]+)\}',active(s))
original=base.read_text();full=(M/'CANONICAL_UPGRADED.tex').read_text();old=''.join(original.splitlines(keepends=True)[1487:1706]);section=(M/'SECTION5_UPGRADED.tex').read_text();assert set(labels(old))<=set(labels(section));assert labels(section).count('tab:charged_projector_fits')==1
new_duplicates={k:v for k,v in collections.Counter(labels(full)).items() if v>1};old_duplicates={k:v for k,v in collections.Counter(labels(original)).items() if v>1};assert all(k in old_duplicates and v<=old_duplicates[k] for k,v in new_duplicates.items())
outlook=next(l for l in original.splitlines() if l.startswith('The immediate analytical problem is'));assert outlook in full
# Both active reader summaries retain their structure but contain no withdrawn claim.
for title,nexttitle in [('For physics readers.','For machine learning readers.'),('For machine learning readers.','The remainder of the paper')]:
 a=active(full).index('\\paragraph{'+title+'}');b=active(full).index(nexttitle,a+len(title));p=active(full)[a:b];assert not re.search(r'(duality improves predictions|this improves predictions on previously unseen)',p)
assert len(re.findall(r'\\item \\textbf\{',full[:full.index('\\section{Finite-resource')]))==len(re.findall(r'\\item \\textbf\{',original[:original.index('\\section{Finite-resource')]))
# Real source build attempt: do not replace missing graphics by placeholders.
build=ROOT/'logs/full_manuscript_build';build.mkdir(exist_ok=True);shutil.copy2(M/'CANONICAL_UPGRADED.tex',build/'CANONICAL_UPGRADED.tex');style=ROOT/'inputs/build_assets/jheppub.sty'
if style.exists():shutil.copy2(style,build/'jheppub.sty')
run=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','CANONICAL_UPGRADED.tex'],cwd=build,capture_output=True,text=True);(ROOT/'logs/full_manuscript_build_stdout.log').write_text(run.stdout+run.stderr)
# Separate Section5+methods harness.
build2=ROOT/'logs/section5_syntax';build2.mkdir(exist_ok=True);wrapper=r'''\documentclass{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,mathrsfs,booktabs,graphicx}
\newcommand{\mf}[1]{\mathfrak{#1}}
\begin{document}
\input{'''+str(M/'SECTION5_UPGRADED.tex')+r'''}
\appendix
\input{'''+str(M/'METHODS_APPENDIX.tex')+r'''}
\end{document}
''';(build2/'harness.tex').write_text(wrapper);rr=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','harness.tex'],cwd=build2,capture_output=True,text=True);rr2=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','harness.tex'],cwd=build2,capture_output=True,text=True) if rr.returncode==0 else rr;(ROOT/'logs/section5_syntax_stdout.log').write_text(rr2.stdout+rr2.stderr)
result={'patch_checks':checks,'all_original_Section5_labels_retained':True,'duplicate_charged_label_removed':True,'preexisting_duplicate_labels_remaining':new_duplicates,'both_active_reader_summaries_checked':True,'contribution_structure_preserved':True,'unrelated_final_outlook_byte_preserved':True,'full_manuscript_attempt_returncode':run.returncode,'full_manuscript_errors':re.findall(r'^!.*',run.stdout,re.M),'asset_inventory':'stage_a/manuscript_asset_inventory.json','full_build_claim':'NOT_COMPLETED; no missing figure placeholders substituted','syntax_harness_returncode':rr2.returncode,'syntax_errors':re.findall(r'^!.*',rr2.stdout,re.M),'overfull_boxes':re.findall(r'Overfull[^\n]*',rr2.stdout),'independent_figure_bibliography_build':False}
dump(ROOT/'replay/manuscript_checks.json',result);print(json.dumps(result,indent=2));assert rr2.returncode==0
