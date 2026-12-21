from pathlib import Path
import re,json,subprocess,tempfile,collections
BASE=Path(__file__).resolve().parents[1];man=BASE/'manuscript';canonical=BASE/'original/handoff/CANONICAL_DRAFT_20261104.tex';old=canonical.read_text();new=(man/'CANONICAL_REMEDIATED.tex').read_text();sec=(man/'SECTION5_REVISED.tex').read_text()
def labels(s):return re.findall(r'\\label\{([^}]+)\}',re.sub(r'(?<!\\)%[^\n]*','',s))
oldsec=''.join(old.splitlines(keepends=True)[1487:1706]);missing=set(labels(oldsec))-set(labels(sec));assert not missing
assert labels(sec).count('tab:charged_projector_fits')==1
assert not [k for k,v in collections.Counter(labels(sec)).items() if v>1]
assert r'\eta=' not in sec
# Reapply each advertised patch against exact baseline; compare final bytes.
checks=[]
for patch,target in [('SECTION5.patch','CANONICAL_WITH_SECTION5_ONLY.tex'),('SUMMARY_CLAIMS.patch',None),('COMBINED.patch','CANONICAL_REMEDIATED.tex')]:
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/'CANONICAL_DRAFT_20261104.tex';p.write_bytes(canonical.read_bytes());r=subprocess.run(['patch','-s','-p1','-i',str((man/patch).resolve())],cwd=d,capture_output=True,text=True);assert r.returncode==0,(patch,r.stderr,r.stdout)
  if target:assert p.read_bytes()==(man/target).read_bytes()
  if patch=='SUMMARY_CLAIMS.patch':
   s=p.read_text();assert oldsec in s,'narrow patch changed Section5 itself';r2=subprocess.run(['patch','-s','-p1','-i',str((man/'SECTION5.patch').resolve())],cwd=d,capture_output=True,text=True);assert r2.returncode==0;assert p.read_bytes()==(man/'CANONICAL_REMEDIATED.tex').read_bytes()
  checks.append({'patch':patch,'applies_to_verified_baseline':True,'matches_generated_source':True})
# Syntax harness, not a full manuscript/figure/bibliography build.
build=BASE/'logs'/'tex_syntax';build.mkdir(exist_ok=True)
wrapper=r'''\documentclass{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{amsmath,amssymb,mathrsfs,booktabs,graphicx}
\newcommand{\mf}[1]{\mathfrak{#1}}
\begin{document}
\input{'''+str((man/'SECTION5_REVISED.tex').resolve())+r'''}
\end{document}
'''
(build/'section5_syntax.tex').write_text(wrapper);r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','section5_syntax.tex'],cwd=build,capture_output=True,text=True);(BASE/'logs/tex_syntax_stdout.log').write_text(r.stdout+r.stderr)
result={'patch_checks':checks,'preserved_all_original_Section5_labels':True,'duplicate_Section5_labels':[],'syntax_harness_returncode':r.returncode,'syntax_errors':re.findall(r'^!.*',r.stdout,re.M),'overfull_boxes':re.findall(r'Overfull[^\n]*',r.stdout),'full_manuscript_compile':'NOT_RUN: syntax harness only; existing unrelated missing references/labels and external assets remain outside scope'}
(BASE/'corrected/manuscript_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));assert r.returncode==0
