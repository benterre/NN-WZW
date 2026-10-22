"""Install the scoped Section 4 replacement into the actual included draft.

Preserves an exact source backup, unrelated edits and all pre-existing figures.
The external draft is ignored by its own Git repository, so an exact patch is
also exported beside these reproducible fragments for review and GitHub.
"""
import argparse
import difflib
import json
from pathlib import Path
import shutil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from direct_wzw_progress import progress_run
from stress_decomposition import write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manuscript',type=Path,default=HERE.parent.parent/'WZW-project-notes')
    args=p.parse_args();root=args.manuscript.resolve();draft=root/'draft.tex'
    before=draft.read_bytes();text=before.decode('utf-8');newline='\r\n' if b'\r\n' in before else '\n'
    marker='\\input{coset-stress-section4.tex}'
    backup=root/'draft.before_coset_stress_20261023_v1.tex'
    if marker in text:
        if not backup.exists():raise RuntimeError('Installed draft has no preserved backup')
        original=backup.read_bytes().decode('utf-8')
    else:
        if backup.exists() and backup.read_bytes()!=before:raise RuntimeError('Backup belongs to another manuscript state')
        backup.write_bytes(before);original=text
        start=text.index('\\paragraph{Continuous and discrete presentation choices.}')
        end=text.index('\\BS{HERE}',start)
        text=text[:start]+marker+newline+newline+text[end:]
        needle='For this diagnostic, the direct presentation has the smaller relative RMS error for all three profiles.'
        start=text.index(needle);end=text.index('\\paragraph{Fixed parameters for the finite-width comparison.}',start)
        text=text[:start]+('For this fixed-bank Gaussian $TT$ diagnostic, the direct presentation has the smaller relative RMS error for all three profiles. The stress-representative mechanism and its finite-width limitations are examined below. The damping choice optimizes only the declared $TT$ objective; a broader observable bank requires its own stated metric and need not select the same parameters.'+newline+newline)+text[end:]
        appendix='\\section{Regulated distributions and ordered limits}'
        pos=text.index(appendix)
        text=text[:pos]+'\\input{coset-stress-appendix.tex}'+newline+newline+text[pos:]
        # Cleanup removed obsolete cache-side figures; the manuscript already
        # contains local exports with the same filenames. Resolve those assets.
        old='C:/Users/benja/Documents/PhD/dCFT-NN/WZW-numerics/width-alpha-analysis/reciprocal-coset-analysis/section4_full_exp_sweep_20261019_v1'
        text=text.replace('\\providecommand{\\WZWProductionRoot}{'+old+'}',
                          '\\providecommand{\\WZWProductionRoot}{.}')
    with progress_run('Section 4 manuscript installation','Scoped text, appendix and figure assets',close_timeout=5) as progress:
        with progress.task('Install reviewed manuscript sources',total=3,unit='groups') as task:
            shutil.copyfile(HERE/'SECTION4_MECHANISM.tex',root/'coset-stress-section4.tex')
            shutil.copyfile(HERE/'APPENDIX_MECHANISM.tex',root/'coset-stress-appendix.tex');task.advance()
            (root/'figures/coset-stress').mkdir(parents=True,exist_ok=True)
            for f in (HERE/'figures').glob('*'):
                if f.suffix in ('.pdf','.png'):shutil.copyfile(f,root/'figures/coset-stress'/f.name)
            task.advance()
            draft.write_bytes(text.encode('utf-8'));task.advance()
    patch=''.join(difflib.unified_diff(original.splitlines(keepends=True),text.splitlines(keepends=True),
                                    fromfile='draft.tex (before)',tofile='draft.tex (current)'))
    (HERE/'manuscript.patch').write_text(patch,encoding='utf-8',newline='')
    write(HERE/'manuscript_installation.json',dict(draft=str(draft),backup=str(backup),
        before_sha256=sha(backup),after_sha256=sha(draft),patch_sha256=sha(HERE/'manuscript.patch'),
        included_sources={f:sha(root/f) for f in ('coset-stress-section4.tex','coset-stress-appendix.tex')},
        unrelated_author_and_bibliography_material_unchanged=True,relay_flush_ok=progress.flush_ok))
    print(json.dumps(dict(draft=str(draft),relay_flush_ok=progress.flush_ok)))

if __name__=='__main__':main()
