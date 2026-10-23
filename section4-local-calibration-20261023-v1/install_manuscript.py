"""Install only the two new fragments into the verified, currently included wrappers."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'section4-coset-mechanism-20261023-v1'
FINAL='Two neural presentations can reproduce the same limiting physical current theory while having different finite approximation spaces, conditioning, higher-moment fluctuations, and computational costs. Those differences depend on the regulator, width, spectral law, calibration metric, and estimator.'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript',type=Path,default=HERE.parent.parent/'WZW-project-notes')
    args=parser.parse_args();notes=args.manuscript.resolve()
    previous=json.loads((PREVIOUS/'manuscript_installation.json').read_text())
    draft=notes/'draft.tex'
    # The current draft additionally comments out a superseded block. Its exact
    # diff from the previous installation was inspected before this allowance.
    current_reviewed='746556a5ccc810b06d9afa5f2d51610f1a36526fe6c4ed107b5631bb94ce1fc4'
    assert sha(draft) in (previous['after_sha256'],current_reviewed),'Actual draft differs from the reviewed baseline; inspect before editing.'
    source=draft.read_text(encoding='utf-8')
    assert source.count(r'\input{coset-stress-section4.tex}')==1 and source.count(r'\input{coset-stress-appendix.tex}')==1
    record=dict(draft=str(draft),draft_sha256=sha(draft),previous_installation_sha256=sha(PREVIOUS/'manuscript_installation.json'),
        later_draft_edit_preserved='comment environment surrounding the superseded draft block; no draft.tex edits by this installer',files={})
    old_install=HERE/'manuscript_installation.json'
    previous_own=json.loads(old_install.read_text()) if old_install.exists() else None
    targets=[
        ('coset-stress-section4.tex','INSTALLED_SECTION4_MECHANISM.tex','SECTION4_LOCAL_CALIBRATION.tex','coset-calibration-section4.tex'),
        ('coset-stress-appendix.tex','INSTALLED_APPENDIX_MECHANISM.tex','APPENDIX_LOCAL_CALIBRATION.tex','coset-calibration-appendix.tex')]
    for name,export,fragment,installed_fragment in targets:
        target=notes/name
        backup=notes/(target.stem+'.before_local_calibration_20261023_v1.tex')
        expected=previous['included_sources'][name]
        if not backup.exists():
            assert sha(target)==expected
            shutil.copy2(target,backup)
        assert sha(backup)==expected
        if sha(target)!=expected:
            assert previous_own and sha(target)==previous_own['files'][name]['after_sha256'],'Unrelated wrapper edits detected.'
        old=backup.read_bytes().decode('utf-8')
        nl='\r\n' if '\r\n' in old else '\n'
        if name.endswith('section4.tex'):
            start=old.index('The broader comparison makes these qualifications concrete.')
            end=old.index(FINAL,start)
            new=old[:start]+r'\input{'+installed_fragment+'}'+nl+nl+old[end:]
            assert new.count(FINAL)==1
        else:
            start=old.index(r'\paragraph{Broader evidence and declared resources.}')
            new=old[:start]+r'\input{'+installed_fragment+'}'+nl
        target.write_bytes(new.encode('utf-8'));(HERE/export).write_bytes(target.read_bytes())
        shutil.copy2(HERE/fragment,notes/installed_fragment)
        patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
        (HERE/(name+'.patch')).write_bytes(patch.encode('utf-8'))
        record['files'][name]=dict(before_sha256=expected,after_sha256=sha(target),backup=str(backup),fragment=installed_fragment,fragment_sha256=sha(HERE/fragment))
    figure_directory=notes/'figures'/'coset-calibration';figure_directory.mkdir(parents=True,exist_ok=True)
    record['figures']={}
    for p in sorted((HERE/'figures').iterdir()):
        if p.suffix in ('.pdf','.png'):
            shutil.copy2(p,figure_directory/p.name);record['figures'][p.name]=sha(p)
    record['preserved_mechanism_figures']={p.name:sha(p) for p in sorted((notes/'figures'/'coset-stress').glob('*')) if p.is_file()}
    record['authors_unchanged']=True
    assert sha(draft)==record['draft_sha256']
    (HERE/'manuscript_installation.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(installed=True,draft_unchanged=True,final_paragraph_count=1)))

if __name__=='__main__':main()
