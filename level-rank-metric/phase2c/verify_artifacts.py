"""Verify saved scientific artifacts without network access or progress sessions."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import scipy.linalg

HERE=Path(__file__).resolve().parent


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    checked=0
    provenance=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
    for name,expected in provenance['files'].items():
        assert digest(HERE/'source'/name)==expected,name
        checked+=1
    current=json.loads((HERE/'higher_currents/VALIDATION.json').read_text())
    for name,expected in current['source_and_output_sha256'].items():
        assert digest(HERE/'higher_currents'/name.replace('\\','/'))==expected,name
        checked+=1
    o9=HERE/'o9/results/validation_v4'
    data=json.loads((o9/'results.json').read_text())
    assert digest(o9/'source_snapshot.py')==data['source_sha256']
    assert digest(o9/'protocol_snapshot.json')==data['protocol_sha256']
    arrays=np.load(o9/'arrays.npz');maximum=0.;models=0
    for row in data['rows']:
        if 'seed' not in row:continue
        state={k:np.array(v) for k,v in row['parameter_state'].items()}
        if row['model']=='O9_MLP':
            y=np.tanh(state['latent']@state['w1']+state['b1'])@state['w2']+state['b2']
            half=len(y)//2;b=(y[:half]+1j*y[half:]).reshape(20,4)
        else:b=state['coordinates'][0]+1j*state['coordinates'][1]
        a=np.zeros((24,24),complex);a[4:,:4]=b;a[:4,4:]=-b.conj().T
        q=scipy.linalg.expm(a)[:,:4];p=q@q.conj().T
        saved=arrays[f'{row["task"]}_{row["fold"]}_{row["seed"]}_{row["model"]}']
        error=float(np.linalg.norm(p-saved));maximum=max(maximum,error)
        assert error<1e-10,(row['seed'],row['model'],error)
        c=arrays[f'{row["task"]}_{row["fold"]}_C']
        loss=float(np.trace((np.eye(24)-p)@c).real)
        assert abs(loss-row['train']['loss'])<1e-12
        assert row['success']
        models+=1
    assert models==48
    docs=[HERE/'REPORT.md',HERE/'COLLABORATOR_SUMMARY.md',HERE/'o9/REPORT.md',
          HERE/'o9/INDEPENDENT_REVIEW.md',HERE/'higher_currents/REPORT.md',
          HERE/'higher_currents/NEURAL_FOLLOWUP.md',HERE/'higher_currents/COLLABORATOR_SUMMARY.md']
    links=0
    for path in docs:
        text=path.read_text(encoding='utf-8')
        assert 'PLACEHOLDER' not in text,path
        assert '$$' not in text and '\\[' not in text and '\\(' not in text,path
        assert text.count('```')%2==0,path
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',text):
            if link.startswith(('https:','http:','#')):continue
            assert (path.parent/link.split('#')[0]).exists(),(str(path),link)
            links+=1
    sizes=[p.stat().st_size for p in HERE.rglob('*') if p.is_file()]
    result={'source_and_output_hashes_checked':checked,'restored_saved_models':models,
            'max_numpy_restoration_error':maximum,'documents_checked':len(docs),
            'local_document_links_checked':links,'largest_file_bytes':max(sizes)}
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
