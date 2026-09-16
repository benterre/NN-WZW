"""Validate saved numerical evidence and preserve read-only source checksums."""
from pathlib import Path
from importlib.metadata import version
import hashlib,json,platform,sys,xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    root=Path(__file__).resolve().parent;read=lambda p:json.loads((root/p).read_text());result={}
    with progress_run('Finite annulus: final checks','CPU evidence consistency and unchanged manuscript hash') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Preserved sources and independent measurements',total=4,unit='checks') as task:
            manifest=read('SOURCE_MANIFEST.json')
            result['original_source_hashes_unchanged']={r['path']:hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256'] for r in manifest['files']}
            assert all(result['original_source_hashes_unchanged'].values());task.advance()
            result['production_component_residual_standard_errors']=[];result['manuscript_component_residual_standard_errors']=[]
            for folder,key in [('production','production_component_residual_standard_errors'),('manuscript_confirmation','manuscript_component_residual_standard_errors')]:
                data=read(f'results/{folder}/results.json')
                for r in data['rows']:
                    reference=r['reference']['finite_mean'] if isinstance(r['reference'],dict) else r['reference']
                    standardized=(np.asarray(r['mean'])-reference)/np.asarray(r['standard_error'])
                    result[key].append(standardized.tolist());assert np.max(abs(standardized))<3
            task.advance()
            result['matched_cost_criteria_passed']=all(r['passed'] for r in read('results/summary.json')['matched_cost'])
            assert result['matched_cost_criteria_passed']
            a=read('results/independent_checks/results.json')['angular']
            result['maximum_independent_repeated_term_error']=max(a['cartan_diagonal']['difference'],a['raw_ghost_onepoint']['difference'],a['shared_pool_connected_times_width']['difference'],a['stress_repeated_terms']['boson_difference'],a['stress_repeated_terms']['ghost_difference'])
            assert result['maximum_independent_repeated_term_error']<3e-10
            result['maximum_Abel_rounding_error']=read('results/precision.json')['max_absolute_error'];assert result['maximum_Abel_rounding_error']<1e-10;task.advance()
            tree=ET.parse(root/'results/tests.xml');suite=tree.getroot().find('testsuite')
            result['pytest']={k:int(suite.attrib[k]) for k in ['tests','failures','errors','skipped']};assert result['pytest']['failures']==result['pytest']['errors']==0
            result['live_lifecycle']={name:read('results/relay_'+name+'.json')['passed'] for name in ['complete','failure','cancelled']}
            assert all(result['live_lifecycle'].values());task.advance()
    result['environment']={'python':platform.python_version(),**{name:version(name) for name in ['numpy','scipy','matplotlib','mpmath','pytest','progressrelay','tqdm']}}
    result['cpu_only']=True;result['viewer_display_confirmed']=False;result['relay_connected']=connected;result['relay_flush_ok']=run.flush_ok
    result['final_source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.py')}
    result['passed']=True;(root/'results/FINAL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
