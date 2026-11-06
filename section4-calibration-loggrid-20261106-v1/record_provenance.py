"""Record the actual environment and hashes, without credentials or raw arrays."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):(HERE/name).write_text(json.dumps(value,indent=2)+'\n')

def main():
    guide=Path('C:/Users/benja/Documents/Python/ProgressBarUpdate/docs/python-client-integration.md')
    wheel=Path('C:/Users/benja/Documents/Python/ProgressBarUpdate/dist/python/progressrelay-0.1.0-py3-none-any.whl')
    direct=json.loads(md.distribution('progressrelay').read_text('direct_url.json'))
    environment=dict(Python=platform.python_version(),executable=sys.executable,
        packages={n:md.version(n) for n in ('numpy','scipy','matplotlib','progressrelay','tqdm','rich')},
        CPU_only=True,math_threads_per_numeric_worker=1,progress_guide_sha256=sha(guide),trusted_wheel_sha256=sha(wheel),
        trusted_wheel_hash_matches=direct['archive_info']['hashes']['sha256']==sha(wheel),
        relay_variable_presence={n:bool(os.environ.get(n)) for n in ('PROGRESS_RELAY_URL','PROGRESS_RELAY_PRODUCER_TOKEN')},
        viewer_display_confirmed=False)
    assert environment['trusted_wheel_hash_matches']
    write('ENVIRONMENT.json',environment)
    initial=HERE/'raw/pre_user_correction_driver.py'
    if initial.exists():
        record=json.loads((HERE/'integrals_execution.json').read_text())
        assert sha(initial)==record['source_sha256']
        write('PREPARATION_PROVENANCE.json',dict(
            preparation_source_sha256=sha(initial),pre_correction_protocol_sha256=sha(HERE/'raw/pre_user_correction_protocol.json'),
            preparation='Width-independent compiled/integrated coefficients at the same fixed law and insertion banks',
            user_correction='Use255 rounded unique integer widths without filling to301; received before any fit completed',
            coefficients_width_independent=True,fit_parameters_reused=False,
            final_driver_sha256=sha(HERE/'run_grid.py'),new_fits=510,old_results_imported=False,
            initial_preparation_snapshots_removed_with_disposable_raw_directory=True))
    assert (HERE/'PREPARATION_PROVENANCE.json').exists()
    files=[]
    for path in sorted(HERE.rglob('*')):
        relative=path.relative_to(HERE)
        if not path.is_file() or set(relative.parts)&{'raw','smoke','build','__pycache__'}:continue
        if path.name in ('SOURCE_MANIFEST.json','GIT_DELIVERY.json'):continue
        files.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    write('SOURCE_MANIFEST.json',dict(files=files,scope='Retained source, protocol, scalar findings, figures and verification; no disposable data',
        separately_frozen_dependencies=json.loads((HERE/'PROTOCOL.json').read_text())['retained_driver_sources']))
    print(json.dumps(dict(retained_files=len(files),trusted_wheel_verified=True,credentials_recorded=False)))

if __name__=='__main__':main()
