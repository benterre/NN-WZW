"""Create the source archive, then verify a fresh guarded extraction.

Does not fit models or change frozen scientific files. Only new release
manifest, archive, sidecar and external verification records are written.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent
STEM = 'NNWZW_Finite_Neural_Realization_20261104'
ARCHIVE = OUT / (STEM + '_Source.zip')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def include(path):
    relative = path.relative_to(ROOT)
    return (path.is_file() and '__pycache__' not in relative.parts
            and relative.name != '.DS_Store'
            and relative.name != 'SHA256SUMS'
            and not (len(relative.parts) > 1 and relative.parts[:2] == ('manuscript', 'syntax')))


def main():
    files = sorted((p for p in ROOT.rglob('*') if include(p)), key=lambda p: str(p.relative_to(ROOT)))
    manifest = ROOT / 'SHA256SUMS'
    manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files))
    with zipfile.ZipFile(ARCHIVE, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files + [manifest]:
            z.write(p, (Path(ROOT.name) / p.relative_to(ROOT)).as_posix())
    archive_sha = sha(ARCHIVE)
    ARCHIVE.with_suffix('.zip.sha256').write_text(f'{archive_sha}  {ARCHIVE.name}\n')
    record = {'status': 'RUNNING', 'archive': ARCHIVE.name, 'archive_sha256': archive_sha,
              'archive_bytes': ARCHIVE.stat().st_size, 'manifest_files': len(files),
              'excluded': ['__pycache__', '.DS_Store', 'incidental manuscript/syntax build artifacts'],
              'new_training_fits': 0}
    with tempfile.TemporaryDirectory(prefix='nnwzw_finite_neural_release_') as temp:
        tmp = Path(temp)
        with zipfile.ZipFile(ARCHIVE) as z:
            assert z.testzip() is None
            members = z.namelist()
            assert len(members) == len(set(members))
            for name in members:
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
            z.extractall(tmp)
        record['archive_CRC'] = 'PASS'
        record['archive_entries'] = len(members)
        fresh = tmp / ROOT.name
        forbidden = [str(ROOT), str(OUT / 'section5_capstone_20261104'),
                     '../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104']
        guard_dir = tmp / 'read_guard'
        guard_dir.mkdir()
        # sitecustomize is inherited by the independent replay subprocess too.
        guard = """import os,sys
FORBIDDEN = %r
def guard(event,args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if any(p == x or p.startswith(x + os.sep) for x in FORBIDDEN):
            raise RuntimeError('Historical/source-root file access rejected: ' + p)
sys.addaudithook(guard)
""" % forbidden
        (guard_dir / 'sitecustomize.py').write_text(guard)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', PYTHONPATH=str(guard_dir))
        replay = subprocess.run([sys.executable, str(fresh / 'verify_release.py')],
                                cwd=fresh, env=env, capture_output=True, text=True)
        assert replay.returncode == 0, replay.stdout + replay.stderr
        verified = json.loads((fresh / 'RELEASE_VERIFICATION.json').read_text())
        assert verified['status'] == 'PASS'
        assert verified['manifest']['status'] == 'PASS'
        assert verified['manifest']['files'] == len(files)
        record['fresh_extraction_replay'] = verified
        record['guarded_against_historical_and_source_root_reads'] = forbidden
        record['guard_inherited_by_replay_subprocess'] = True
        record['replay_stderr'] = replay.stderr
    assert sha(ARCHIVE) == archive_sha
    record['archive_hash_after_replay'] = 'PASS'
    record['status'] = 'PASS'
    path = OUT / (STEM + '_Release_Verification.json')
    path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'fresh_extraction_replay'}, indent=2))
    print(path)


if __name__ == '__main__':
    main()
