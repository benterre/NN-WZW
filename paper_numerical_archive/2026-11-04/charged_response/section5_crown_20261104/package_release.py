"""Bundle crown plus immutable prior release and verify a fresh guarded copy.

Use --check-working-copy for a provisional portability test. A final archive
requires --release --root-ready after the coordinating agent freezes all
manuscript, result and claim-ledger inputs. No training is performed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'section5_finite_neural_20261104'
OUT = ROOT.parent
STEM = 'NNWZW_Crown_20261104'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prior_files():
    result = []
    for line in (OLD/'SHA256SUMS').read_text().splitlines():
        expected, relative = line.split('  ', 1)
        path = OLD/relative
        assert path.resolve().is_relative_to(OLD.resolve())
        assert path.is_file() and sha(path) == expected, relative
        result.append(path)
    assert len(result) == 536 and len(result) == len(set(result))
    return result+[OLD/'SHA256SUMS']


def include_crown(path):
    rel = path.relative_to(ROOT)
    if not path.is_file() or path.is_symlink():
        return False
    if '__pycache__' in rel.parts or '.DS_Store' in rel.parts:
        return False
    if rel.parts[:2] in [('manuscript', 'syntax'), ('audit', 'portable_rebuild_check')]:
        return False
    if path.suffix in ['.log', '.pyc', '.pyo', '.aux', '.fls', '.fdb_latexmk']:
        return False
    if rel.name in ['SHA256SUMS', 'RELEASE_VERIFICATION.json',
                    'PROVISIONAL_RELEASE_VERIFICATION.json',
                    'PROVISIONAL_PORTABILITY.json']:
        return False
    return True


def crown_files():
    result = sorted((p for p in ROOT.rglob('*') if include_crown(p)),
                    key=lambda p: p.relative_to(ROOT).as_posix())
    assert ROOT/'moments/SUPERSEDED_MC_MISSING_RADIAL_FACTOR.json' in result
    return result


def assert_final_freeze():
    path = ROOT/'audit/FINAL_CLAIM_REVIEW.json'
    review = json.loads(path.read_text())
    assert review['status'].startswith('PASS') and not review['mandatory_corrections']
    for relative, expected in review['reviewed_sha256'].items():
        target = (ROOT/relative).resolve()
        assert target.is_relative_to(ROOT.resolve()) and sha(target) == expected, relative
    integrity = json.loads((ROOT/'PRIOR_RELEASE_INTEGRITY.json').read_text())
    assert integrity['status'] == 'PASS' and integrity['previous_finite_neural_files'] == 536
    assert integrity['original_upgrade_verifier_stdout'] == 'All 8873 release hashes match (read-only).'
    return sha(path)


def write_manifest(folder, paths):
    (folder/'SHA256SUMS').write_text(''.join(
        f'{sha(p)}  {p.relative_to(folder).as_posix()}\n' for p in paths))


def copy_snapshot(destination):
    source_new, source_old = crown_files(), prior_files()
    for parent, paths in [(ROOT, source_new), (OLD, source_old)]:
        for path in paths:
            target = destination/parent.name/path.relative_to(parent)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    fresh = destination/ROOT.name
    write_manifest(fresh, [fresh/p.relative_to(ROOT) for p in source_new])
    return fresh, len(source_new)


def guarded_replay(destination, *, provisional=False):
    fresh = destination/ROOT.name
    guard_dir = destination/'read_guard'
    guard_dir.mkdir()
    forbidden = [str(OUT.resolve()), '/Users/brandonrobinson/Jupyter']
    guard = '''import os, sys
FORBIDDEN = %r
def in_original(path):
    path = os.path.realpath(os.fsdecode(path))
    return any(path == root or path.startswith(root + os.sep) for root in FORBIDDEN)
# The host has unrelated user/global import paths pointing into Jupyter.
# Remove those inherited search entries before a missing optional import can
# enumerate them. Packaged scripts add only their own relative dependencies.
sys.path[:] = [p for p in sys.path if not in_original(p)]
def blocked(event, args):
    if event in ('open', 'os.listdir', 'os.scandir') and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(args[0]))
        if any(path == root or path.startswith(root + os.sep) for root in FORBIDDEN):
            raise RuntimeError('Original/historical workspace access rejected: ' + path)
sys.addaudithook(blocked)
''' % forbidden
    (guard_dir/'sitecustomize.py').write_text(guard)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(guard_dir),
               MPLCONFIGDIR=str(destination/'matplotlib_cache'))
    probe = subprocess.run([sys.executable, '-c',
                            "import sys; assert 'sitecustomize' in sys.modules; "
                            "exec(\"try:\\n open(%r)\\nexcept RuntimeError:\\n print('GUARD_ACTIVE')\\nelse:\\n raise AssertionError('guard did not reject original path')\")"
                            % str(ROOT/'verify_release.py')],
                           env=env, cwd=fresh, capture_output=True, text=True)
    assert probe.returncode == 0 and probe.stdout.strip() == 'GUARD_ACTIVE', probe.stdout+probe.stderr
    command = [sys.executable, str(fresh/'verify_release.py')]
    if provisional:
        command.append('--provisional')
    started = time.perf_counter()
    replay = subprocess.run(command, cwd=fresh, env=env,
                            capture_output=True, text=True, timeout=1200)
    if replay.returncode:
        # Preserve only this new diagnostic. Scientific inputs are not changed.
        diagnostic = {'status': 'FAIL', 'returncode': replay.returncode,
                      'stdout': replay.stdout, 'stderr': replay.stderr,
                      'forbidden_original_paths': forbidden}
        (ROOT/'PROVISIONAL_PORTABILITY.json').write_text(json.dumps(diagnostic, indent=2)+'\n')
        raise RuntimeError(replay.stdout+'\n'+replay.stderr)
    record = json.loads((fresh/'RELEASE_VERIFICATION.json').read_text())
    assert record['status'] == ('PROVISIONAL' if provisional else 'PASS')
    assert record['previous_manifest']['files'] == 536
    assert record['crown_manifest']['status'] == 'PASS'
    return {'status': record['status'], 'guard_self_test': 'PASS',
            'forbidden_original_paths': forbidden,
            'guard_applies_to_replay_subprocesses': True,
            'elapsed_seconds': time.perf_counter()-started,
            'verification': record, 'stderr': replay.stderr}


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check-working-copy', action='store_true')
    group.add_argument('--release', action='store_true')
    parser.add_argument('--root-ready', action='store_true',
                        help='Explicit coordinating-agent freeze received; required for final release')
    args = parser.parse_args()
    if args.release and not args.root_ready:
        parser.error('Final packaging requires the explicit ROOT_READY freeze and --root-ready')
    if args.check_working_copy:
        with tempfile.TemporaryDirectory(prefix='nnwzw_crown_provisional_') as temp:
            fresh, count = copy_snapshot(Path(temp))
            result = guarded_replay(Path(temp), provisional=True)
            result.update(scope='Provisional fresh-copy test only; no source archive created',
                          crown_manifest_files=count, previous_manifest_files=536,
                          prior_release_directory_unchanged=True)
        path = ROOT/'PROVISIONAL_PORTABILITY.json'
        path.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'verification'}, indent=2))
        return

    archive = OUT/(STEM+'_Source.zip')
    assert not archive.exists(), 'Preserve any previous archive; use a versioned release instead'
    claim_review_sha = assert_final_freeze()
    new_files, old_files = crown_files(), prior_files()
    write_manifest(ROOT, new_files)
    all_files = new_files+[ROOT/'SHA256SUMS']+old_files
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in all_files:
            z.write(path, path.relative_to(OUT).as_posix())
    archive_sha = sha(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{archive_sha}  {archive.name}\n')
    record = {'status': 'RUNNING', 'archive': archive.name,
              'archive_sha256': archive_sha, 'archive_bytes': archive.stat().st_size,
              'top_level_directories': [ROOT.name, OLD.name],
              'crown_manifest_files': len(new_files), 'previous_manifest_files': 536,
              'previous_manifest_sha256': sha(OLD/'SHA256SUMS'),
              'final_claim_review_sha256': claim_review_sha,
              'original_8873_read_only_integrity_record_included': True,
              'prior_release_bytes_unchanged': True, 'new_training_fits': 0,
              'excluded': ['Python caches', '.DS_Store', 'incidental logs and manuscript syntax build',
                           'temporary physical rebuild outputs', 'self-referential verification outputs'],
              'superseded_MC_diagnostic_retained': True}
    with tempfile.TemporaryDirectory(prefix='nnwzw_crown_release_') as temp:
        destination = Path(temp)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            names = z.namelist()
            assert len(names) == len(set(names))
            for name in names:
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert set(Path(n).parts[0] for n in names) == {ROOT.name, OLD.name}
            z.extractall(destination)
        record.update(archive_CRC='PASS', archive_entries=len(names))
        record['fresh_guarded_replay'] = guarded_replay(destination)
        assert record['fresh_guarded_replay']['verification']['crown_manifest']['files'] == len(new_files)
    assert sha(archive) == archive_sha
    record.update(status='PASS', archive_hash_after_replay='PASS')
    path = OUT/(STEM+'_Release_Verification.json')
    path.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'fresh_guarded_replay'}, indent=2))
    print(path)


if __name__ == '__main__':
    main()
