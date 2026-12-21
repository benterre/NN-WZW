"""Run only on a WORKING COPY: replay saved evidence, with no new training.

Verifies the release before generating any outputs. Preserved original evidence
must be compared with a separate working copy, not silently updated in place.
"""
from pathlib import Path
import os, sys, subprocess, time, json, resource

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
subprocess.run([sys.executable, str(root / 'src/verify_manifest.py')], env=env, check=True)
out = root / 'fresh_replay_logs'
out.mkdir(exist_ok=True)
commands = [
    ['verify_release_integrity.py'], ['materialize_capabilities.py'], ['verify_capabilities.py'],
    ['replay.py', 'transfer'], ['replay.py', 'compression'],
    ['verify_kernel_and_scores.py'], ['verify_active_reduction.py'], ['verify_structure.py'],
    ['verify_manuscript.py'],
]
records = []
for args in commands:
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    log = out / ('_'.join(args).replace('.py', '') + '.log')
    with log.open('w') as handle:
        process = subprocess.run([sys.executable, str(root / 'src' / args[0]), *args[1:]],
                                 cwd=root, env=env, stdout=handle, stderr=subprocess.STDOUT)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    row = {'command': args, 'returncode': process.returncode,
           'wall_seconds': time.perf_counter() - start,
           'child_cpu_seconds': after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
           'log': str(log.relative_to(root))}
    records.append(row)
    print(args, process.returncode, flush=True)
    if process.returncode:
        raise RuntimeError(f'Failed replay: {args}; see {log}')
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
result = {'all_replay_commands_succeeded': True, 'new_training_fits': 0,
          'records': records, 'platform': sys.platform,
          'peak_child_rss_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
          'memory_scope': 'maximum child-process RSS in this sequential replay suite; not original training memory',
          'independent_collaborator_reproduction': 'PENDING; fresh-directory self-reproduction',
          'full_manuscript': 'expected missing-graphics build failure separately recorded; syntax harness must pass'}
(out / 'FRESH_REPLAY.json').write_text(json.dumps(result, indent=2) + '\n')
print('Saved-evidence replay complete; no new fits.')
