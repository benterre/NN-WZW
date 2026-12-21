"""Post-outcome integrity check; no fitting, tuning or score selection."""
from paths import ROOT, sha, dump
from pathlib import Path
import json
import numpy as np

records = {}
for name in ['S5-T2', 'S5-C2']:
    protocol = json.loads((ROOT / f'protocols/{name}.json').read_text())
    seal = json.loads((ROOT / 'protocols/FREEZE_SEAL.json').read_text())
    assert sha(ROOT / f'protocols/{name}.json') == seal['protocols'][name]
    for path, expected in protocol['dependencies_sha256'].items():
        assert sha(ROOT / path) == expected, path
    records[name] = len(protocol['dependencies_sha256'])

baseline = json.loads((ROOT / 'inputs/baseline_hash_verification.json').read_text())
for row in baseline:
    original = Path(row['path'])
    if original.is_absolute():
        parts = original.parts
        i = parts.index('section5_upgrade_20261104')
        copied = ROOT / 'inputs/upgrade_packet' / Path(*parts[i + 1:])
    else:
        copied = ROOT / 'inputs' / original
    assert sha(copied) == row['expected'], str(copied)

# The interface-only development repeat must not create new numerical trials.
before = ROOT / 'development/transfer_runs_before_capability_minimization'
after = ROOT / 'development/transfer_runs'
checkpoints = 0
prediction_files = 0
for path in before.glob('*/*.npz'):
    if '_attempt1_read_own_checkpoint_defect' in path.parent.name:
        continue  # preserved partial failure, not one of the repeated complete jobs
    other = after / path.relative_to(before)
    a, b = np.load(path), np.load(other)
    assert set(a.files) == set(b.files), str(path)
    for k in a.files:
        assert np.array_equal(a[k], b[k]), (str(path), k)
    checkpoints += 1
for path in before.glob('*/predictions.json'):
    if '_attempt1_read_own_checkpoint_defect' in path.parent.name:
        continue
    assert json.loads(path.read_text()) == json.loads((after / path.relative_to(before)).read_text())
    prediction_files += 1
for name in ['transfer_choice.json', 'transfer_results.json']:
    current = json.loads((ROOT / 'development' / name).read_text())
    previous = json.loads((ROOT / 'development' / (name + '_before_capability_minimization')).read_text())
    if isinstance(current, list):
        strip_time = lambda rows: [{k: v for k, v in r.items() if k != 'wall_seconds'} for r in rows]
        assert strip_time(current) == strip_time(previous)
    else:
        assert current == previous
result = {'frozen_dependency_counts': records, 'copied_baseline_and_packet_hashes': len(baseline),
          'interface_repeat_exact_array_checkpoints': checkpoints,
          'interface_repeat_exact_prediction_files': prediction_files,
          'development_numerical_metrics_and_selection_exactly_equal': True,
          'scope': 'supplementary verification after scoring; no scientific code or data changed'}
dump(ROOT / 'replay/release_integrity.json', result)
print(json.dumps(result, indent=2))
