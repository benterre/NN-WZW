"""Read-only verification of the recovered numerical releases (standard library)."""
from pathlib import Path
import csv, hashlib, json

ROOT = Path(__file__).resolve().parent
RELEASES = [
    ('section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104', 8873),
    ('charged_response/section5_crown_20261104', 188),
    ('charged_response/section5_finite_neural_20261104', 536),
    ('charged_response/section5_capstone_20261104', 119),
]

def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def verify(root, manifest):
    names = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert not Path(name).is_absolute() and '..' not in Path(name).parts, name
        assert sha(root / name) == digest, f'Checksum mismatch: {root / name}'
        names.append(name)
    assert len(names) == len(set(names)), manifest
    return len(names)

def main():
    metadata_count = verify(ROOT, ROOT / 'RECOVERY_SHA256SUMS')
    records = []
    for relative, expected in RELEASES:
        directory = ROOT / relative
        count = verify(directory, directory / 'SHA256SUMS')
        assert count == expected, (relative, count, expected)
        records.append({'release': relative, 'verified_entries': count})
    upgrade = ROOT / RELEASES[0][0]
    with (upgrade / 'UNROUNDED_TABLES.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    hardy = {}
    for condition, expected in [('su2_3_m6+6', .04579181621998),
                                ('su2_3_m8+6', .5792329094391787),
                                ('su2_3_m10+6', .3871485737441149)]:
        matching = [r for r in rows if r['campaign'] == 'S5-C2'
                    and r['condition'] == condition + '_seedNone'
                    and r['arm'] == 'H' and r['metric'] == 'test_RRMS']
        assert len(matching) == 1
        value = float(matching[0]['value'])
        assert abs(value - expected) < 1e-12
        hardy[condition] = value
    print(json.dumps({'status': 'PASS', 'release_manifests': records,
                      'original_entries_verified': sum(r['verified_entries'] for r in records),
                      'recovery_entries_verified': metadata_count,
                      'original_table2_hardy_RRMS': hardy,
                      'scope': 'Archived byte integrity and original table record matching; zero training.'}, indent=2))

if __name__ == '__main__':
    main()
