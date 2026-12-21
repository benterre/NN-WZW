"""Read-only SHA256 verification; never modifies the evidence being checked."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
count = 0
for line in (root / 'SHA256SUMS').read_text().splitlines():
    expected, relative = line.split('  ', 1)
    path = root / relative
    assert not Path(relative).is_absolute() and '..' not in Path(relative).parts
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, relative
    count += 1
print(f'All {count} release hashes match (read-only).')
