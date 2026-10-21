"""Source-only publication manifest and hashes of local, unuploaded outputs."""
import ast
from pathlib import Path
from ensemble_adapter import ROOT,HERE,CURRENT,sha
from run_study import DATA,jwrite
from direct_wzw_progress import progress_run

SKIP={'cached_validation.py','factorized_validation.py','validation_oracle.py'}
SEARCH=[HERE,CURRENT,CURRENT.parent,ROOT/'level-rank-metric/same_theory/alpha_finite_width',
        ROOT/'level-rank-metric/same_theory',ROOT/'level-rank-metric/multirank',ROOT]


def closure():
    pending=[p for p in HERE.glob('*.py') if p.name not in SKIP]+[CURRENT/'figure_studio/__init__.py'];seen=set()
    while pending:
        p=pending.pop().resolve()
        if p in seen:continue
        seen.add(p)
        tree=ast.parse(p.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names=[];roots=SEARCH
            if isinstance(node,ast.Import):names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    base=p.parent
                    for _ in range(node.level-1):base=base.parent
                    roots=[base]
                names=[node.module] if node.module else [a.name for a in node.names]
            for name in names:
                if not name:continue
                for root in roots:
                    base=root.joinpath(*name.split('.'))
                    candidates=[base.with_suffix('.py'),base/'__init__.py']
                    found=next((x for x in candidates if x.exists()),None)
                    if found:
                        pending.append(found);break
    return sorted(seen)


def main():
    files=closure();results=sorted(p for p in DATA.rglob('*') if p.is_file())
    with progress_run('Current W/C: publication provenance',
        'Hash source and retained local outputs; no datasets selected for Git',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        rows=[]
        with reporter.task('Scientific source identifiers',total=len(files),unit='files') as task:
            for p in files:
                normalized=p.read_bytes().replace(b'\r\n',b'\n')
                import hashlib
                rows.append(dict(path=str(p.relative_to(ROOT)).replace('\\','/'),sha256=sha(p),
                    normalized_text_sha256=hashlib.sha256(normalized).hexdigest(),bytes=p.stat().st_size));task.advance()
        # Self-hash is meaningful; the manifest itself is not recursively hashed.
        snapshots=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),sha256=sha(p),bytes=p.stat().st_size) for p in (HERE/'source_snapshots').glob('*.py')]
        assets=[ROOT/'CURRENT_DIRECT_COSET_REANALYSIS.md']+list(HERE.glob('*.md'))+list(HERE.glob('*.tex'))+list((HERE/'figures').glob('*'))
        assets=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),sha256=sha(p),bytes=p.stat().st_size) for p in assets if p.is_file()]
        jwrite(HERE/'SOURCE_MANIFEST.json',dict(policy='source, reports and figures only; datasets/caches remain local',files=rows,
            executed_driver_snapshots=snapshots,publication_assets=assets))
        rows=[]
        with reporter.task('Local result inventory',total=len(results),unit='files') as task:
            for p in results:
                rows.append(dict(path=str(p.relative_to(HERE)).replace('\\','/'),sha256=sha(p),bytes=p.stat().st_size));task.advance()
        jwrite(HERE/'RESULT_INVENTORY.json',dict(policy='hashes only; these generated files are deliberately not uploaded',files=rows))
    jwrite(DATA/'manifest_lifecycle.json',dict(relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
