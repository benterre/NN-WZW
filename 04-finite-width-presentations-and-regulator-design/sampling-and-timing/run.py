"""Single-command reproduction, one parent Rich reporter per invocation."""
from common import *
import argparse
import time
from runpy import run_path
import timing
import export_results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh',action='store_true',help='Recompute all workers, backing up an existing aggregate to the ignored build directory')
    args = parser.parse_args()
    run_sampling = run_path(str(HERE / "sampling.py"))["run"]
    if args.fresh:
        for name in ('timing_workers.json', 'reference_labels.json', 'PROTECTED_FILES.json'):
            previous = HERE / name
            if not previous.exists():
                continue
            archive = HERE / 'build' / f'prior_{time.time_ns()}_{name}'
            archive.parent.mkdir(exist_ok=True)
            previous.replace(archive)
    freeze()
    environment()
    start=time.perf_counter()
    with progress_run('Fresh R3 alpha0 sampling and cost','255 widths, N_samp4096;18 sequential timing workers') as reporter:
        run_sampling(reporter)
        timing.run(reporter)
        export_results.export(reporter)
    write('full_execution.json',dict(seconds=time.perf_counter()-start,source_sha256=sha(__file__)))
if __name__=='__main__':main()
