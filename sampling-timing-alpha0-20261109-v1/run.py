"""Single-command reproduction, one parent Progress Relay reporter per invocation."""
from common import *
import argparse
import shutil
import time
import sampling
import timing
import export_results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh',action='store_true',help='Recompute all workers, backing up an existing aggregate to the ignored build directory')
    args=parser.parse_args();freeze();environment()
    if args.fresh:
        for name in ('timing_workers.json','reference_labels.json'):
            if not (HERE/name).exists():continue
            archive=HERE/'build'/('prior_'+str(time.time_ns())+'_'+name)
            archive.parent.mkdir(exist_ok=True);shutil.copy2(HERE/name,archive)
            (HERE/name).unlink()
    start=time.perf_counter()
    with progress_run('Fresh R3 alpha0 sampling and cost','255 widths, N_samp4096;18 sequential timing workers',close_timeout=None) as reporter:
        connected=reporter.wait_connected(timeout=10)
        sampling.run(reporter);timing.run(reporter);export_results.export(reporter)
    write('full_execution.json',dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok,source_sha256=sha(__file__)))
if __name__=='__main__':main()
