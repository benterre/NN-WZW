"""Separate synthetic live Progress Relay lifecycle check, never prints secrets."""
import argparse
import time
from progressrelay import Reporter
from verify_ag6 import write_json


def exercise(reporter):
    with reporter.tqdm(total=3,desc='Known synthetic records',unit='records') as task:
        for _ in range(3):task.update(1)
    with reporter.task('Unknown synthetic records',total=None,unit='records') as task:
        task.advance(2)
    try:
        with reporter.task('Intentional synthetic failure',total=2,unit='records') as task:
            task.advance();raise ValueError('Synthetic failure')
    except ValueError:pass
    task=reporter.task('Intentional synthetic cancellation',total=2,unit='records')
    task.advance();task.cancel()
    return [{k:v[k] for k in ('description','status','completed','total')} for v in reporter.snapshot().values()]


def main():
    from pathlib import Path
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if args.out.exists():ap.error('Output already exists')
    reporter=Reporter(name='AG6 relay lifecycle check',description='Synthetic records only')
    status='failed';connected=False;states=[]
    try:
        connected=reporter.wait_connected(timeout=10)
        if not connected:raise RuntimeError('Live relay connection unavailable')
        states=exercise(reporter);status='completed'
    finally:
        before=time.monotonic();flush=reporter.close(timeout=5,status=status)
        result=dict(connected=connected,flushed=flush,status=status,tasks=states,
            shutdown_seconds=time.monotonic()-before,viewer_display_confirmed=False)
        write_json(args.out,result)
    assert [s['status'] for s in states]==['completed','completed','failed','cancelled']
    assert flush
    print('Synthetic lifecycle, connection, and bounded flush verified.')


if __name__=='__main__':main()
