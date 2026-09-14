"""Bounded live Progress Relay integration smoke; no scientific sampling.

Run each scenario as a separate CLI invocation, hence one Reporter per run.
Only synthetic labels/counts go to the relay. Connection details stay private.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

from direct_wzw_progress import progress_run, ProgressUnavailable


class IntentionalWorkerFailure(RuntimeError):
    """Expected synthetic failure observed by the main thread."""


def smoke(scenario):
    run=progress_run('NN WZW progress smoke',
        description='Synthetic '+scenario+' lifecycle check',close_timeout=5.)
    started=time.monotonic()
    work_finished=started
    connected=False
    expected_exception=False
    failure_kind=None
    transitions=[]
    try:
        with run:
            try:
                connected=run.wait_connected(timeout=10)
                if not connected:
                    raise ProgressUnavailable('Live smoke connection check failed.')
                if scenario=='complete':
                    with run.task('Known records',total=3,unit='records') as task:
                        for _ in range(3):
                            time.sleep(.05)
                            task.advance()
                    with run.task('Unknown evaluations',total=None,unit='evaluations') as task:
                        for _ in range(2):
                            time.sleep(.05)
                            task.advance()
                    with run.task('Changing total',total=None,unit='records') as task:
                        task.advance()
                        transitions.append({'completed':task.completed,'total':None})
                        task.update(total=3)
                        task.advance(2)
                        transitions.append({'completed':task.completed,'total':3})
                    with run.task('Explicit cancellation',total=3,unit='records') as task:
                        task.advance()
                        task.cancel()
                elif scenario=='worker_failure':
                    def worker():
                        with run.task('Intentional failing worker',total=2,unit='records') as task:
                            time.sleep(.05)
                            task.advance()
                            raise IntentionalWorkerFailure
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        pool.submit(worker).result()
                elif scenario=='cancelled':
                    with run.task('Interrupted search',total=None,unit='evaluations') as task:
                        time.sleep(.05)
                        task.advance()
                        raise KeyboardInterrupt
                else:
                    raise ValueError('unsupported smoke scenario')
            finally:
                work_finished=time.monotonic()
    except IntentionalWorkerFailure:
        expected_exception=scenario=='worker_failure'
        if not expected_exception:failure_kind='unexpected_worker_failure'
    except KeyboardInterrupt:
        expected_exception=scenario=='cancelled'
        if not expected_exception:failure_kind='unexpected_interrupt'
    except BaseException:
        # Transport exceptions can contain credentials. Do not preserve their
        # messages or traceback in smoke output, logs, or the remote session.
        failure_kind='integration_or_connection_failure'
    ended=time.monotonic()
    states=[{key:state.get(key) for key in ('description','status','completed','total','unit')}
            for state in run.snapshot().values()]
    expected_status={'complete':'completed','worker_failure':'failed','cancelled':'cancelled'}[scenario]
    expected_tasks={
        'complete': [('Known records','completed',3,3),
                     ('Unknown evaluations','completed',2,None),
                     ('Changing total','completed',3,3),
                     ('Explicit cancellation','cancelled',1,3)],
        'worker_failure':[('Intentional failing worker','failed',1,2)],
        'cancelled':[('Interrupted search','cancelled',1,None)]}[scenario]
    actual=[(s['description'],s['status'],s['completed'],s['total']) for s in states]
    lifecycle_ok=actual==expected_tasks and run.session_status==expected_status
    shutdown_seconds=ended-work_finished
    result={
        'scenario':scenario,'python':platform.python_version(),'executable':sys.executable,
        'progressrelay_version':version('progressrelay'),
        'source_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in ('direct_wzw_progress.py','direct_wzw_progress_smoke.py')},
        'wait_connected_timeout_seconds':10,'wait_connected_returned':connected,
        'shutdown_timeout_seconds':5,'observed_shutdown_seconds':shutdown_seconds,
        'elapsed_seconds':ended-started,'session_status':run.session_status,
        'flush_confirmed':run.flush_ok,'dropped_updates':run.dropped_updates,
        'expected_exception_observed':expected_exception,'failure_kind':failure_kind,
        'tasks':states,'changing_total_states':transitions,
        'lifecycle_checks_passed':lifecycle_ok,
        'viewer_display_confirmed':False,
        'scope':'Producer connection, local lifecycle, and bounded flush only; synthetic CPU work.',
    }
    # The package may add a short sender-thread join after its close timeout.
    result['passed']=bool(connected and run.flush_ok and lifecycle_ok and
        shutdown_seconds<6 and failure_kind is None and
        (scenario=='complete' or expected_exception))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',choices=('complete','worker_failure','cancelled'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new evidence path')
    result=smoke(args.scenario)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:result[key] for key in
        ('scenario','passed','wait_connected_returned','session_status','flush_confirmed','observed_shutdown_seconds')},indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
