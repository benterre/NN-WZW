"""User-requested Progress Relay session with local tqdm and bounded shutdown.

The integration contract is the user's ProgressBarUpdate Python client guide.
One Reporter is created at CLI entry, never at import. No transport error or
private configuration value is logged. Ordinary runs reconnect asynchronously.
"""
from __future__ import annotations
import math
import os
import threading
import warnings
from progressrelay import Reporter
from tqdm import tqdm as LocalTqdm

_UNSET=object()
_TERMINAL={'completed','failed','cancelled'}

class ProgressConfigurationError(RuntimeError):
    """Private relay configuration is missing or cannot initialize."""

class ProgressUnavailable(RuntimeError):
    """An explicitly required connection did not arrive within ten seconds."""

def configuration_presence():
    return {name:bool(os.environ.get(name,'').strip()) for name in
            ('PROGRESS_RELAY_URL','PROGRESS_RELAY_PRODUCER_TOKEN')}

class ProgressTask:
    def __init__(self,owner,description,total,unit,parent_id,local):
        if total is not None and (not math.isfinite(total) or total<=0):
            raise ValueError('total must be positive or None')
        parent=parent_id.id if isinstance(parent_id,ProgressTask) else parent_id
        self._owner=owner
        self._remote=owner._reporter.task(description,total=total,unit=unit,parent_id=parent)
        try:
            self._bar=LocalTqdm(total=total,desc=description,unit=unit,disable=not local,
                file=owner.stream,leave=True,mininterval=.25)
        except BaseException:
            self._remote.fail()
            raise
        self._lock=threading.RLock()
    @property
    def id(self):return self._remote.id
    @property
    def status(self):return self._remote.status
    @property
    def completed(self):return self._remote.completed
    def advance(self,amount=1):
        with self._lock:
            if self.status!='running':raise RuntimeError('progress task is not running')
            self._remote.advance(amount);self._bar.update(amount)
        return self
    def update(self,*,completed=None,total=_UNSET,description=None):
        with self._lock:
            if self.status!='running':raise RuntimeError('progress task is not running')
            values={}
            if completed is not None:values['completed']=completed
            if total is not _UNSET:values['total']=total
            if description is not None:values['description']=description
            self._remote.update(**values)
            if total is not _UNSET:self._bar.total=total
            if completed is not None:self._bar.update(completed-self._bar.n)
            if description is not None:self._bar.set_description(description,refresh=False)
            self._bar.refresh()
        return self
    def _finish(self,status):
        with self._lock:
            if self.status not in _TERMINAL:
                getattr(self._remote,{'completed':'complete','failed':'fail','cancelled':'cancel'}[status])()
            self._bar.close()
            with self._owner._lock:self._owner._active.discard(self)
    def complete(self):self._finish('completed')
    def fail(self):self._finish('failed')
    def cancel(self):self._finish('cancelled')
    def __enter__(self):return self
    def __exit__(self,kind,error,traceback):
        status='completed' if kind is None else ('cancelled' if issubclass(kind,(KeyboardInterrupt,GeneratorExit)) else 'failed')
        self._finish(status)
        return False

class RunProgress:
    def __init__(self,name,description='',*,require_connected=False,close_timeout=None,local=True,stream=None):
        if close_timeout is not None and (not math.isfinite(close_timeout) or not 0<=close_timeout<=55):
            raise ValueError('shutdown timeout must be None or finite between zero and 55 seconds')
        self.name,self.description=name,description
        self.require_connected=require_connected;self.close_timeout=close_timeout
        self.local,self.stream=local,stream
        self._reporter=None;self._active=set();self._lock=threading.RLock();self._closed=False
        self.flush_ok=None;self.session_status=None;self.shutdown_timeout_used=None
    def __enter__(self):
        if self._reporter is not None or self._closed:raise RuntimeError('each progress run can be entered once')
        missing=[name for name,present in configuration_presence().items() if not present]
        if missing:raise ProgressConfigurationError('Progress Relay configuration missing: '+', '.join(missing)+'. Inject privately before running.')
        try:self._reporter=Reporter(name=self.name,description=self.description)
        except Exception:
            raise ProgressConfigurationError('Progress Relay could not initialize; check private configuration.') from None
        try:
            if self.require_connected and not self.wait_connected(timeout=10):
                self.close(status='failed')
                raise ProgressUnavailable('Progress Relay did not connect within ten seconds; check the private configuration.')
        except (KeyboardInterrupt,GeneratorExit):
            self.close(status='cancelled');raise
        except BaseException:
            self.close(status='failed');raise
        return self
    @property
    def connected(self):return bool(self._reporter is not None and self._reporter.connected)
    @property
    def dropped_updates(self):return self._reporter.dropped_updates if self._reporter is not None else 0
    def wait_connected(self,timeout=10):
        if self._reporter is None:raise RuntimeError('enter the progress run first')
        if not math.isfinite(timeout) or not 0<=timeout<=10:raise ValueError('connection timeout must be between zero and ten seconds')
        try:return bool(self._reporter.wait_connected(timeout=timeout))
        except Exception:return False
    def task(self,description,*,total=None,unit='items',parent_id=None,local=None):
        with self._lock:
            if self._reporter is None or self._closed:raise RuntimeError('progress run is not open')
            task=ProgressTask(self,description,total,unit,parent_id,self.local if local is None else local)
            self._active.add(task);return task
    def snapshot(self):return self._reporter.snapshot() if self._reporter is not None else {}
    def close(self,*,status='completed'):
        if status not in _TERMINAL:raise ValueError('terminal progress status required')
        with self._lock:
            if self._closed:return self.flush_ok
            self._closed=True;active=list(self._active)
        if active and status=='completed':status='cancelled'
        for task in active:task._finish(status)
        self.session_status=status
        # The installed client paces progress sends at 0.05 s. A five-second
        # deadline cannot drain a large terminal task burst. Budget for every
        # latest task state plus connection closure, while retaining a hard cap.
        # Only documented snapshot() and close() interfaces are used here.
        count=len(self.snapshot())
        self.shutdown_timeout_used=(min(55.,max(10.,6.+.06*count))
            if self.close_timeout is None else self.close_timeout)
        try:self.flush_ok=bool(self._reporter.close(timeout=self.shutdown_timeout_used,status=status)) if self._reporter else True
        except Exception:self.flush_ok=False
        if not self.flush_ok:
            warnings.warn('Progress Relay terminal flush was not confirmed within bounded shutdown; numerical work is preserved.',RuntimeWarning,stacklevel=2)
        return self.flush_ok
    def __exit__(self,kind,error,traceback):
        status='completed' if kind is None else ('cancelled' if issubclass(kind,(KeyboardInterrupt,GeneratorExit)) else 'failed')
        self.close(status=status);return False

def progress_run(name,description='',**kwargs):
    return RunProgress(name,description,**kwargs)
