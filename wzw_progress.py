"""Local progress shared by the CPU experiment entry points."""

from threading import RLock

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn


def _status(exception):
    if exception is None:
        return "completed"
    if issubclass(exception, (KeyboardInterrupt, GeneratorExit)):
        return "cancelled"
    return "failed"


class ProgressTask:
    def __init__(self, run, task_id):
        self._run = run
        self.id = task_id
        self.status = "running"

    @property
    def completed(self):
        return next(task.completed for task in self._run.display.tasks if task.id == self.id)

    def advance(self, amount=1):
        self._run.display.advance(self.id, amount)

    def update(self, **changes):
        self._run.display.update(self.id, **changes)

    def complete(self):
        self._finish("completed")

    def fail(self):
        self._finish("failed")

    def cancel(self):
        self._finish("cancelled")

    def _finish(self, status):
        with self._run.lock:
            if self.status != "running":
                return
            self.status = status
            self._run.display.update(self.id, status=status)
            self._run.display.stop_task(self.id)
            self._run.active.pop(self.id)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self._finish(_status(kind))


class ProgressRun:
    def __init__(self, name, description="", *, local=True, stream=None):
        self.display = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TextColumn("{task.completed:g} {task.fields[unit]}"),
            TimeElapsedColumn(),
            TextColumn("{task.fields[status]}"),
            console=Console(file=stream, stderr=stream is None),
            disable=not local,
        )
        self.lock = RLock()
        self.active = {}
        self.session_status = None

    def __enter__(self):
        self.display.start()
        return self

    def task(self, description, *, total=None, unit="items", local=True):
        with self.lock:
            if self.session_status is not None:
                raise RuntimeError("Progress display is closed")
            task_id = self.display.add_task(
                description, total=total, unit=unit, status="", visible=local,
            )
            task = self.active[task_id] = ProgressTask(self, task_id)
        return task

    def track(self, iterable, *, description, total=None, unit="items"):
        if total is None and hasattr(iterable, "__len__"):
            total = len(iterable) or None
        with self.task(description, total=total, unit=unit) as task:
            for item in iterable:
                yield item
                task.advance()

    def close(self, *, status="completed"):
        with self.lock:
            if self.session_status is not None:
                return
            self.session_status = status
            for task in tuple(self.active.values()):
                task._finish("cancelled" if status == "completed" else status)
        self.display.stop()

    def __exit__(self, kind, error, traceback):
        self.close(status=_status(kind))


def progress_run(name, description="", **kwargs):
    return ProgressRun(name, description, **kwargs)
