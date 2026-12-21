"""Import compatibility for the original compression runner on Windows."""
from types import SimpleNamespace

import psutil

RUSAGE_SELF = 0


def getrusage(which):
    if which != RUSAGE_SELF:
        raise NotImplementedError("Child-process resource summaries require a POSIX environment.")
    process = psutil.Process()
    usage = process.cpu_times()
    return SimpleNamespace(
        ru_utime=usage.user,
        ru_stime=usage.system,
        ru_maxrss=process.memory_info().peak_wset,
    )
