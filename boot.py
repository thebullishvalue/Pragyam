"""
Loading the app's own code while the app is being updated.

A push to main changes the files under a running server. Streamlit then unloads every module of ours, once for each
file changed and each page open, also while one is half read: a page failed with ``KeyError: 'ui.components'``. Where
its file watcher is off (or has died), the page's script is new and all behind it old. So one page loads at a time,
the files are looked at each time, and the reading starts again if they changed or the ground moved. The app's own
imports stand inside

    for attempt in boot.attempts():
        with attempt:
            from ui.theme import …

What must outlive an update (a link to a store, a save that waits to be sent) is held by ``kept``. This file is
shared by the Pragyam family, byte for byte, and imports nothing of ours. A change to it alone needs a reboot.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
TRIES = 16                  # some ten seconds while files are changing; two when nothing is and the fault is the same
QUIET_NS = 3 * 10**9

_HOLD = types.ModuleType("_parivar_boot")
_HOLD.lock, _HOLD.kept, _HOLD.stamps, _HOLD.updates, _HOLD.loose = threading.RLock(), {}, {}, 0, False
_HOLD = sys.modules.setdefault("_parivar_boot", _HOLD)      # of no file, so never unloaded: one for the whole server


def kept(name: str, make: Callable[[], Any]) -> Any:
    """The process's one object of this name, made once and not lost when the code is read again. Keep plain things in
    it (dicts, locks): an object of a class of ours would go on running the old code."""
    with _HOLD.lock:
        if name not in _HOLD.kept:
            _HOLD.kept[name] = make()
        return _HOLD.kept[name]


def updates() -> int:
    """How often changed code was read since the server started."""
    return _HOLD.updates


def _ours() -> dict[str, tuple[types.ModuleType, str]]:
    """The loaded modules that are files of this app (never this one, nor the page's own script), with their files."""
    out = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and name != "__main__" and "site-packages" not in f and os.path.abspath(f).startswith(ROOT + os.sep):
            out[name] = (m, f)
    return out


def _stamp(f: str) -> tuple[int, int] | None:
    try:
        s = os.stat(f)
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None                                         # taken away: a change like any other


def _older_than_its_file() -> bool:
    """At this server's first reading: whether a module of ours stands in memory whose file was written since the
    server started. That is the update which brought this file: the page's script is new, and what was loaded is not."""
    now = logging.makeLogRecord({})
    started = (now.created - now.relativeCreated / 1000) * 10**9
    return any((_stamp(f) or (started + 1,))[0] > started for _m, f in _ours().values())


def _unload() -> None:
    for name in _ours():
        sys.modules.pop(name, None)
    for name, m in list(sys.modules.items()):       # a folder without an __init__.py has no file, and holds on to its old modules
        if getattr(m, "__file__", None) is None and any(
                os.path.abspath(str(p)).startswith(ROOT + os.sep) and "site-packages" not in str(p) for p in getattr(m, "__path__", None) or ()):
            sys.modules.pop(name, None)


class _Attempt:
    def __init__(self, last: bool, faults: list[str]) -> None:
        self.last, self.done, self.faults = last, False, faults

    def __enter__(self) -> None:
        _HOLD.lock.acquire()
        try:
            if _HOLD.loose or any(_stamp(f) != was for f, was in _HOLD.stamps.items()) or (
                    not _HOLD.stamps and not _HOLD.updates and _older_than_its_file()):
                _unload()
                _HOLD.stamps, _HOLD.loose = {}, False
                _HOLD.updates += 1
            self.before, self.began = _ours(), time.time_ns()
        except BaseException:
            _HOLD.lock.release()
            raise

    def _held(self) -> bool:
        """Whether nothing was unloaded, replaced or written while it was read."""
        after = _ours()
        stamps = {f: _stamp(f) for _m, f in after.values()}
        if any(after.get(n, (None,))[0] is not m for n, (m, _f) in self.before.items()):
            return False
        if any(s is None or s[0] > self.began for s in stamps.values()):
            return False
        _HOLD.stamps = stamps
        return True

    def same_again(self, fault: str, tb: types.TracebackType | None) -> bool:
        """The same fault as last time, with no module gone and no file written lately: the code itself is wrong.
        Not so a fault raised inside the import machinery, which is what an unloading looks like."""
        after = _ours()
        still = (all(after.get(n, (None,))[0] is m for n, (m, _f) in self.before.items())
                 and all((_stamp(f) or (self.began,))[0] < self.began - QUIET_NS for _m, f in after.values()))
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        still = still and not (tb and tb.tb_frame.f_code.co_filename.startswith("<frozen importlib"))      # Python's own
        self.faults.append(fault if still else "")
        return still and self.faults[-2:] == [fault, fault]

    def __exit__(self, kind, exc, tb) -> bool:
        try:
            if kind is None and (self._held() or self.last):
                _HOLD.loose = not _HOLD.stamps              # the last try, with files still changing: good for this page,
                self.done = True                            # and the next one reads it all again
                return False
            if kind is not None and self.same_again(repr(exc), tb):
                return False
            if self.last or (kind is not None and not issubclass(kind, Exception)):
                return False                                # wrong for good, or the page was stopped: let it be seen
            _unload()
            return True
        finally:
            _HOLD.lock.release()


def attempts() -> Iterator[_Attempt]:
    """Up to ``TRIES`` readings, each a ``with`` block around the imports; ends at the first that held together,
    or with the fault when it is the code's own."""
    faults: list[str] = []
    for i in range(1, TRIES + 1):
        a = _Attempt(i == TRIES, faults)
        yield a
        if a.done:
            return
        time.sleep(min(0.15 * i, 0.8))


# Streamlit watches and unloads what has a file. This module has none any more: unloaded between two pages' imports,
# it failed the way it is here to prevent.
if __spec__ is not None and __name__ != "__main__":
    __spec__.origin = None
    del __file__
