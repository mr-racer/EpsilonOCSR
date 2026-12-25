"""Separate processes for the chemistry of a batch.

The choice among the variants of a metal complex is pure Python over RDKit. In threads such work holds one lock, the
threads wait for each other, and 8 of them are twice as slow as a plain loop. Processes really run side by side.

The helpers are plain `python` processes joined by pipes. Unlike `multiprocessing`, they do not run the main script of the
caller again, do not inherit CUDA or threads, and end by themselves when the caller is gone.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import os
import pickle
import queue
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Sequence

log = logging.getLogger(__name__)
_SERVE = "import sys; sys.path[:] = {path!r}; from epsilon_ocsr.cpu_pool import serve; serve()"


def serve() -> None:
    """The helper: reads what never changes, then answers calls one after another until the pipe closes."""
    source, sink = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    kept = pickle.load(source)
    while True:
        try:
            func, args, kwargs, names = pickle.load(source)
        except EOFError:
            return
        try:
            out = (True, func(*args, **kwargs, **{n: kept[n] for n in names}))
        except Exception as e:  # the caller raises it
            out = (False, e)
        pickle.dump(out, sink, protocol=pickle.HIGHEST_PROTOCOL)
        sink.flush()


class _Helper:
    def __init__(self, kept: Dict[str, Any]) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
        self.process = subprocess.Popen(
            [sys.executable, "-c", _SERVE.format(path=[p or os.getcwd() for p in sys.path])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )
        self.send(kept)

    def send(self, x: Any) -> None:
        assert self.process.stdin is not None
        pickle.dump(x, self.process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.process.stdin.flush()

    def call(self, job: Any) -> Any:
        self.send(job)
        return pickle.load(self.process.stdout)  # type: ignore[arg-type]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        for f in (self.process.stdin, self.process.stdout):
            try:
                f.close()  # type: ignore[union-attr]
            except OSError:
                pass


class CpuPool:
    """`map` over helpers. Falls back to a plain loop when they cannot start or one of them dies."""

    def __init__(self, workers: int, kept: Dict[str, Any], min_jobs: int = 4) -> None:
        self.workers, self.kept, self.min_jobs = int(workers), dict(kept), int(min_jobs)
        self._helpers: List[_Helper] = []
        self._threads: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._helpers or self.workers < 2:
            return
        try:
            self._helpers = [_Helper(self.kept) for _ in range(self.workers)]
            self._threads = ThreadPoolExecutor(self.workers)
        except (OSError, EOFError, pickle.PickleError) as e:
            self._fail(e)

    def _fail(self, e: BaseException) -> None:
        log.warning("separate processes are off, the chemistry runs in the main one: %r", e)
        self.close()

    def map(self, func: Callable[..., Any], calls: Sequence[Any], kept: Dict[str, Any] | None = None) -> List[Any]:
        """`calls` are pairs (args, kwargs). `kept` are large things every call needs: the helpers have had them since the
        start, only the names travel."""
        kept = kept or {}
        with self._lock:
            if len(calls) >= self.min_jobs and self.workers > 1:
                self.start()
                if self._helpers and self._threads is not None:
                    todo: queue.SimpleQueue = queue.SimpleQueue()
                    for i, (a, k) in enumerate(calls):
                        todo.put((i, (func, a, k, tuple(kept))))
                    out: List[Any] = [None] * len(calls)

                    def feed(h: _Helper) -> None:
                        while True:
                            try:
                                i, job = todo.get_nowait()
                            except queue.Empty:
                                return
                            out[i] = h.call(job)

                    waits = [self._threads.submit(feed, h) for h in self._helpers]
                    errors = [w.exception() for w in waits]
                    broken = next((e for e in errors if e is not None), None)
                    if broken is None:
                        for ok, x in out:
                            if not ok:
                                raise x
                        return [x for _, x in out]
                    self._fail(broken)
        return [func(*a, **k, **kept) for a, k in calls]

    def close(self) -> None:
        helpers, self._helpers, self.workers = self._helpers, [], 0
        for h in helpers:
            h.close()
        if self._threads is not None:
            self._threads.shutdown(wait=False)
            self._threads = None
