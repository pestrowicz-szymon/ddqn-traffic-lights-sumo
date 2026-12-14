"""Wypisywanie postępu długich obliczeń: co 10% godzina, procent i szacowany czas do końca."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, wait
from datetime import datetime, timedelta
from typing import Any

_counter: Any = None  # licznik wspólny dla procesów potomnych (ustawiany przez ``_init_worker``)


class Progress:
    """Wypisuje linię postępu za każdym razem, gdy praca przekroczy kolejne ``step`` procent."""

    def __init__(self, total: int, name: str, step: int = 10) -> None:
        self.total, self.name, self.step = max(1, total), name, step
        self.start = time.time()
        self.next_percent = step
        print(f"[postęp] {datetime.now():%H:%M:%S} | {name}: start (0%)", flush=True)

    def update(self, done: int) -> None:
        """Zgłasza, że wykonano ``done`` z ``total`` jednostek pracy."""
        percent = 100 * done // self.total
        if percent < self.next_percent:
            return
        self.next_percent = (percent // self.step + 1) * self.step
        elapsed = time.time() - self.start
        left = elapsed * (self.total - done) / done
        end = datetime.now() + timedelta(seconds=left)
        tail = "gotowe" if done >= self.total else f"zostało ok. {_human(left)} (koniec ok. {end:%H:%M})"
        print(f"[postęp] {datetime.now():%H:%M:%S} | {self.name}: {percent}% | minęło {_human(elapsed)}, {tail}",
              flush=True)


def _human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 90 else f"{minutes // 60} h {minutes % 60:02d} min"


def _init_worker(counter: Any) -> None:
    global _counter
    _counter = counter


def tick(amount: int = 1) -> None:
    """Zgłasza z procesu potomnego wykonanie ``amount`` jednostek pracy (np. jednego epizodu)."""
    if _counter is not None:
        with _counter.get_lock():
            _counter.value += amount


def run_parallel(func: Callable[..., Any], jobs: list[tuple[Any, ...]], workers: int, name: str,
                 units_per_job: int = 1) -> list[Any]:
    """Uruchamia ``func(*job)`` równolegle i wypisuje wspólny postęp. Zwraca wyniki w kolejności zadań.

    Gdy ``units_per_job`` > 1, funkcja sama zgłasza postęp przez ``tick()`` (np. co epizod). Dzięki temu
    postęp widać także wtedy, gdy wszystkie zadania trwają długo i kończą się w tej samej chwili.
    """
    counter = mp.Value("q", 0)
    progress = Progress(len(jobs) * units_per_job, name)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(counter,)) as pool:
        futures: list[Future[Any]] = [pool.submit(func, *job) for job in jobs]
        pending = set(futures)
        while pending:
            finished, pending = wait(pending, timeout=2)
            for f in finished:
                f.result()  # błąd w zadaniu ma być widoczny od razu, a nie po zakończeniu wszystkich
            progress.update(counter.value if units_per_job > 1 else len(futures) - len(pending))
    return [f.result() for f in futures]
