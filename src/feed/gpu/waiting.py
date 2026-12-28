"""Decoders of single shots that share the GPU in one process."""

from __future__ import annotations

import weakref
from threading import RLock
from typing import Any


class Waiting:
    """Whose kernels wait on the GPU for the next shot. They keep processors for up to 10 ms, so a decoder that starts
    sends those of the one before away: a program may use the decoders of several problems in turns."""

    _last: Any = None  # weak reference

    def __init__(self) -> None:
        self._me = weakref.ref(self)
        self._busy = RLock()  # while its kernels get work or are sent away

    def dismiss(self) -> None:
        """The kernels that wait for work leave."""
        raise NotImplementedError

    @staticmethod
    def turn(of: Waiting | None) -> None:
        """of: None for kernels that do not wait."""
        me = of and of._me
        if Waiting._last is me:
            return
        last, Waiting._last = Waiting._last, me
        other = last and last()
        if other is not None and other._busy.acquire(blocking=False):  # else it is at work in another thread
            try:
                other.dismiss()
            finally:
                other._busy.release()
