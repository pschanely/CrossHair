import os

import pytest

from crosshair.core import proxy_for_type
from crosshair.tracers import ResumedTracing

msvcrt = pytest.importorskip("msvcrt")


def test_open_osfhandle_takes_a_symbolic_handle(space):
    handle = proxy_for_type(int, "handle")
    with ResumedTracing():
        space.add(handle == -1)
        with pytest.raises(OSError):
            msvcrt.open_osfhandle(handle, os.O_RDONLY)
