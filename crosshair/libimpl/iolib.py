import re
import sys
from io import SEEK_CUR, SEEK_END, SEEK_SET, BytesIO, StringIO, TextIOBase
from typing import Dict, Optional, Tuple, Union

from crosshair import ResumedTracing, SymbolicFactory, register_type
from crosshair.core import (
    deep_realize,
    realize,
    register_patch,
    with_realized_args,
)
from crosshair.libimpl.builtinslib.sequences import as_index
from crosshair.tracers import NoTracing
from crosshair.util import CrossHairValue, IgnoreAttempt, assert_tracing

_UNIVERSAL_NEWLINE_RE = re.compile(r"(\r\n|\r|\n)")


class BackedStringIO(TextIOBase, CrossHairValue):
    @assert_tracing(True)
    def __init__(
        self,
        initial_value: Optional[str] = None,
        newline: Optional[str] = "\n",
        pos: int = 0,
    ):
        if not (isinstance(newline, (str, type(None)))):
            raise TypeError
        if newline not in (None, "", "\n", "\r", "\r\n"):
            raise ValueError
        if initial_value is None:
            initial_value = ""
        if not (isinstance(initial_value, str)):
            raise TypeError
        if pos < 0:
            raise ValueError
        self._newline_mode: Optional[str] = newline
        self._discovered_newlines: set = set()
        self._pos: int = pos
        self._contents: str = (
            self._replace_newlines(initial_value) if initial_value else ""
        )

    def __repr__(self):
        contents, newline_mode, pos = self._contents, self._newline_mode, self._pos
        if pos == 0:
            if newline_mode == "\n":
                return f"BackedStringIO({contents!r})"
            else:
                return f"BackedStringIO({contents!r}, {newline_mode!r})"
        return (
            f"BackedStringIO({contents!r}, newline_mode={newline_mode!r}, pos={pos!r})"
        )

    def __ch_pytype__(self):
        return StringIO

    def __ch_realize__(self):
        contents = realize(self._contents)
        newline_mode = realize(self._newline_mode)
        pos = realize(self._pos)
        discovered = deep_realize(self._discovered_newlines)
        with NoTracing():
            if discovered:
                # `newlines` can only be set by writing each kind of newline.
                if newline_mode is None:
                    contents = contents.replace("\n", min(discovered))
                sio = StringIO(contents, newline_mode)
                size = sio.seek(0, SEEK_END)
                for newline in discovered:
                    sio.write(newline)
                sio.truncate(size)
                sio.seek(pos)
            else:
                # Avoid newline translation; set exact underlying state instead.
                sio = StringIO("", newline_mode)
                sio.__setstate__((contents, newline_mode, pos, None))
        if self.closed:
            sio.close()
        return sio

    def __ch_deep_realize__(self, memo: Dict) -> StringIO:
        # Copying a real StringIO would lose its `newlines`.
        return self.__ch_realize__()

    @property
    def line_buffering(self) -> bool:
        if self.closed:
            raise ValueError
        return False

    @property
    def newlines(self) -> Union[None, str, Tuple[str, ...]]:  # type: ignore
        if self.closed:
            raise ValueError
        discovered = self._discovered_newlines
        # Fiddly! Trying to preserve the static tuple ordering that CPython has:
        ret = tuple(nl for nl in ("\r", "\n", "\r\n") if nl in discovered)
        if len(ret) > 1:
            return ret
        if len(ret) == 1:
            return ret[0]
        return None

    def _replace_newlines(self, string: str) -> str:
        newline_mode = self._newline_mode
        if newline_mode is None:

            def replace(match: re.Match) -> str:
                self._discovered_newlines.add(match.group())
                return "\n"

            return _UNIVERSAL_NEWLINE_RE.sub(replace, string)
        elif newline_mode == "":
            self._discovered_newlines.update(_UNIVERSAL_NEWLINE_RE.findall(string))
            return string
        elif newline_mode == "\n":
            return string
        else:
            return string.replace("\n", newline_mode)

    def flush(self) -> None:
        return

    def getvalue(self) -> str:
        if self.closed:
            raise ValueError
        return self._contents

    def _end_of_read(self, size: Optional[int]) -> int:
        """
        Find the index at which a read of up to `size` characters must stop.

        A `size` that is None or negative means that there is no limit. The result
        may be past the end of the contents, or before the current position.
        """
        if size is None:
            return len(self._contents)
        size = as_index(size)
        return len(self._contents) if size < 0 else self._pos + size

    def read(self, amount: Optional[int] = None) -> str:
        end = self._end_of_read(amount)
        if self.closed:
            raise ValueError
        ret = self._contents[self._pos : end]
        self._pos += len(ret)
        return ret

    def readable(self) -> bool:
        if self.closed:
            raise ValueError
        return True

    def readline(self, limit: Optional[int] = None) -> str:  # type: ignore
        end = self._end_of_read(limit)
        if self.closed:
            raise ValueError
        contents, pos = self._contents, self._pos
        if self._newline_mode == "":
            # All other modes would have normalized the contents to \n already.
            match = _UNIVERSAL_NEWLINE_RE.search(contents, pos, end)
            if match:
                end = match.end()
        else:
            nl = self._newline_mode or "\n"
            idx = contents.find(nl, pos, end)
            if idx != -1:
                end = idx + len(nl)
        ret = contents[pos:end]
        self._pos += len(ret)
        return ret

    def write(self, string: str) -> int:
        if not isinstance(string, str):
            raise TypeError
        if self.closed:
            raise ValueError
        contents, pos = self._contents, self._pos
        contentslen = len(contents)
        if not string:
            return 0
        writestr = self._replace_newlines(string)
        writelen = len(writestr)
        if pos > contentslen:
            self._contents += "\u0000" * (pos - contentslen)
            contentslen = pos
        if pos == contentslen:
            self._contents += writestr
        else:
            self._contents = contents[:pos] + writestr + contents[pos + writelen :]
        self._pos = pos + writelen
        # Don't return `writelen` because all the input characters were "written":
        return len(string)

    def seek(self, amount: int, whence: int = SEEK_SET) -> int:
        amount, whence = as_index(amount), as_index(whence)
        if self.closed:
            raise ValueError
        if whence == SEEK_CUR:
            if amount != 0:
                raise OSError
            pos = self._pos + amount
        elif whence == SEEK_END:
            if amount != 0:
                raise OSError
            pos = len(self._contents) + amount
        elif whence == SEEK_SET:
            if amount < 0:
                raise ValueError
            pos = amount
        else:
            raise ValueError
        self._pos = pos
        return pos

    def seekable(self) -> bool:
        if self.closed:
            raise ValueError
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError
        return self._pos

    def truncate(self, size: Optional[int] = None) -> int:
        size = self._pos if size is None else as_index(size)
        if self.closed or size < 0:
            raise ValueError
        self._contents = self._contents[:size]
        return size

    def writable(self) -> bool:
        if self.closed:
            raise ValueError
        return True


def make_string_io(factory: SymbolicFactory) -> BackedStringIO:
    contents = factory(str)
    newline_mode = factory(Optional[str])
    with ResumedTracing():
        if newline_mode not in (None, "", "\n", "\r", "\r\n"):
            raise IgnoreAttempt
        return BackedStringIO(contents, newline_mode)


def _string_io(initial_value: str = "", newline="\n"):
    return BackedStringIO(initial_value, newline)


def make_registrations() -> None:
    register_type(StringIO, make_string_io)
    register_patch(StringIO, _string_io)
    if sys.version_info < (3, 12):
        # The native constructor can't read symbolic bytes
        register_patch(BytesIO, with_realized_args(BytesIO))
    # TODO: register_type io.TextIO, BytesIO, ...
