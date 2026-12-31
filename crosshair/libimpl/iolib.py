import re
import sys
from io import (
    SEEK_CUR,
    SEEK_END,
    SEEK_SET,
    BufferedIOBase,
    BytesIO,
    StringIO,
    TextIOBase,
    UnsupportedOperation,
)
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

from crosshair import ResumedTracing, SymbolicFactory, register_type
from crosshair.core import deep_realize, realize, register_patch
from crosshair.libimpl.builtinslib import SymbolicBool, SymbolicIntable
from crosshair.libimpl.builtinslib.byteslike import (
    SymbolicByteArray,
    SymbolicBytes,
    SymbolicMemoryView,
    buffer_to_byte_seq,
)
from crosshair.libimpl.builtinslib.sequences import (
    SequenceConcatenation,
    SliceView,
    as_index,
)
from crosshair.tracers import NoTracing
from crosshair.util import (
    CrossHairValue,
    IgnoreAttempt,
    assert_tracing,
    name_of_type,
    python_type,
)

_UNIVERSAL_NEWLINE_RE = re.compile(r"(\r\n|\r|\n)")
_CLOSED_MESSAGE = "I/O operation on closed file."
_EXPORTS_MESSAGE = "Existing exports of data: object cannot be re-sized"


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


class _ExportToken:
    def __init__(self, stream: "BackedBytesIO"):
        self.stream = stream
        self.released = False
        stream._exports += 1

    def release(self) -> None:
        if not self.released:
            self.released = True
            self.stream._exports -= 1


class _BackedBytesIOBufferView(SymbolicMemoryView):
    def __init__(self, stream: "BackedBytesIO", obj: Any):
        SymbolicMemoryView.__init__(self, obj)
        self._token = _ExportToken(stream)

    def _check_released(self) -> None:
        if self._token.released:
            raise ValueError("operation forbidden on released memoryview object")

    @property
    def readonly(self):  # type: ignore[override]
        self._check_released()
        return self._readonly

    @readonly.setter
    def readonly(self, value):
        self._readonly = value

    def _derive_from(self, view: SymbolicMemoryView) -> "_BackedBytesIOBufferView":
        new = object.__new__(_BackedBytesIOBufferView)
        new.__dict__.update(view.__dict__)
        if "readonly" in new.__dict__:
            new._readonly = new.__dict__.pop("readonly")
        new._token = _ExportToken(self._token.stream)
        return new

    def release(self):
        with NoTracing():
            self._token.release()

    def __del__(self):
        with NoTracing():
            token = getattr(self, "_token", None)
            if token is not None:
                token.release()

    def __getitem__(self, key):
        self._check_released()
        result = SymbolicMemoryView.__getitem__(self, key)
        with NoTracing():
            if isinstance(result, SymbolicMemoryView):
                return self._derive_from(result)
        return result

    def __setitem__(self, key, value):
        self._check_released()
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                key = slice(start, stop, 1)
        SymbolicMemoryView.__setitem__(self, key, value)

    def __len__(self):
        self._check_released()
        return SymbolicMemoryView.__len__(self)

    def __iter__(self):
        self._check_released()
        return SymbolicMemoryView.__iter__(self)

    def __eq__(self, other):
        if self._token.released:
            return False
        return super().__eq__(other)

    def tobytes(self):
        self._check_released()
        with NoTracing():
            sliced = self._sliced
            start, stop = sliced.start, sliced.stop
            base = SymbolicBytes(self.obj)
            full = (
                isinstance(start, int)
                and start == 0
                and (
                    stop is base.inner.__len__()
                    or (isinstance(stop, int) and stop == len(base.inner))
                )
            )
        if full:
            return base
        return base[start:stop]

    def tolist(self):
        self._check_released()
        return SymbolicMemoryView.tolist(self)

    def toreadonly(self):
        self._check_released()
        new = self._derive_from(self)
        new.readonly = True
        return new

    def __enter__(self):
        self._check_released()
        return self


def _as_io_index(value: object, description: str) -> int:
    with NoTracing():
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, SymbolicBool):
            return value.__int__()  # type: ignore[return-value]
        if isinstance(value, SymbolicIntable):
            return value  # type: ignore[return-value]
        if isinstance(value, int):
            return int(value)
        name = name_of_type(python_type(value))
    converted = as_index(value, f"{description}, not '{name}'")
    with NoTracing():
        if isinstance(converted, bool):
            return int(converted)
        if isinstance(converted, int) and type(converted) is not int:
            return int(converted)
    return converted


def _as_readlines_hint(value: object) -> int:
    if value is None:
        return -1
    with NoTracing():
        if isinstance(value, (bool, int, SymbolicIntable)):
            return value  # type: ignore
        name = name_of_type(python_type(value))
    raise TypeError(f"integer argument expected, got '{name}'")


def _bytes_like_sequence(value: object) -> Sequence:
    with NoTracing():
        if isinstance(value, SymbolicMemoryView):
            sliced = value._sliced
            base = sliced.seq
            if isinstance(base, SymbolicByteArray):
                base = base.inner
            return SliceView(base, sliced.start, sliced.stop)
        if isinstance(value, (SymbolicBytes, SymbolicByteArray)):
            seq = buffer_to_byte_seq(value)
            if seq is not None:
                return seq
        if isinstance(value, CrossHairValue):
            name = name_of_type(python_type(value))
            raise TypeError(f"a bytes-like object is required, not '{name}'")
        try:
            view = memoryview(value)  # type: ignore[arg-type]
        except TypeError:
            name = name_of_type(type(value))
            raise TypeError(f"a bytes-like object is required, not '{name}'") from None
        if not view.c_contiguous:
            raise BufferError("memoryview: underlying buffer is not C-contiguous")
        return bytes(view)


def _writable_buffer(value: object, method_name: str) -> Tuple[bool, Any]:
    with NoTracing():
        if isinstance(value, SymbolicByteArray):
            return True, value
        if isinstance(value, SymbolicMemoryView):
            if value.readonly:
                name = name_of_type(python_type(value))
                raise TypeError(
                    f"{method_name}() argument must be read-write bytes-like"
                    f" object, not '{name}'"
                )
            return True, value
        if isinstance(value, CrossHairValue):
            name = name_of_type(python_type(value))
            raise TypeError(
                f"{method_name}() argument must be read-write bytes-like"
                f" object, not '{name}'"
            )
        try:
            view = memoryview(value)  # type: ignore[arg-type]
        except TypeError:
            name = name_of_type(type(value))
            raise TypeError(
                f"{method_name}() argument must be read-write bytes-like"
                f" object, not '{name}'"
            ) from None
        if view.readonly or not view.c_contiguous:
            name = name_of_type(type(value))
            raise TypeError(
                f"{method_name}() argument must be read-write bytes-like"
                f" object, not '{name}'"
            )
        return False, view.cast("B")


def _make_byte_array(seq: object) -> SymbolicByteArray:
    with NoTracing():
        return SymbolicByteArray(seq)


def _concrete_bytes(value: object) -> Optional[bytes]:
    with NoTracing():
        if type(value) is bytes:
            return value
        if type(value) is bytearray:
            return bytes(value)
        if isinstance(value, (list, tuple)):
            if all(type(item) is int for item in value):
                try:
                    return bytes(value)
                except ValueError:
                    return None
            return None
        if isinstance(value, (SymbolicBytes, SymbolicByteArray)):
            return _concrete_bytes(value.inner)
        if isinstance(value, SliceView):
            if type(value.start) is not int or type(value.stop) is not int:
                return None
            base = _concrete_bytes(value.seq)
            return None if base is None else base[value.start : value.stop]
        if isinstance(value, SequenceConcatenation):
            first = _concrete_bytes(value._first)
            second = _concrete_bytes(value._second)
            return None if first is None or second is None else first + second
        return None


class BackedBytesIO(BufferedIOBase, CrossHairValue):
    @assert_tracing(True)
    def __init__(
        self,
        initial_bytes: object = b"",
        pos: int = 0,
    ):
        pos = as_index(pos)
        if pos < 0:
            raise ValueError
        if initial_bytes is None:
            seq: object = []
        else:
            seq = _bytes_like_sequence(initial_bytes)
        self._contents = _make_byte_array(seq)
        self._pos = pos
        self._exports = 0

    def __repr__(self):
        with NoTracing():
            if "_contents" not in self.__dict__:
                return object.__repr__(self)
            contents = realize(SymbolicBytes(self._contents))
            pos = realize(self._pos)
        if pos == 0:
            return f"BackedBytesIO({contents!r})"
        return f"BackedBytesIO({contents!r}, pos={pos!r})"

    def __ch_pytype__(self):
        return BytesIO

    def _snapshot(self) -> bytes:
        with NoTracing():
            concrete = _concrete_bytes(self._contents)
            if concrete is not None:
                return concrete
            return SymbolicBytes(self._contents)  # type: ignore[return-value]

    def __ch_realize__(self) -> BytesIO:
        with NoTracing():
            contents = realize(self._snapshot())
            pos = realize(self._pos)
            closed = self.closed
            bio = BytesIO(contents)
            if pos:
                bio.seek(pos)
            if closed:
                bio.close()
            return bio

    def __ch_deep_realize__(self, memo: Dict) -> BytesIO:
        return self.__ch_realize__()

    def __getstate__(self):
        self._check_closed()
        return (self.getvalue(), self._pos, None)

    def __setstate__(self, state):
        contents, pos, _ = state
        self._contents = _make_byte_array(_bytes_like_sequence(contents))
        self._pos = pos
        self._exports = 0

    def __deepcopy__(self, memo: Dict) -> "BackedBytesIO":
        new = BackedBytesIO.__new__(BackedBytesIO)
        new._contents = _make_byte_array(self._contents.inner)
        new._pos = self._pos
        new._exports = 0
        memo[id(self)] = new
        if self.closed:
            new.close()
        return new

    def __copy__(self) -> "BackedBytesIO":
        return self.__deepcopy__({})

    def _check_closed(self) -> None:
        if self.closed:
            raise ValueError(_CLOSED_MESSAGE)

    def _check_exports(self) -> None:
        if self._exports:
            raise BufferError(_EXPORTS_MESSAGE)

    def close(self) -> None:
        if self.closed:
            return
        if "_exports" not in self.__dict__:
            super().close()
            return
        self._check_exports()
        super().close()

    def flush(self) -> None:
        self._check_closed()

    def readable(self) -> bool:
        self._check_closed()
        return True

    def writable(self) -> bool:
        self._check_closed()
        return True

    def seekable(self) -> bool:
        self._check_closed()
        return True

    def isatty(self) -> bool:
        self._check_closed()
        return False

    def tell(self) -> int:
        self._check_closed()
        return self._pos

    def getvalue(self) -> bytes:
        self._check_closed()
        return self._snapshot()

    def getbuffer(self) -> memoryview:
        self._check_closed()
        with NoTracing():
            return _BackedBytesIOBufferView(self, self._contents)  # type: ignore[return-value]

    def _end_of_read(self, size: Optional[int]) -> int:
        if size is None:
            return len(self._contents)
        return len(self._contents) if size < 0 else self._pos + size

    def _read_size(self, size: Optional[int]) -> Optional[int]:
        if size is None:
            return None
        return _as_io_index(size, "argument should be integer or None")

    def _read(self, size: Optional[int]) -> bytes:
        end = self._end_of_read(self._read_size(size))
        self._check_closed()
        contents, pos = self._snapshot(), self._pos
        ret = contents[pos:end]
        self._pos = pos + len(ret)
        return ret

    def read(self, size: Optional[int] = -1) -> bytes:
        return self._read(size)

    def read1(self, size: Optional[int] = -1) -> bytes:
        return self._read(size)

    def readline(self, size: Optional[int] = -1) -> bytes:
        end = self._end_of_read(self._read_size(size))
        self._check_closed()
        contents, pos = self._snapshot(), self._pos
        idx = contents.find(b"\n", pos, end)
        if idx != -1:
            end = idx + 1
        ret = contents[pos:end]
        self._pos = pos + len(ret)
        return ret

    def readlines(self, hint: Optional[int] = -1) -> list:
        self._check_closed()
        hint = _as_readlines_hint(hint)
        lines = []
        total = 0
        while True:
            line = self.readline()
            if len(line) == 0:
                break
            lines.append(line)
            total = total + len(line)
            if all([hint > 0, total >= hint]):
                break
        return lines

    def readinto(self, b: object) -> int:
        return self._readinto_impl(b, "readinto")

    def readinto1(self, b: object) -> int:
        return self._readinto_impl(b, "readinto1")

    def _readinto_impl(self, b: object, method_name: str) -> int:
        symbolic, target = _writable_buffer(b, method_name)
        data = self.read(len(target))
        n = len(data)
        if symbolic:
            target[0:n] = data
            return n
        data_real = realize(data)
        n_real = len(data_real)
        target[:n_real] = data_real
        return n_real

    def write(self, b: object) -> int:
        if sys.version_info >= (3, 13):
            seq = _bytes_like_sequence(b)
        self._check_closed()
        self._check_exports()
        if sys.version_info < (3, 13):
            seq = _bytes_like_sequence(b)
        write_len = len(seq)
        if write_len == 0:
            return 0
        pos = self._pos
        contents = self._contents
        contents_len = len(contents)
        write_bytes = SymbolicBytes(seq)
        if pos > contents_len:
            gap = bytes(pos - contents_len)
            new_contents = contents[:pos] + gap + write_bytes
        elif pos == contents_len:
            new_contents = contents + write_bytes
        else:
            new_contents = contents[:pos] + write_bytes + contents[pos + write_len :]
        self._contents = new_contents
        self._pos = pos + write_len
        return write_len

    def writelines(self, lines: Iterable[object]) -> None:
        self._check_closed()
        for line in lines:
            self.write(line)

    def seek(self, amount: int, whence: int = SEEK_SET) -> int:
        amount, whence = as_index(amount), as_index(whence)
        self._check_closed()
        if whence == SEEK_SET:
            if amount < 0:
                raise ValueError(f"negative seek value {realize(amount)}")
            pos = amount
        elif whence == SEEK_CUR:
            pos = self._pos + amount
            if pos < 0:
                pos = 0
        elif whence == SEEK_END:
            pos = len(self._contents) + amount
            if pos < 0:
                pos = 0
        else:
            raise ValueError(f"invalid whence ({realize(whence)}, should be 0, 1 or 2)")
        self._pos = pos
        return pos

    def truncate(self, size: Optional[int] = None) -> int:
        if sys.version_info >= (3, 14):
            self._check_closed()
            self._check_exports()
        if size is None:
            size = self._pos
        else:
            size = _as_io_index(size, "argument should be integer or None")
        if sys.version_info < (3, 14):
            self._check_closed()
            self._check_exports()
        if size < 0:
            raise ValueError(f"negative size value {realize(size)}")
        if size < len(self._contents):
            self._contents = self._contents[:size]
        return size

    def __enter__(self):
        self._check_closed()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if len(line) == 0:
            raise StopIteration
        return line

    def detach(self):
        raise UnsupportedOperation("detach")

    def fileno(self):
        raise UnsupportedOperation("fileno")


def make_string_io(factory: SymbolicFactory) -> BackedStringIO:
    contents = factory(str)
    newline_mode = factory(Optional[str])
    with ResumedTracing():
        if newline_mode not in (None, "", "\n", "\r", "\r\n"):
            raise IgnoreAttempt
        return BackedStringIO(contents, newline_mode)


def _string_io(initial_value: str = "", newline="\n"):
    return BackedStringIO(initial_value, newline)


def make_bytes_io(factory: SymbolicFactory) -> BackedBytesIO:
    contents = factory(bytes)
    with ResumedTracing():
        return BackedBytesIO(contents)


def _bytes_io(initial_bytes: object = b""):
    return BackedBytesIO(initial_bytes)


def make_registrations() -> None:
    register_type(StringIO, make_string_io)
    register_patch(StringIO, _string_io)
    register_type(BytesIO, make_bytes_io)
    register_patch(BytesIO, _bytes_io)
