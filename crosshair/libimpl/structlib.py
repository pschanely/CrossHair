"""
Symbolic implementation of Python's struct module.

Format strings and floats are realized. Symbolic support focuses on
integers (pack/unpack) and byte buffers (unpack).
"""

import struct
import sys
from operator import index
from typing import Any, Iterator, List, Literal, Tuple, Union

from crosshair.core import deep_realize, realize, register_patch
from crosshair.libimpl.builtinslib import _MISSING, lookup_dunder, typeable_value
from crosshair.libimpl.builtinslib.byteslike import SymbolicByteArray, SymbolicBytes
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import name_of_type


def _is_symbolic_buffer(buf: object) -> bool:
    with NoTracing():
        return isinstance(buf, (SymbolicBytes, SymbolicByteArray))


# Format char -> (size in bytes for standard formats, signed for ints)
# For @ native, sizes vary; we use struct.calcsize for those.
_STANDARD_SIZES: dict[str, Tuple[int, bool]] = {
    "x": (1, False),  # pad
    "c": (1, False),  # char
    "b": (1, True),
    "B": (1, False),
    "?": (1, False),  # bool
    "h": (2, True),
    "H": (2, False),
    "i": (4, True),
    "I": (4, False),
    "l": (4, True),
    "L": (4, False),
    "q": (8, True),
    "Q": (8, False),
    "e": (2, False),  # half float
    "f": (4, False),
    "d": (8, False),
    "n": (0, True),  # ssize_t - native only
    "N": (0, False),  # size_t - native only
    "s": (-1, False),  # char[] - count required
    "p": (-1, False),  # pascal string - count required
    "P": (0, False),  # pointer - native only
    "F": (8, False),  # float complex
    "D": (16, False),  # double complex
}


def _parse_format(fmt: Union[str, bytes]) -> Tuple[str, List[Tuple[str, int]]]:
    """
    Parse a concrete struct format string, raising the same errors as CPython.

    Returns (byte_order_prefix, [(format_char, count), ...]).
    """
    struct.calcsize(fmt)
    if isinstance(fmt, bytes):
        fmt = fmt.decode("latin-1")
    fmt = fmt.strip()
    if not fmt:
        return ("@", [])
    idx = 0
    prefix = "@"
    if fmt[0] in "@=<>!":
        prefix = fmt[0]
        idx = 1
    items: List[Tuple[str, int]] = []
    while idx < len(fmt):
        while idx < len(fmt) and fmt[idx] in " \t\n\r\v":
            idx += 1
        if idx >= len(fmt):
            break
        count_str = ""
        while idx < len(fmt) and fmt[idx].isdigit():
            count_str += fmt[idx]
            idx += 1
        count = int(count_str) if count_str else 1
        if idx >= len(fmt):
            raise struct.error("bad char in struct format")
        fc = fmt[idx]
        idx += 1
        if fc in "sp":
            if count == 0 and not count_str:
                count = 1
            items.append((fc, count))
        elif fc in _STANDARD_SIZES.keys():
            if count == 0:
                items.append((fc, 0))
            else:
                for _ in range(count):
                    items.append((fc, 1))
        else:
            raise struct.error("bad char in struct format")
    return (prefix, items)


def _get_item_size(fc: str, count: int, prefix: str) -> int:
    """Get size in bytes for a format item."""
    if fc in _STANDARD_SIZES:
        size, _ = _STANDARD_SIZES[fc]
        if size == -1:
            return count
        if prefix == "@" or size == 0:
            return struct.calcsize(prefix + fc) * count
        return size * count
    raise struct.error("bad char in struct format")


def _item_layout(
    prefix: str, items: List[Tuple[str, int]]
) -> Tuple[List[Tuple[int, int, int, str, int]], int]:
    """Return ([(pad, offset, size, fc, count), ...], total_size)."""
    layout: List[Tuple[int, int, int, str, int]] = []
    offset = 0
    for fc, count in items:
        size = _get_item_size(fc, count, prefix)
        pad = 0
        if prefix == "@":
            # 'b' has size 1, so aligning after it yields fc's alignment.
            align = struct.calcsize("@b0" + fc)
            pad = (-offset) % align
            offset += pad
        layout.append((pad, offset, size, fc, count))
        offset += size
    return layout, offset


def _struct_items_total_size(prefix: str, items: List[Tuple[str, int]]) -> int:
    """Validate format and return total packed size."""
    _, total = _item_layout(prefix, items)
    return total


def _pack_arg_count(items: List[Tuple[str, int]]) -> int:
    """Number of values struct.pack / pack_into expect."""
    return sum(1 for fc, count in items if fc != "x" and (count != 0 or fc in "sp"))


def _is_int_format(fc: str) -> bool:
    return fc in "bBhHiIlLqQnN"


def _is_float_format(fc: str) -> bool:
    return fc in "efdFD"


def _byteorder_for_int(prefix: str) -> Literal["little", "big"]:
    if prefix == "<":
        return "little"
    if prefix in ("@", "="):
        return sys.byteorder
    return "big"


def _calcsize(fmt: Union[str, bytes], /) -> int:
    _check_format_arg(fmt)
    return struct.calcsize(realize(fmt))


def _check_format_arg(fmt: object) -> None:
    if not isinstance(fmt, (str, bytes)):
        raise TypeError(
            "Struct() argument 1 must be a str or bytes object, not "
            + name_of_type(type(fmt))
        )


def _check_readable_buffer_arg(buffer: object) -> None:
    if not isinstance(buffer, (bytes, bytearray, SymbolicBytes, SymbolicByteArray)):
        raise TypeError(
            f"a bytes-like object is required, not '{name_of_type(type(buffer))}'"
        )


def _check_writable_buffer_arg(buffer: object) -> None:
    if not isinstance(buffer, (bytearray, SymbolicByteArray)):
        type_name = name_of_type(type(buffer))
        if sys.version_info >= (3, 15):
            raise TypeError(
                f"pack_into() argument 2 must be read-write bytes-like object, "
                f"not {type_name}"
            )
        raise TypeError(
            f"argument must be read-write bytes-like object, not {type_name}"
        )


def _pack_subfmt(prefix: str, fc: str, count: int) -> str:
    if fc in "sp":
        return prefix + str(count) + fc
    if count != 1:
        return prefix + str(count) + fc
    return prefix + fc


def _pack(fmt, /, *args) -> Union[bytes, SymbolicBytes]:
    _check_format_arg(fmt)
    with NoTracing():
        fmt_arg = realize(fmt)
        prefix, items = _parse_format(fmt_arg)
        layout, _ = _item_layout(prefix, items)
        parts: List[Union[bytes, SymbolicBytes]] = []
        expected_args = _pack_arg_count(items)
        if len(args) != expected_args:
            raise struct.error(
                f"pack expected {expected_args} items for packing (got {len(args)})"
            )
        byteorder = _byteorder_for_int(prefix)
        argi = 0
        for pad, _offset, size, fc, count in layout:
            if pad:
                parts.append(b"\x00" * pad)
            if fc == "x":
                parts.append(b"\x00" * size)
                continue
            if count == 0 and fc not in "sp":
                continue
            val = args[argi]
            argi += 1
            if fc == "c":
                val = realize(val)
                if not isinstance(val, bytes) or len(val) != 1:
                    raise struct.error(
                        "char format requires a bytes object of length 1"
                    )
                parts.append(bytes(val))
            elif fc == "?":
                with ResumedTracing():
                    parts.append(b"\x01" if val else b"\x00")
            elif _is_int_format(fc):
                signed = fc in "bhlqin"
                val = typeable_value(val)
                try:
                    with ResumedTracing():
                        if not isinstance(val, int):
                            if lookup_dunder(type(val), "__index__") is _MISSING:
                                raise struct.error(
                                    "required argument is not an integer"
                                )
                            val = index(val)  # type: ignore[arg-type]
                        if isinstance(val, bool):
                            val = val.__int__()
                        parts.append(int.to_bytes(val, size, byteorder, signed=signed))
                except OverflowError as e:
                    if sys.version_info >= (3, 12):
                        lo = -(1 << (size * 8 - 1)) if signed else 0
                        hi = (
                            (1 << (size * 8 - 1)) - 1
                            if signed
                            else (1 << (size * 8)) - 1
                        )
                        raise struct.error(
                            f"'{fc}' format requires {lo} <= number <= {hi}"
                        ) from e
                    raise struct.error(str(e)) from e
            else:
                subfmt = _pack_subfmt(prefix, fc, count)
                parts.append(struct.pack(subfmt, realize(val)))
        result: List[int] = []
        has_symbolic = False
        for p in parts:
            if isinstance(p, SymbolicBytes):
                result.extend(p)
                has_symbolic = True
            else:
                result.extend(p)
        return SymbolicBytes(result) if has_symbolic else bytes(result)


def _unpack(
    fmt: Union[str, bytes],
    buffer: Union[bytes, bytearray, SymbolicBytes, SymbolicByteArray],
    /,
) -> Tuple[Any, ...]:
    with NoTracing():
        fmt_arg = deep_realize(fmt)
        if not _is_symbolic_buffer(buffer):
            return struct.unpack(fmt_arg, buffer)
        prefix, items = _parse_format(fmt_arg)
        layout, need = _item_layout(prefix, items)
        with ResumedTracing():
            buf_len = len(buffer)
            if buf_len != need:
                raise struct.error(f"unpack requires a buffer of {need} bytes")
        results: List[Any] = []
        byteorder = _byteorder_for_int(prefix)
        for _pad, offset, size, fc, count in layout:
            if fc == "x" or (count == 0 and fc not in "sp"):
                continue
            with ResumedTracing():
                chunk = buffer[offset : offset + size]
            if fc == "c":
                results.append(chunk)
            elif fc == "?":
                chunk = deep_realize(chunk)
                subfmt = _pack_subfmt(prefix, "?", 1)
                results.append(struct.unpack(subfmt, chunk)[0])
            elif _is_int_format(fc):
                signed = fc in "bhlqin"
                with ResumedTracing():
                    unpacked_int = int.from_bytes(chunk, byteorder, signed=signed)
                results.append(unpacked_int)
            elif _is_float_format(fc) or fc in "sp":
                chunk = deep_realize(chunk)
                subfmt = _pack_subfmt(prefix, fc, count)
                results.append(_unpack(subfmt, chunk)[0])
            else:
                chunk = deep_realize(chunk)
                subfmt = _pack_subfmt(prefix, fc, count)
                results.append(_unpack(subfmt, chunk)[0])
        return tuple(results)


# def pack_into(fmt: str | bytes, buffer: WriteableBuffer, offset: int, /, *v: Any) -> None:
def _pack_into(
    fmt: Union[str, bytes],
    buffer=_MISSING,
    offset=_MISSING,
    *args: Any,
) -> None:
    # 3.15 checks the argument count before parsing the format; older versions
    # parsed first, so the observable error differs by version.
    if sys.version_info >= (3, 15):
        got = 1 + (buffer is not _MISSING) + (offset is not _MISSING) + len(args)
        if got < 3:
            raise TypeError(f"pack_into expected at least 3 arguments, got {got}")
    _check_format_arg(fmt)
    fmt_arg = realize(fmt)
    with NoTracing():
        prefix, items = _parse_format(fmt_arg)
    if buffer is _MISSING:
        raise struct.error("pack_into expected buffer argument")
    if offset is _MISSING:
        raise struct.error("pack_into expected offset argument")
    _check_writable_buffer_arg(buffer)
    with NoTracing():
        size = _struct_items_total_size(prefix, items)
        expected_args = _pack_arg_count(items)
        if len(args) != expected_args:
            raise struct.error(
                f"pack_into expected {expected_args} items for packing (got {len(args)})"
            )
    offset = index(offset)
    buf_len = len(buffer)
    if offset < 0:
        if offset + size > 0:
            raise struct.error(f"no space to pack {size} bytes at offset {offset}")
        if offset + buf_len < 0:
            raise struct.error(
                f"offset {offset} out of range for {buf_len}-byte buffer"
            )
        offset += buf_len
    if buf_len - offset < size:
        raise struct.error(
            f"pack_into requires a buffer of at least {size + offset} bytes for "
            f"packing {size} bytes at offset {offset} "
            f"(actual buffer size is {buf_len})"
        )
    buffer[offset : offset + size] = struct.pack(fmt_arg, *args)


def _unpack_from(
    fmt: Union[str, bytes],
    /,
    buffer: Union[bytes, bytearray, SymbolicBytes, SymbolicByteArray],
    offset: int = 0,
) -> Tuple[Any, ...]:
    _check_format_arg(fmt)
    fmt_arg = realize(fmt)
    with NoTracing():
        # Match CPython: Struct/calcsize reject non-ASCII str formats with UnicodeEncodeError
        # before buffer or offset checks.
        size = struct.calcsize(fmt_arg)
    _check_readable_buffer_arg(buffer)
    offset = index(offset)
    if not _is_symbolic_buffer(buffer):
        with NoTracing():
            return struct.unpack_from(fmt_arg, buffer, offset)
    if offset > sys.maxsize or offset < -sys.maxsize - 1:
        raise OverflowError("Python int too large to convert to C ssize_t")
    buf_len = len(buffer)
    if offset < 0:
        if offset + size > 0:
            raise struct.error(
                f"not enough data to unpack {size} bytes at offset {offset}"
            )
        if offset + buf_len < 0:
            raise struct.error(
                f"offset {offset} out of range for {buf_len}-byte buffer"
            )
        offset += buf_len
    if buf_len - offset < size:
        raise struct.error(
            f"unpack_from requires a buffer of at least {size + offset} bytes for "
            f"unpacking {size} bytes at offset {offset} "
            f"(actual buffer size is {buf_len})"
        )
    return _unpack(fmt_arg, buffer[offset : offset + size])


def _iter_unpack(
    fmt: Union[str, bytes],
    buffer: Union[bytes, bytearray, SymbolicBytes, SymbolicByteArray],
    /,
) -> Iterator[Tuple[Any, ...]]:
    _check_format_arg(fmt)
    with NoTracing():
        fmt_arg = deep_realize(fmt)
        size = _calcsize(fmt_arg)
    _check_readable_buffer_arg(buffer)
    if size == 0:
        raise struct.error("cannot iteratively unpack with a struct of length 0")
    if len(buffer) % size != 0:
        raise struct.error(
            f"iterative unpacking requires a buffer of a multiple of {size} bytes"
        )
    return _iter_unpack_chunks(fmt_arg, size, buffer)


def _iter_unpack_chunks(
    fmt: Union[str, bytes],
    size: int,
    buffer: Union[bytes, bytearray, SymbolicBytes, SymbolicByteArray],
) -> Iterator[Tuple[Any, ...]]:
    offset = 0
    is_symbolic = _is_symbolic_buffer(buffer)
    with ResumedTracing() if is_symbolic else NoTracing():
        buf_len = len(buffer)
    while True:
        with ResumedTracing() if is_symbolic else NoTracing():
            if offset + size > buf_len:
                return
            chunk = buffer[offset : offset + size]
            item = _unpack(fmt, chunk) if is_symbolic else struct.unpack(fmt, chunk)
        yield item
        offset += size


def make_registrations() -> None:
    register_patch(struct.calcsize, _calcsize)
    register_patch(struct.pack, _pack)
    register_patch(struct.unpack, _unpack)
    register_patch(struct.pack_into, _pack_into)
    register_patch(struct.unpack_from, _unpack_from)
    register_patch(struct.iter_unpack, _iter_unpack)
