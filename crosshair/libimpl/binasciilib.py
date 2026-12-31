import base64
import binascii
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from crosshair.core import deep_realize, register_patch
from crosshair.libimpl.builtinslib.byteslike import (
    _ALL_BYTES_TYPES,
    SymbolicBytes,
    buffer_to_raw_bytes,
)
from crosshair.tracers import NoTracing
from crosshair.util import name_of_type

_ORD_OF_NEWLINE = ord("\n")
_ORD_OF_EQUALS = ord("=")

# CPython backported the gh-145264 base64 padding state machine to 3.13.13 and 3.14.4.
_NEW_BASE64_PAD_SEMANTICS = (3, 13, 13) <= sys.version_info < (
    3,
    14,
) or sys.version_info >= (3, 14, 4)

# The standard base64 alphabet (6-bit value -> output character).  Named
# binascii.BASE64_ALPHABET in 3.15+, but we keep our own copy so the default
# argument works on older Pythons too.
_STD_BASE64_ALPHABET = (
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)

_STD_BASE32_ALPHABET = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_BASE32_HEX_ALPHABET = b"0123456789ABCDEFGHIJKLMNOPQRSTUV"


def _bit_chunk_iter(
    seq: Iterable[int], input_bit_size: int, output_bit_size: int
) -> Iterable[int]:
    """Turns a sequence of N-bit integers into a sequence of M-bit integers"""
    accumulated = 0
    bits_accumulated = 0
    input_size = 1 << input_bit_size
    for chunk in seq:
        accumulated = accumulated * input_size + chunk
        bits_accumulated += input_bit_size
        while bits_accumulated >= output_bit_size:
            remaining_bits = bits_accumulated - output_bit_size
            if remaining_bits == 0:
                yield accumulated
                accumulated = bits_accumulated = 0
            else:
                top, bottom = divmod(accumulated, 1 << remaining_bits)
                yield top
                accumulated = bottom
                bits_accumulated = remaining_bits
    if bits_accumulated > 0:
        zero_bits = output_bit_size - bits_accumulated
        yield accumulated * (1 << zero_bits)


def _remap(
    table: Dict[Tuple[int, int], int],
    input_ints: Iterable[int],
    error_type=None,
    error_message=None,
):
    output_ints = []
    padding = 0
    for ch in input_ints:
        for (minval, maxval), target_start in table.items():
            if all([minval <= ch, ch <= maxval]):
                if minval != 0:
                    ch -= minval
                if target_start != 0:
                    ch += target_start
                output_ints.append(ch)
                if padding != 0:
                    raise binascii.Error("Discontinuous padding not allowed")
                break
        else:
            if ch == _ORD_OF_EQUALS:
                padding += 1
            elif error_message:
                raise (error_type or binascii.Error)(error_message)
    return output_ints, padding


def _reverse_map(table: Dict[Tuple[int, int], int]):
    ret = {}
    for (minval, maxval), target_start in table.items():
        ret[(target_start, target_start + maxval - minval)] = minval
    return ret


_DECODE_BASE64_MAP = {
    (ord("A"), ord("Z")): 0,
    (ord("a"), ord("z")): 26,
    (ord("0"), ord("9")): 52,
    (ord("+"), ord("+")): 62,
    (ord("/"), ord("/")): 63,
}
_ENCODE_BASE64_MAP = _reverse_map(_DECODE_BASE64_MAP)


def _decode_map_lookup(table: Dict[Tuple[int, int], int], ch: int) -> Optional[int]:
    for (minval, maxval), target_start in table.items():
        if all([minval <= ch, ch <= maxval]):
            if minval != 0:
                ch -= minval
            if target_start != 0:
                ch += target_start
            return ch
    return None


def _push_base64_value(
    leftchar: int, quad_pos: int, value: int, output_ints: List[int]
) -> Tuple[int, int]:
    leftchar = leftchar * 64 + value
    quad_pos += 1
    if quad_pos == 2:
        top, leftchar = divmod(leftchar, 16)
        output_ints.append(top)
    elif quad_pos == 3:
        top, leftchar = divmod(leftchar, 4)
        output_ints.append(top)
    elif quad_pos == 4:
        output_ints.append(leftchar)
        leftchar = 0
        quad_pos = 0
    return leftchar, quad_pos


def _make_bytes(arg: object) -> Sequence[int]:
    if isinstance(arg, str):
        try:
            return arg.encode("ascii")
        except UnicodeEncodeError:
            raise ValueError("string argument should contain only ASCII characters")
    try:
        return buffer_to_raw_bytes(arg, require_c_contiguous=True)
    except (TypeError, BufferError, ValueError):
        raise TypeError(
            f"argument should be bytes, buffer or ASCII string, not '{name_of_type(type(arg))}'"
        ) from None


def _encode_map_from_alphabet(alphabet, size: int = 64) -> Dict[Tuple[int, int], int]:
    """Build a ``_remap`` table (value range -> output char code) for a custom
    ``alphabet`` of ``size`` characters.  Consecutive values whose characters are
    also consecutive are collapsed into a single range so the mapping stays a
    small set of arithmetic offsets -- which keeps it symbolic-friendly, exactly
    like the standard ``_ENCODE_BASE64_MAP``."""
    alphabet = bytes(alphabet)
    if len(alphabet) != size:
        raise ValueError(f"alphabet must have length {size}")
    table = {}
    v = 0
    while v < size:
        start = v
        while v + 1 < size and alphabet[v + 1] == alphabet[start] + (v + 1 - start):
            v += 1
        table[(start, v)] = alphabet[start]
        v += 1
    return table


def _wrap_lines(output_ints: List[int], wrapcol: int, group_size: int) -> List[int]:
    """
    Insert a newline after every `wrapcol` output characters.

    The width is rounded down to a whole number of `group_size`-character groups
    (minimum one group), and no trailing newline is added.
    """
    width = group_size if wrapcol < group_size else (wrapcol // group_size) * group_size
    wrapped = []
    for idx, ch in enumerate(output_ints):
        if idx and idx % width == 0:
            wrapped.append(_ORD_OF_NEWLINE)
        wrapped.append(ch)
    return wrapped


def _b2a_base64(
    data, /, *, newline=True, wrapcol=0, padded=True, alphabet=_STD_BASE64_ALPHABET
):  # encode
    data = buffer_to_raw_bytes(data, require_c_contiguous=True)
    if alphabet is _STD_BASE64_ALPHABET or bytes(alphabet) == _STD_BASE64_ALPHABET:
        encode_map = _ENCODE_BASE64_MAP
    else:
        encode_map = _encode_map_from_alphabet(alphabet)
    output_ints, _padding_count = _remap(
        encode_map, _bit_chunk_iter(data, input_bit_size=8, output_bit_size=6)
    )
    if padded:
        spillover = len(output_ints) % 4
        if spillover > 0:
            output_ints.extend([_ORD_OF_EQUALS for _ in range(4 - spillover)])
    if wrapcol and output_ints:
        output_ints = _wrap_lines(output_ints, wrapcol, 4)
    if newline:
        output_ints.append(_ORD_OF_NEWLINE)
    return SymbolicBytes(output_ints)


_ENCODE_BASE32_MAP = _encode_map_from_alphabet(_STD_BASE32_ALPHABET, 32)


def _b2a_base32_bytes(
    data: Sequence[int], *, padded=True, wrapcol=0, alphabet=_STD_BASE32_ALPHABET
):
    if alphabet is _STD_BASE32_ALPHABET or bytes(alphabet) == _STD_BASE32_ALPHABET:
        encode_map = _ENCODE_BASE32_MAP
    else:
        encode_map = _encode_map_from_alphabet(alphabet, 32)
    output_ints, _padding_count = _remap(
        encode_map, _bit_chunk_iter(data, input_bit_size=8, output_bit_size=5)
    )
    if padded:
        spillover = len(output_ints) % 8
        if spillover > 0:
            output_ints.extend([_ORD_OF_EQUALS for _ in range(8 - spillover)])
    if wrapcol and output_ints:
        output_ints = _wrap_lines(output_ints, wrapcol, 8)
    return SymbolicBytes(output_ints)


def _b2a_base32(
    data, /, *, padded=True, wrapcol=0, alphabet=_STD_BASE32_ALPHABET
):  # encode
    data = buffer_to_raw_bytes(data, require_c_contiguous=True)
    return _b2a_base32_bytes(data, padded=padded, wrapcol=wrapcol, alphabet=alphabet)


def _base64_module_b32encode(alphabet, s):
    if not (
        isinstance(s, _ALL_BYTES_TYPES)
        and isinstance(alphabet, bytes)
        and len(alphabet) == 32
    ):
        return base64._b32encode(alphabet, s)
    return _b2a_base32_bytes(
        buffer_to_raw_bytes(s, require_c_contiguous=False), alphabet=alphabet
    )


def _check_base32_data_char_count(count: int) -> None:
    if count % 8 in (1, 3, 6):
        raise binascii.Error(
            f"Invalid base32-encoded string: number of data characters ({count}) cannot be 1, 3, or 6 more than a multiple of 8"
        )


def _a2b_base32(
    data,
    /,
    *,
    padded=True,
    alphabet=_STD_BASE32_ALPHABET,
    ignorechars=b"",
    canonical=False,
):  # decode
    if canonical or ignorechars:
        with NoTracing():
            real_data = deep_realize(data)
            real_alphabet = deep_realize(alphabet)
            real_ignorechars = deep_realize(ignorechars)
            real_padded = deep_realize(padded)
            real_canonical = deep_realize(canonical)
            kwargs: dict = {"padded": real_padded}
            if real_alphabet != _STD_BASE32_ALPHABET:
                kwargs["alphabet"] = real_alphabet
            if real_ignorechars:
                kwargs["ignorechars"] = real_ignorechars
            if real_canonical:
                kwargs["canonical"] = True
            return binascii.a2b_base32(real_data, **kwargs)
    data = _make_bytes(data)
    if len(alphabet) != 32:
        raise ValueError("alphabet must have length 32")
    lookup = {
        byte: idx for idx, byte in enumerate(bytes(alphabet)) if byte != _ORD_OF_EQUALS
    }
    values: List[int] = []
    padding = 0
    for ch in data:
        try:
            value = lookup[ch]
        except KeyError:
            if ch != _ORD_OF_EQUALS:
                raise binascii.Error("Only base32 data is allowed") from None
            if not padded:
                raise binascii.Error("Padding not allowed")
            if not values:
                raise binascii.Error("Leading padding not allowed")
            if padding == 0:
                _check_base32_data_char_count(len(values))
            if padding >= (8 - len(values) % 8) % 8:
                raise binascii.Error("Excess padding not allowed")
            padding += 1
            continue
        if padding != 0:
            if (len(values) + padding) % 8 == 0:
                raise binascii.Error("Excess data after padding")
            raise binascii.Error("Discontinuous padding not allowed")
        values.append(value)
    data_char_count = len(values)
    _check_base32_data_char_count(data_char_count)
    leftover = data_char_count % 8
    if padded:
        expected_padding = (8 - leftover) % 8
        if padding < expected_padding:
            raise binascii.Error("Incorrect padding")
    output_ints = list(_bit_chunk_iter(values, input_bit_size=5, output_bit_size=8))
    return SymbolicBytes(output_ints[: data_char_count * 5 // 8])


def _a2b_base64(
    data,
    /,
    *,
    strict_mode: bool = False,
    padded: bool = True,
    alphabet=_STD_BASE64_ALPHABET,
    ignorechars=b"",
    canonical: bool = False,
):  # decode
    # 3.15+ forwards padded/alphabet/ignorechars/canonical through the base64
    # module; older Pythons never pass them, so the extra keywords keep defaults
    # that reproduce the pre-3.15 behavior exactly.
    if canonical or ignorechars:
        # Rare strict-validation paths (RFC 4648 canonical padding bits, and
        # skip-these-characters filtering).  Defer to the real implementation on
        # realized data; the common paths below stay fully symbolic.
        with NoTracing():
            real_data = deep_realize(data)
            real_alphabet = deep_realize(alphabet)
            real_ignorechars = deep_realize(ignorechars)
            real_padded = deep_realize(padded)
            real_canonical = deep_realize(canonical)
            real_strict_mode = deep_realize(strict_mode)
            kwargs: dict = {"strict_mode": real_strict_mode, "padded": real_padded}
            if real_alphabet != _STD_BASE64_ALPHABET:
                kwargs["alphabet"] = real_alphabet
            if real_ignorechars:
                kwargs["ignorechars"] = real_ignorechars
            if real_canonical:
                kwargs["canonical"] = True
            return binascii.a2b_base64(real_data, **kwargs)
    data = _make_bytes(data)
    if alphabet is _STD_BASE64_ALPHABET or bytes(alphabet) == _STD_BASE64_ALPHABET:
        decode_map = _DECODE_BASE64_MAP
    else:
        decode_map = _reverse_map(_encode_map_from_alphabet(alphabet))
    quad_pos = 0
    leftchar = 0
    pads = 0
    data_char_count = 0
    output_ints: List[int] = []

    if _NEW_BASE64_PAD_SEMANTICS:
        for ch in data:
            if ch == _ORD_OF_EQUALS:
                pads += 1
                if quad_pos >= 2 and quad_pos + pads <= 4:
                    continue
                if not strict_mode:
                    continue
                if quad_pos == 1:
                    break
                if quad_pos == 0 and not output_ints:
                    raise binascii.Error("Leading padding not allowed")
                raise binascii.Error("Excess padding not allowed")
            val = _decode_map_lookup(decode_map, ch)
            if val is None:
                if strict_mode:
                    raise binascii.Error("Only base64 data is allowed")
                continue
            if pads and strict_mode:
                if quad_pos + pads == 4:
                    raise binascii.Error("Excess data after padding")
                raise binascii.Error("Discontinuous padding not allowed")
            pads = 0
            data_char_count += 1
            leftchar, quad_pos = _push_base64_value(
                leftchar, quad_pos, val, output_ints
            )
    else:
        padding_started = False
        for i, ch in enumerate(data):
            if i == 0 and strict_mode and ch == _ORD_OF_EQUALS:
                raise binascii.Error("Leading padding not allowed")
            if ch == _ORD_OF_EQUALS:
                padding_started = True
                if sys.version_info >= (3, 12) and strict_mode and quad_pos == 0:
                    raise binascii.Error("Excess padding not allowed")
                if quad_pos >= 2:
                    pads += 1
                    if quad_pos + pads >= 4:
                        if strict_mode and i + 1 < len(data):
                            raise binascii.Error("Excess data after padding")
                        quad_pos = 0
                        break
                continue
            val = _decode_map_lookup(decode_map, ch)
            if val is None:
                if strict_mode:
                    raise binascii.Error("Only base64 data is allowed")
                continue
            if strict_mode and padding_started:
                raise binascii.Error("Discontinuous padding not allowed")
            pads = 0
            data_char_count += 1
            leftchar, quad_pos = _push_base64_value(
                leftchar, quad_pos, val, output_ints
            )

    if quad_pos == 1:
        raise binascii.Error(
            f"Invalid base64-encoded string: number of data characters ({data_char_count}) cannot be 1 more than a multiple of 4"
        )
    if (
        padded
        and quad_pos != 0
        and (not _NEW_BASE64_PAD_SEMANTICS or quad_pos + pads < 4)
    ):
        raise binascii.Error("Incorrect padding")
    return SymbolicBytes(output_ints)


def make_registrations():
    # NOTE: these power the base64 module, so we get that for free
    register_patch(binascii.b2a_base64, _b2a_base64)
    register_patch(binascii.a2b_base64, _a2b_base64)
    if sys.version_info >= (3, 15):
        register_patch(binascii.b2a_base32, _b2a_base32)
        register_patch(binascii.a2b_base32, _a2b_base32)
    else:
        register_patch(base64._b32encode, _base64_module_b32encode)
