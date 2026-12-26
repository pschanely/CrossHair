import codecs
from typing import List, Optional, Tuple

from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.encodings._encutil import Buffer, StemEncoder


def _encode_codepoint(codepoint: int) -> Optional[Tuple[int, ...]]:
    """Return the UTF-8 bytes for a codepoint, or None for a surrogate."""
    if codepoint <= 0b01111111:
        return (codepoint,)
    elif codepoint <= 0b111_11111111:
        return (
            (0b11000000 + ((codepoint >> 6) & 0b00011111)),
            (0b10000000 + (codepoint & 0b00111111)),
        )
    elif codepoint <= 0b11111111_11111111:
        if (codepoint >= 0xD800) & (codepoint <= 0xDFFF):
            return None
        return (
            (0b11100000 + ((codepoint >> 12) & 0b00001111)),
            (0b10000000 + ((codepoint >> 6) & 0b00111111)),
            (0b10000000 + (codepoint & 0b00111111)),
        )
    else:
        return (
            (0b11110000 + ((codepoint >> 18) & 0b00000111)),
            (0b10000000 + ((codepoint >> 12) & 0b00111111)),
            (0b10000000 + ((codepoint >> 6) & 0b00111111)),
            (0b10000000 + (codepoint & 0b00111111)),
        )


class Utf8StemEncoder(StemEncoder):
    encoding_name = "utf-8"
    native_encode = staticmethod(codecs.utf_8_encode)
    native_decode = staticmethod(codecs.utf_8_decode)

    @classmethod
    def _encode_valid(cls, string: str) -> Optional[bytes]:
        byte_ints: List[int] = []
        for ch in string:
            encoded = _encode_codepoint(ord(ch))
            if encoded is None:
                return None
            byte_ints.extend(encoded)
        return SymbolicBytes(byte_ints)  # type: ignore

    @classmethod
    def _decode_valid(cls, byts: Buffer) -> Optional[Tuple[str, int]]:
        chars: List[str] = []
        num_bytes = len(byts)  # type: ignore
        start = 0
        while start < num_bytes:
            byt = byts[start]  # type: ignore
            if byt < 0b10000000:
                chars.append(chr(byt))
                start += 1
                continue
            elif byt < 0b11000000:
                return None
            elif byt < 0b11100000:
                length, cp = 2, byt - 0b11000000
                mincp, maxcp = 0x0080, 0x07FF
            elif byt < 0b11110000:
                length, cp = 3, byt - 0b11100000
                mincp, maxcp = 0x0800, 0xFFFF
            elif byt < 0b11111000:
                length, cp = 4, byt - 0b11110000
                mincp, maxcp = 0x10000, 0x10FFFF
            else:
                return None
            end = start + length
            available_end = min(end, num_bytes)
            for idx in range(start + 1, available_end):
                byt = byts[idx]  # type: ignore
                if not (0b10_000000 <= byt <= 0b10_111111):
                    return None
                cp = (cp * 64) + (byt - 0b10_000000)
            # The codepoints that the available bytes could begin:
            span = 64 ** (end - available_end)
            low = cp * span
            high = low + (span - 1)
            if high < mincp or low > maxcp:
                return None
            if available_end < end:
                break
            if 0xD800 <= cp <= 0xDFFF:
                return None
            chars.append(chr(cp))
            start = end
        return ("".join(chars), start)


def getregentry() -> codecs.CodecInfo:
    return Utf8StemEncoder.getregentry()
