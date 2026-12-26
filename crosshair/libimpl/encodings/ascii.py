import codecs
from typing import List, Optional, Tuple

from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.encodings._encutil import Buffer, StemEncoder


class AsciiStemEncoder(StemEncoder):
    encoding_name = "ascii"
    native_encode = staticmethod(codecs.ascii_encode)

    @staticmethod
    def native_decode(byts: Buffer, errors: str, final: bool) -> Tuple[str, int]:
        return codecs.ascii_decode(byts, errors)

    @classmethod
    def _encode_valid(cls, string: str) -> Optional[bytes]:
        byte_ints: List[int] = []
        for ch in string:
            cp = ord(ch)
            if cp >= 0x80:
                return None
            byte_ints.append(cp)
        return SymbolicBytes(byte_ints)  # type: ignore

    @classmethod
    def _decode_valid(cls, byts: Buffer) -> Optional[Tuple[str, int]]:
        chars: List[str] = []
        for cp in byts:  # type: ignore
            if cp >= 0x80:
                return None
            chars.append(chr(cp))
        return ("".join(chars), len(chars))


def getregentry() -> codecs.CodecInfo:
    return AsciiStemEncoder.getregentry()
