import codecs
from typing import List, Optional, Tuple

from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.encodings._encutil import Buffer, StemEncoder


class Latin1StemEncoder(StemEncoder):
    encoding_name = "iso8859-1"
    native_encode = staticmethod(codecs.latin_1_encode)

    @staticmethod
    def native_decode(byts: Buffer, errors: str, final: bool) -> Tuple[str, int]:
        return codecs.latin_1_decode(byts, errors)

    @classmethod
    def _encode_valid(cls, string: str) -> Optional[bytes]:
        byte_ints: List[int] = []
        for ch in string:
            cp = ord(ch)
            if cp >= 256:
                return None
            byte_ints.append(cp)
        return SymbolicBytes(byte_ints)  # type: ignore

    @classmethod
    def _decode_valid(cls, byts: Buffer) -> Optional[Tuple[str, int]]:
        chars = [chr(cp) for cp in byts]  # type: ignore
        return ("".join(chars), len(chars))


def getregentry() -> codecs.CodecInfo:
    return Latin1StemEncoder.getregentry()
