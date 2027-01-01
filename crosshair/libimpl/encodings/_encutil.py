import codecs
import sys
from typing import Callable, Optional, Tuple, Type

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from collections.abc import ByteString as Buffer

from crosshair.core import realize


class StemEncoder:
    """
    A codec that handles valid input symbolically.

    Input that contains an error is realized and given to the native codec.
    """

    encoding_name: str
    native_encode: Callable[[str, str], Tuple[bytes, int]]
    native_decode: Callable[[Buffer, str, bool], Tuple[str, int]]

    @classmethod
    def _encode_valid(cls, string: str) -> Optional[bytes]:
        """Encode the string, or return None if some character is unencodable."""
        raise NotImplementedError

    @classmethod
    def _decode_valid(cls, byts: Buffer) -> Optional[Tuple[str, int]]:
        """
        Decode the bytes, or return None if they are invalid.

        Returns the decoded text and the number of bytes consumed. An incomplete
        (but so far valid) sequence at the end is not consumed.
        """
        raise NotImplementedError

    @classmethod
    def encode(cls, input: str, errors: str = "strict") -> Tuple[bytes, int]:
        if not (isinstance(input, str) and isinstance(errors, str)):
            raise TypeError
        encoded = cls._encode_valid(input)
        if encoded is None:
            return cls.native_encode(realize(input), realize(errors))
        return encoded, len(input)

    @classmethod
    def decode(
        cls, input: Buffer, errors: str = "strict", final: bool = True
    ) -> Tuple[str, int]:
        if not (isinstance(input, Buffer) and isinstance(errors, str)):
            raise TypeError
        result = cls._decode_valid(input)
        if result is None or (final and result[1] < len(input)):  # type: ignore
            return cls.native_decode(realize(input), realize(errors), realize(final))
        return result

    @classmethod
    def getregentry(cls) -> codecs.CodecInfo:
        return _getregentry(cls)


def _getregentry(stem_encoder: Type[StemEncoder]) -> codecs.CodecInfo:
    class StemIncrementalEncoder(codecs.IncrementalEncoder):
        def encode(self, input: str, final: bool = False) -> bytes:
            return stem_encoder.encode(input, self.errors)[0]

    class StemIncrementalDecoder(codecs.BufferedIncrementalDecoder):
        def _buffer_decode(
            self, input: Buffer, errors: str, final: bool
        ) -> Tuple[str, int]:
            return stem_encoder.decode(input, errors, final)

    class StemStreamWriter(codecs.StreamWriter):
        def encode(self, input: str, errors: str = "strict") -> Tuple[bytes, int]:
            return stem_encoder.encode(input, errors)

        if sys.version_info < (3, 12):

            def write(self, object: str) -> None:
                data = self.encode(object, self.errors)[0]
                try:
                    self.stream.write(data)
                except TypeError:
                    # Native streams can't read symbolic bytes before Python 3.12
                    self.stream.write(realize(data))

    class StemStreamReader(codecs.StreamReader):
        def decode(self, input: Buffer, errors: str = "strict") -> Tuple[str, int]:
            return stem_encoder.decode(input, errors, final=False)

    return codecs.CodecInfo(
        name=stem_encoder.encoding_name,
        encode=stem_encoder.encode,  # type: ignore
        decode=stem_encoder.decode,  # type: ignore
        incrementalencoder=StemIncrementalEncoder,
        incrementaldecoder=StemIncrementalDecoder,
        streamreader=StemStreamReader,
        streamwriter=StemStreamWriter,
    )
