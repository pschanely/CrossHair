from crosshair.core import register_patch, with_realized_args


def make_registrations():
    try:
        import lzma
    except ImportError:  # e.g. pyodide, where lzma is a separately loaded package
        return
    # The rest of the lzma module is Python code that uses these two classes.
    for cls in (lzma.LZMACompressor, lzma.LZMADecompressor):
        register_patch(cls, with_realized_args(cls, deep=True))
    for method in (lzma.LZMACompressor.compress, lzma.LZMADecompressor.decompress):
        register_patch(method, with_realized_args(method))
