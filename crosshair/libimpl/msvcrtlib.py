import sys

from crosshair.core import register_patch, with_realized_args


def make_registrations() -> None:
    if sys.platform == "win32":
        import msvcrt

        # open_osfhandle parses its handle in a way that rejects anything but an
        # int, including a symbolic proxy.
        fn = msvcrt.open_osfhandle
        register_patch(fn, with_realized_args(fn))
