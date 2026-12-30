def native_only(n: int) -> int:
    raise AssertionError("registered contract should skip this body")


def cover_registered(n: int) -> int:
    return native_only(n) + 1
