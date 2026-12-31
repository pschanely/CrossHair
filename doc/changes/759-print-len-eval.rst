* ``print(..., file=f)`` now writes to ``f`` itself instead of a copy.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* ``len()`` now finds ``__len__`` on the type of the object, so it works on a
  ``(str, Enum)`` class.
* ``sorted()`` now accepts objects that only define ``__getitem__``, and rejects
  a positional ``key``.
* ``eval()`` no longer sees the caller's local variables when only globals are
  given, and accepts ``globals=`` and ``locals=`` on Python 3.13+.
