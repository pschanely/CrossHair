* ``os.path.splitroot()`` and ``os.path.normpath()`` (and so ``pathlib`` path
  parsing) now keep symbolic strings symbolic instead of raising ``TypeError``
  or realizing them, on Python versions where these are C functions.
  ``sys.intern()`` now passes symbolic strings through unchanged.
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__)
* ``pathlib`` parameters (``PurePath``, ``PurePosixPath``, ``PureWindowsPath``,
  ``Path`` and the host's concrete ``Path`` class) are now generated from a
  symbolic string, so CrossHair can find counterexamples involving their
  contents. This also fixes a ``TypeError`` for ``Path`` parameters on
  Python 3.15.
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__ and
  `#652 <https://github.com/pschanely/CrossHair/issues/652>`__)
* Fixed ``getattr()`` and ``hasattr()`` running properties and ``__getattr__``
  without symbolic support.
* Fixed objects that cache their own hash (like ``pathlib`` paths) sometimes
  caching a wrong hash during analysis.
* Fixed ``__old__`` snapshots and ``%`` formatting failing on some objects
  whose methods operate on symbolic values.
* Encoding a symbolic string with UTF-8 now rejects surrogate characters
  (honoring error handlers such as ``surrogateescape``), and encoding errors
  from the ASCII, Latin-1 and UTF-8 codecs now report the same span and
  message as CPython.
