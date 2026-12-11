* Fixed ``getattr()`` and ``hasattr()`` running properties and ``__getattr__``
  without symbolic support.
* Fixed ``%`` formatting failing on some objects whose methods operate on
  symbolic values.
* Encoding a symbolic string with UTF-8 now rejects surrogate characters
  (honoring error handlers such as ``surrogateescape``), and encoding errors
  from the ASCII, Latin-1 and UTF-8 codecs now report the same span and
  message as CPython.
