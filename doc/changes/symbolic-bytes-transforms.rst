* Keep ``bytes`` and ``bytearray`` values symbolic in ``split``, ``rsplit``,
  ``splitlines``, ``ljust``, ``rjust``, ``center``, ``zfill``, ``expandtabs``,
  ``capitalize``, ``title``, and the ``is*`` predicates (``isalnum``,
  ``isalpha``, ``isascii``, ``isdigit``, ``islower``, ``isspace``,
  ``istitle``, ``isupper``), instead of realizing them.
* Fixed symbolic ``str.expandtabs()`` replacing each tab with a fixed number of
  spaces instead of padding to the next tab stop.
* Fixed symbolic ``str.split()`` and ``str.rsplit()`` (without a separator)
  stripping whitespace from the unsplit remainder when ``maxsplit`` is reached.
