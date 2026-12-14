* Keep symbolic arguments symbolic in ``bytes`` and ``bytearray`` methods called
  on a concrete receiver (``find``, ``rfind``, ``index``, ``rindex``, ``count``,
  ``replace``, ``startswith``, ``endswith``, ``partition``, ``rpartition``,
  ``removeprefix``, ``removesuffix``, the ``strip`` family, and ``translate``),
  and keep a symbolic separator symbolic in ``bytes.join`` and
  ``bytearray.join``. CrossHair can now find inputs for these arguments
  instead of guessing concrete values.
