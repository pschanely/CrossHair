* Integers now stay symbolic when formatted without a width or other options, as in
  ``f"{x}"``, ``"{}".format(x)``, and ``"%d" % x``. The same applies to containers and
  other objects that use the default ``__format__``.
