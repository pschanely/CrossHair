* Fixed short-circuiting treating tuples of mutable objects as immutable (and
  running their ``__hash__`` methods) when deciding whether to copy arguments
  for later reconciliation.
