* Fixed counterexamples being dropped (reported as "cannot confirm") when the
  solver timed out while CrossHair was preparing the counterexample message.
  After a counterexample is found, CrossHair now realizes values from the
  solver's existing model instead of making extra solver checks, which also
  speeds up counterexample reporting.
* Each solver check may now use all of the time left in the current path
  (``--per_path_timeout``), instead of half of the path's timeout. Previously, a
  query that needed more than half of the budget ended the path as unknown,
  which could prevent CrossHair from meeting preconditions that only IEEE float
  semantics satisfy.
* Fixed a ``TypeError`` when repeating a bytes, list, or tuple by a symbolic
  bool (for example, ``b"/" * flag``).
* Fixed an internal error when checking whether a symbolic substring (such as a
  slice with a symbolic start) is in a concrete string.
