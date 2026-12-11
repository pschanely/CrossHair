* Realizing a value while a ``ConstrainedOracle`` holds preferred constraints
  now tries a value satisfying them first, rather than rejecting the solver's
  arbitrary candidates one at a time. Warm-started ``hypothesis-crosshair``
  iterations previously could take minutes to realize a single input.
* ``ConstrainedOracle`` now discards a preferred constraint that cannot hold
  alongside the constraints preferred before it, and keeps honoring the rest.
  Previously, one unsatisfiable preference biased every branch towards
  ``False``.
* ``ConstrainedOracle`` needs fewer solver calls per decision; in particular,
  revisiting values realized on earlier iterations no longer costs a solver
  call each when the preferred constraints determine the value.
