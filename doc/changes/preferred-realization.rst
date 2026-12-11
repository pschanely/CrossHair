* Realizing a value while a ``ConstrainedOracle`` holds preferred constraints
  now tries a value satisfying them first, rather than rejecting the solver's
  arbitrary candidates one at a time. Warm-started ``hypothesis-crosshair``
  iterations previously could take minutes to realize a single input.
* ``ConstrainedOracle`` no longer biases branches towards ``False`` when its
  preferred constraints are unsatisfiable on the current path, and needs fewer
  solver calls per decision.
