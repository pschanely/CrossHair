* ``StateSpace.prefer(expr)`` registers a soft preference that realized values
  and branch decisions try to satisfy. It replaces ``ConstrainedOracle``, which
  is removed. A preference that cannot hold alongside the path and the
  preferences before it is discarded.
* Realizing a value now tries a value satisfying the preferences first, rather
  than rejecting the solver's arbitrary candidates one at a time. Warm-started
  ``hypothesis-crosshair`` iterations previously could take minutes to realize a
  single input.
* Revisiting values realized on earlier iterations no longer costs a solver call
  each when the preferences determine the value.
