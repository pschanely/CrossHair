* ``functools.partial`` objects created during analysis now keep their
  original ``func``, so code that inspects a partial (such as Hypothesis's
  filter rewriting of ``partial(operator.le, bound)``) behaves as it does
  outside of CrossHair.
* Converting a symbolic integer to a float, and dividing symbolic integers, now
  raise ``OverflowError`` for results beyond the float range under the default
  (real-number) float model too. Symbolic floats in that model also stay within
  the float range, so realizing them no longer fails with ``OverflowError``.
