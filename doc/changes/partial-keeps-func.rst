* ``functools.partial`` objects created during analysis now keep their
  original ``func``, so code that inspects a partial (such as Hypothesis's
  filter rewriting of ``partial(operator.le, bound)``) behaves as it does
  outside of CrossHair.
