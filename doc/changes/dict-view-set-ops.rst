* Checking whether a symbolic value is ``in`` a ``frozenset``, a dict's
  ``keys()``, or a dict's ``items()`` no longer forces the value to be concrete.
  The same now holds for tuples that contain symbolic values. This also lets
  CrossHair reason about comparisons between symbolic and concrete dict views,
  like ``d.keys() == {1: 2}.keys()``.
* ``isdisjoint()`` on a concrete ``set``, ``frozenset``, or dict view, and
  ``&``, ``|``, ``-``, and ``^`` with a concrete dict view on the left, no
  longer force symbolic values in the other operand to be concrete.
