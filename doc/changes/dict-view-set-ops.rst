* Checking whether a symbolic value is ``in`` a ``frozenset``, a dict's
  ``keys()``, or a dict's ``items()`` no longer forces the value to be concrete.
  The same now holds for tuples that contain symbolic values. This also lets
  CrossHair reason about comparisons between symbolic and concrete dict views,
  like ``d.keys() == {1: 2}.keys()``.
* ``isdisjoint()`` on a concrete ``set``, ``frozenset``, or dict view no longer
  forces symbolic values in the other operand to be concrete. Neither do ``&``,
  ``|``, ``-``, and ``^`` with a concrete dict view on the left, when the right
  operand is symbolic or is a list or tuple containing symbolic values.
* Symbolic dict views now report the native view types from ``type()`` and
  ``isinstance()``, have the ``mapping`` attribute (Python 3.10+), and
  realize to native views.
* Fixed ``x in d.items()`` on a symbolic dict raising an error, rather than
  returning ``False``, when ``x`` is not a 2-tuple.
