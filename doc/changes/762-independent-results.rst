* ``frozenset(s)``, ``a - b``, and calls to ``s.union()``, ``s.intersection()``,
  and ``s.difference()`` without arguments no longer change when the original
  sets change later.
  (`see #762 <https://github.com/pschanely/CrossHair/issues/762>`__)
* ``replace()``, ``removeprefix()``, ``removesuffix()``, ``partition()``, and
  ``rpartition()`` on a symbolic ``bytearray``, and ``xs * 1`` on a symbolic
  ``list`` or ``array``, now return a new object even when nothing changes.
  (`see #762 <https://github.com/pschanely/CrossHair/issues/762>`__)
