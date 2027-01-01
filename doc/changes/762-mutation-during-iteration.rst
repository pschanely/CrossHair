* Changing a symbolic ``list`` while iterating over it, forward or with
  ``reversed()``, now affects the rest of the loop as it does in CPython.
  (`see #762 <https://github.com/pschanely/CrossHair/issues/762>`__)
* Resizing a symbolic ``dict`` or ``set`` while iterating over it, or over one of
  the dict's views, now raises ``RuntimeError``.
