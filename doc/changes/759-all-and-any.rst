* ``all()`` and ``any()`` no longer read past the item that decides the result, so
  earlier conditions in a generator can guard later ones.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
