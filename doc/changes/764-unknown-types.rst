* ``isinstance()`` and ``issubclass()`` with a union, like
  ``isinstance(x, int | str)``, are no longer always false on symbolic values of
  unknown type.
  (`see #764 <https://github.com/pschanely/CrossHair/issues/764>`__)
* Class patterns in ``match`` statements, like ``case str():``, now match symbolic
  values of unknown type.
  (`see #764 <https://github.com/pschanely/CrossHair/issues/764>`__)
* ``isinstance()`` and ``issubclass()`` on symbolic values of unknown type now
  raise ``TypeError`` for arguments like ``int | list[int]``, as CPython does,
  instead of returning false.
  (`see #764 <https://github.com/pschanely/CrossHair/issues/764>`__)
