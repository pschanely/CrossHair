* ``%`` formatting of ``str`` templates now keeps the results of ``%s`` and ``%r``
  conversions symbolic, instead of realizing every argument. This also applies to
  the ``repr()`` of named tuples.
* Fixed ``%`` formatting of ``str`` templates raising ``TypeError`` when an
  argument's ``__repr__`` or ``__str__`` returned a symbolic string.
  (`see #672 <https://github.com/pschanely/CrossHair/issues/672>`__)
* ``repr()`` now raises ``TypeError``, as CPython does, when ``__repr__`` returns a
  non-string.
* Fixed ``str()``, ``repr()``, and ``ascii()`` raising ``TypeError`` on standard
  containers implemented in C (such as ``deque`` and ``OrderedDict``) that hold
  symbolic values.
