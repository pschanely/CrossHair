* Analyzed code can now define an ``Enum``, or any other class whose metaclass
  passes the result of ``dict()`` to ``type.__new__``.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* ``exec()`` now accepts a dictionary made by ``dict()`` as its globals.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* ``dict(arg=1)`` no longer raises ``TypeError``, and ``dict(pairs)`` no longer
  changes when a pair is changed later.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
