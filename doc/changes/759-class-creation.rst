* Analyzed code can now define an ``Enum``, or any other class whose metaclass
  passes the result of ``dict()`` to ``type.__new__``.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* ``exec()`` and ``types.FunctionType()`` now accept a dictionary made by
  ``dict()`` as their globals.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* A class made by ``type(name, bases, namespace)`` now gets the ``__module__`` of
  the calling code, and its attributes are no longer realized.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
* ``dict(arg=1)`` no longer raises ``TypeError``, and ``dict(pairs)`` no longer
  changes when a pair is changed later.
  (`see #759 <https://github.com/pschanely/CrossHair/issues/759>`__)
