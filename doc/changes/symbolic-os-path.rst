* ``os.path.splitroot()`` and ``os.path.normpath()`` (and so ``pathlib`` path
  parsing) now keep symbolic strings symbolic instead of raising ``TypeError``
  or realizing them, on Python versions where these are C functions.
  ``sys.intern()`` now passes symbolic strings through unchanged.
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__)
