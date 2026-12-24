* Fixed ``str()`` and ``repr()`` raising ``TypeError`` on an exception whose
  arguments include a symbolic value (for example, ``str(ValueError(x))`` or
  ``str(KeyError(x))`` for a symbolic ``int``), and on a tuple holding a
  symbolic value (``str((x,))``). CrossHair silently skipped the paths that
  hit these errors; it now explores them, and the result stays symbolic.
  (`see #732 <https://github.com/pschanely/CrossHair/issues/732>`__)
