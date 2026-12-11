* Fixed ``could not copy`` reports for arguments whose ``__reduce__`` passes
  symbolic values to a constructor or ``__setstate__`` that checks their types
  (for example, a ``pathlib.PurePath`` built from a symbolic ``str``).
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__)
