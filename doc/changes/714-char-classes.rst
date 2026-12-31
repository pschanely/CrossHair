* Regular expression character classes now match symbolic strings and bytes the
  way ``re`` does: ``\w`` and ``\s`` only match ASCII in bytes patterns, and
  case-insensitive literals and ranges match the same characters as in CPython.
  Case-insensitive ranges such as ``[a-ß]`` no longer raise ``TypeError``.
  (`see #714 <https://github.com/pschanely/CrossHair/issues/714>`__)
