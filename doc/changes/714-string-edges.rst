* Fixed ``\b``, ``\B`` and negative lookbehinds in regular expressions giving
  wrong results at the start and end of symbolic strings.
* Fixed ``re.Pattern.match()`` and ``re.Pattern.fullmatch()`` crashing on some
  patterns when given a symbolic ``pos``.
* ``re.Pattern`` methods now accept any object with an ``__index__`` method as
  ``pos`` or ``endpos``, and raise ``TypeError`` for other objects.
  (`see #714 <https://github.com/pschanely/CrossHair/issues/714>`__)
