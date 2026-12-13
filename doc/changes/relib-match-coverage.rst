* Fixed several differences between symbolic and real regex matches:
  ``Match.lastindex`` and ``lastgroup`` now name the group that closed last
  (and are ``None`` when no group participated); ``Match.pos`` reports the
  ``pos`` argument of ``search()`` and ``finditer()``; ``pos`` and ``endpos``
  are clamped to the string length; ``start()``, ``end()`` and ``span()``
  accept group names and return ``-1`` for unmatched groups; ``group()``
  rejects negative indices; and ``expand()`` handles escapes and unmatched
  groups.
* Fixed ``re.search()`` missing an empty match at the end of a symbolic
  string, and ``re.sub()`` dropping characters after empty matches.
