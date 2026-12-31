* Symbolic ``io.StringIO`` objects now check arguments and the closed state like
  CPython does. For example, ``getvalue()`` raises an error on a closed stream,
  ``truncate()`` rejects negative sizes, and ``write()`` rejects ``None``. They also
  have the ``line_buffering`` attribute now.
  (`see #704 <https://github.com/pschanely/CrossHair/issues/704>`__)
