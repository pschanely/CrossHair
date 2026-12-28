* Fixed ``BinaryIO`` parameters ending the entire run before Python 3.12.
  ``TextIO`` parameters now provide a readable text stream, and ``IO[bytes]``
  parameters a binary one.
  (`see #765 <https://github.com/pschanely/CrossHair/issues/765>`__)
* Right-shifting an integer by a very large symbolic count no longer computes a
  huge power of two, which ignored the timeout.
