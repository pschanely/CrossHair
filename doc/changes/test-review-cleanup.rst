* Fixed several divergences from CPython in symbolic ``struct`` and ``deque``
  operations: ``struct.pack_into`` now writes in place at negative offsets and
  rejects out-of-range or non-integer offsets (it previously grew the buffer);
  ``struct.iter_unpack`` raises argument errors when called rather than when
  iterated, and rejects buffers that are not a multiple of the struct size; and
  ``deque.index`` reports "x is not in deque" (not "list") before Python 3.14.
* ``list.index`` (and ``index`` on symbolic tuples and strings) no longer
  realizes symbolic ``start`` and ``stop`` bounds, and returns the correct
  position when given a ``start`` on a concrete list (it previously returned an
  offset from ``start``).
