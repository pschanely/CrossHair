* Fixed ``+b``, ``b.real``, ``b.numerator`` and ``b.conjugate()`` returning a
  ``bool`` instead of an ``int`` for a symbolic ``bool``.
  (`see #764 <https://github.com/pschanely/CrossHair/issues/764>`__)
* Fixed ``float()`` of a symbolic decimal string being off by a rounding error
  (for example, ``float(s) == 6.81`` was false for ``s == "6.81"``).
  (`see #764 <https://github.com/pschanely/CrossHair/issues/764>`__)
