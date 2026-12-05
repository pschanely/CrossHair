* Fixed ``round(float, ndigits)`` on symbolic floats: it no longer overflows on
  very large or small ``ndigits``. IEEE-based symbolic floats now round exactly
  like CPython (half to even on the exact binary value) without realizing.
* ``float.as_integer_ratio()`` (and so ``fractions.Fraction(float)``) realizes
  only the sign and exponent of IEEE-based symbolic floats, not the whole value.
