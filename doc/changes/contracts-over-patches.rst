* When ``crosshair check`` applies a contract registered with
  ``register_contract`` (or ``register_modules``), the contract now takes
  precedence over CrossHair's own patch for that function. Previously, the
  contract was silently ignored for functions that CrossHair patches, such as
  ``math.gcd``. Elsewhere, such as in ``crosshair cover``, the patch still
  applies.
* ``register_contract`` now accepts a ``sig`` that renames positional-only
  parameters, and checks ``pre`` and ``post`` only against the signatures in use.
