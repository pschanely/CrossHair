* A contract registered with ``register_contract`` (or ``register_modules``) now
  takes precedence over CrossHair's own patch for that function. Previously, the
  contract was silently ignored for functions that CrossHair patches, such as
  ``math.gcd``.
* ``register_contract`` now accepts a ``sig`` that renames positional-only
  parameters, and checks ``pre`` and ``post`` only against the signatures in use.
