* Under the IEEE float model, converting between ``int`` and ``float`` and
  comparing an ``int`` with a ``float`` are now modeled exactly for integers
  that fit in 64 bits. CrossHair now finds counterexamples that depend on
  precision lost in ``float(n)``.
