* A ``RecursionError`` or ``MemoryError`` raised during symbolic execution is
  now reported only if it also occurs when the inputs are replayed
  concretely. Previously, CrossHair's own stack and memory use could produce
  bogus reports, such as a ``RecursionError`` from ``len(xs * 700)``.
