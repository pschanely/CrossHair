* The per-path timeout now interrupts traced code only at loop back-edges, so it
  no longer skips ``with`` exits or ``finally`` blocks. Previously, a timeout
  could leave state such as a ``decimal.localcontext`` in effect after the path
  ended.
