* Fixed CrossHair missing counterexamples, and reporting "Confirmed" for conditions
  that have one, when a check at the end of a path had more than one possible
  outcome. This mostly affected calls to ``hash()``, ``repr()``, and functions with
  their own contracts.
