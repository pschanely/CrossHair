* Fixed counterexamples being dropped (reported as "cannot confirm") when the
  solver timed out while CrossHair was preparing the counterexample message.
  After a counterexample is found, CrossHair now realizes values from the
  solver's existing model instead of making extra solver checks, which also
  speeds up counterexample reporting.
