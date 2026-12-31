* Garbage collection no longer runs at unpredictable points during an analysis,
  which could stop it as nondeterministic. While CrossHair runs a path,
  automatic collection is paused, and callbacks in ``gc.callbacks`` that were
  registered beforehand (such as Hypothesis's) run without symbolic execution.
  Garbage left by the path is collected when the path ends, so its finalizers
  run symbolically at the same point on every path.
  (`see #753 <https://github.com/pschanely/CrossHair/issues/753>`__)
* A finalizer that makes CrossHair abandon a path during that collection now
  abandons the path instead of being reported as an ignored exception.
