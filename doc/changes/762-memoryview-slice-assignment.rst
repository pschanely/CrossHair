* Fixed slice assignment to symbolic ``memoryview`` objects raising
  ``TypeError`` for omitted bounds, using the wrong offset for negative starts,
  failing to clamp out-of-range bounds to the view, allowing slice writes
  outside empty sub-views, and corrupting data when the source and destination
  overlap.
  (`see #762 <https://github.com/pschanely/CrossHair/issues/762>`__)
