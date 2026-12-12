* Added an ``allow_premature_realization`` option to ``proxy_for_type()``.
  Passing ``False`` keeps the new value symbolic during creation, so that
  constraints applied right after creation can still influence it.
