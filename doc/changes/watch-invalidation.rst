 * ``crosshair watch`` and the language server now restart analysis only for the
   files that import a changed file, rather than for every file. Each file's
   analysis effort grows independently. Conditions that have been confirmed or
   refuted are not re-analyzed, and files stop being analyzed once nothing is
   left to learn, until something they depend on changes.
 * In ``crosshair watch`` and the language server, ``--max_uninteresting_iterations``
   now caps how much effort each file receives; previously it was ignored.
 * Fixed the language server's diagnostics and log messages under pygls 2.
