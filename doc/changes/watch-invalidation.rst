 * ``crosshair watch`` and the language server now restart analysis only for the
   files that import a changed file, rather than for every file. Each file's
   analysis effort grows independently. Conditions that have been confirmed or
   refuted are not re-analyzed, and files stop being analyzed once nothing is
   left to learn, until something they depend on changes.
