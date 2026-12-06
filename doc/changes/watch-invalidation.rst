 * ``crosshair watch`` and the language server now restart analysis only for the
   files that import a changed file, rather than for every file. Each file's
   analysis effort grows independently. Conditions that have been confirmed or
   refuted are not re-analyzed, and files stop being analyzed once their effort
   reaches its maximum, until something they depend on changes.
 * Fixed the language server's diagnostics and log messages under pygls 2.
