 * ``crosshair watch`` and ``crosshair server`` now accept
   ``--max_uninteresting_iterations`` (125 by default; zero means no limit). Each
   file is analyzed with N^(1/3), N^(2/3), and then N iterations, so the most
   effort spent on a condition matches
   ``crosshair check`` with the same option.
 * The language server now sends a ``crosshair/status`` notification describing
   its progress on each open file, as described in the IDE integration guide.
