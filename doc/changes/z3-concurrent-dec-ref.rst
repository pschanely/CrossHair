* Fixed occasional crashes (segmentation faults or heap corruption) when another
  Python thread, such as a test runner's or a language server's, runs garbage
  collection while CrossHair is solving.
