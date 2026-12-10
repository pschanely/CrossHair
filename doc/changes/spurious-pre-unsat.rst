* CrossHair no longer reports "Unable to meet precondition" when the
  preconditions were met but every path was then abandoned (for example,
  because of a path timeout or an unsupported operation).
* A precondition that raises an exception listed in ``raises`` now counts as a
  failed precondition rather than a confirmed path.
