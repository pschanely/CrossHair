* Fixed indexing a symbolic ``str`` or ``bytes`` past its end returning an item
  instead of raising ``IndexError``, after comparing it with a longer value.
