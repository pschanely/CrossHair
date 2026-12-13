* Added support for more kinds of parameter annotations: ``typing.Self``,
  ``LiteralString``, ``TypeGuard``/``TypeIs``, ``Never``,
  ``typing_extensions.TypeAliasType``, ``dataclasses.InitVar`` fields,
  ``type[A | B]``, unpacked tuples (``tuple[int, *tuple[str, bool]]``),
  ``*args: *tuple[...]``, and ``**kwargs: Unpack[SomeTypedDict]``.
* Fixed crashes on ``NewType`` and ``type`` statement aliases inside containers
  (e.g. ``list[UserId]``), and on ``type`` statement aliases of ``X | Y`` unions.
* When CrossHair cannot create inputs for a function (because a parameter's
  type is unsupported, or has no concrete subtypes), it now reports why,
  instead of crashing or silently skipping the function.
