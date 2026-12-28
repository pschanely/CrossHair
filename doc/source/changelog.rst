#########
Changelog
#########


Next Version
---------------

.. unreleased-changes


Version 0.0.119
---------------

* Added symbolic support for atomic groups (``(?>...)``) and possessive
  quantifiers (``*+``, ``++``, ``?+``, ``{m,n}+``) in regular expressions.
* Fixed ``RecursionError`` when a regular expression repeats something that
  can match the empty string (for example, ``(?:a*)*`` or ``(a?)+``).
* When a function's type annotations cannot be resolved (for example, a name
  imported only under ``TYPE_CHECKING``), error messages for single-function
  targets (``crosshair search``, ``crosshair diffbehavior``) now name the
  unresolved annotation. ``crosshair cover`` reports such functions as skipped
  (on stderr), and ``crosshair check --list_targets`` reports the unresolved name
  for module-level functions instead of "no conditions".
  (`see #380 <https://github.com/pschanely/CrossHair/issues/380>`__)
* ``crosshair cover``, ``search`` and ``diffbehavior`` now stop exploring a
  function when it performs a blocked side effect, and report the block (with
  its ``--unblock`` hint) on stderr. Previously, ``cover`` generated a test
  expecting ``SideEffectDetected``, which fails outside of CrossHair.
  (`see #388 <https://github.com/pschanely/CrossHair/issues/388>`__)
* Added import-triggered lazy registration via :func:`crosshair.register_lazy_module`
  so optional and deferred ``libimpl`` registrations fire only when their target
  module is imported.
  (`see #430 <https://github.com/pschanely/CrossHair/issues/430>`__)
* Fixed ``os.waitstatus_to_exitcode()`` and ``msvcrt.open_osfhandle()``
  raising ``TypeError`` on Windows when given a symbolic ``int``. The same
  goes for ``os.get_handle_inheritable()``, ``os.set_handle_inheritable()``
  and ``os.waitpid()`` on Windows with Python 3.14+.
  (`see #467 <https://github.com/pschanely/CrossHair/issues/467>`__)
* Fixed CrossHair running ``winreg.DeleteTree()`` (new in Python 3.15) and
  ``winreg.LoadKey()`` for real during analysis. Like the other ``winreg``
  functions that change the registry, they are now blocked side effects.
* Symbolic ``Decimal`` values no longer fix the length and leading digit of
  their coefficient when they are created, and can now be infinite.
  (`see #613 <https://github.com/pschanely/CrossHair/issues/613>`__)
* Fixed ``Decimal.sqrt()``, ``exp()``, ``ln()``, ``log10()``, ``next_plus()``
  and ``next_minus()`` failing on symbolic decimals under the default context.
* Symbolic ``Decimal`` formatting now accepts the format specifiers that
  ``decimal`` does: precisions with leading zeros, and on Python 3.14+,
  widths with leading zeros and fractional digit separators.
* Fixed ``Match.groupdict()`` on symbolic regex matches returning spans and
  omitting unmatched groups, and ``Match.groups()`` ignoring its ``default``
  argument.
* The standard-library support map now measures operations that require a
  callable argument, such as ``functools.reduce``, by passing a concrete function
  in the call.
* Fixed encoding symbolic strings that contain lone surrogates as UTF-8: this now
  raises ``UnicodeEncodeError`` or calls the error handler, as CPython does.
  (`see #669 <https://github.com/pschanely/CrossHair/issues/669>`__)
* Fixed UTF-8, ASCII, and Latin-1 error handling on symbolic values: exceptions and
  error handler results now match CPython, including in incremental codecs.
* Added symbolic support for UTF-8, ASCII, and Latin-1 stream readers and writers.
* ``getattr()``, ``hasattr()``, and ``setattr()`` now run properties,
  ``__getattr__``, and other attribute hooks with symbolic support, matching
  direct attribute access. ``setattr()`` also accepts symbolic attribute names.
  (`see #670 <https://github.com/pschanely/CrossHair/issues/670>`__)
* f-strings now keep symbolic strings returned by ``__str__``, ``__repr__`` and
  ``__format__``, including on Python 3.13+ and with format specs.
  (`see #671 <https://github.com/pschanely/CrossHair/issues/671>`__)
* ``str()``, ``repr()`` and ``format()`` now call ``staticmethod``,
  ``classmethod`` and other descriptor special methods the way Python does.
* Fixed ``str.rstrip()`` on symbolic strings raising ``RecursionError`` when
  stripping a long run of trailing characters.
* Enforce the per-path timeout during long computations that make no symbolic
  decisions, during realization, and within individual solver checks. Such
  stretches could previously run far past ``--per_path_timeout``.
  (`see #677 <https://github.com/pschanely/CrossHair/issues/677>`__)
* Added ``StateSpace.abort()``, which ends the current path with a timeout at
  the next opportunity. It is safe to call from a signal handler.
* Fixed Windows path parsing on symbolic strings treating a character outside
  the Basic Multilingual Plane, followed by a colon, as a drive.
* Fixed ``$`` matching before a trailing newline when ``re.MULTILINE`` is not set.
  (`see #686 <https://github.com/pschanely/CrossHair/issues/686>`__)
* Fixed the Bash example for ``diffbehavior`` to preserve the comparison's
  exit status, forward extra options to CrossHair, and return control to the
  shell if worktree setup fails.
  (`see #724 <https://github.com/pschanely/CrossHair/issues/724>`__)
* Fixed ``str()`` and ``repr()`` raising ``TypeError`` on an exception whose
  arguments include a symbolic value (for example, ``str(ValueError(x))`` or
  ``str(KeyError(x))`` for a symbolic ``int``), and on a tuple holding a
  symbolic value (``str((x,))``). CrossHair silently skipped the paths that
  hit these errors; it now explores them, and the result stays symbolic.
  (`see #732 <https://github.com/pschanely/CrossHair/issues/732>`__)
* Fixed explicit ``object.__str__`` and ``super().__str__()`` calls bypassing
  CrossHair's symbolic ``repr()`` support, and ``str()`` not raising
  ``TypeError`` when ``__str__`` or ``__repr__`` returns a non-string.
* Out-of-range subscripts and ``pop()`` calls on symbolic lists, tuples, deques,
  bytearrays, and arrays now raise ``IndexError`` with CPython's message.
  (`see #732 <https://github.com/pschanely/CrossHair/issues/732>`__)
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
* Added an ``allow_premature_realization`` option to ``proxy_for_type()``.
  Passing ``False`` keeps the new value symbolic during creation, so that
  constraints applied right after creation can still influence it.
* Tests generated by ``crosshair cover --example_output_format=pytest`` now
  import the exception types they expect, and the types of values like
  ``datetime.date(2020, 1, 1)`` and ``Decimal('5')``. Previously, such tests
  failed with ``NameError``. Names that can't be imported, or that would refer
  to different objects in the same file, are not imported.
* The per-path timeout now interrupts traced code only at loop back-edges, so it
  no longer skips ``with`` exits or ``finally`` blocks. Previously, a timeout
  could leave state such as a ``decimal.localcontext`` in effect after the path
  ended.
* Fixed CrossHair missing counterexamples, and reporting "Confirmed" for conditions
  that have one, when a check at the end of a path had more than one possible
  outcome. This mostly affected calls to ``hash()``, ``repr()``, and functions with
  their own contracts.
* Fixed case-insensitive regular expressions on symbolic strings treating escaped
  metacharacters as special: ``\.`` matched any character, and others, like ``\(``,
  raised ``re.error``.
* Fixed counterexamples being dropped (reported as "cannot confirm") when the
  solver timed out while CrossHair was preparing the counterexample message.
  After a counterexample is found, CrossHair now realizes values from the
  solver's existing model instead of making extra solver checks, which also
  speeds up counterexample reporting.
* Each solver check may now use all of the time left in the current path
  (``--per_path_timeout``), instead of half of the path's timeout. Previously, a
  query that needed more than half of the budget ended the path as unknown,
  which could prevent CrossHair from meeting preconditions that only IEEE float
  semantics satisfy.
* Fixed a ``TypeError`` when repeating a bytes, list, or tuple by a symbolic
  bool (for example, ``b"/" * flag``).
* Fixed an internal error when checking whether a symbolic substring (such as a
  slice with a symbolic start) is in a concrete string.
* Checking whether a symbolic value is ``in`` a ``frozenset``, a dict's
  ``keys()``, or a dict's ``items()`` no longer forces the value to be concrete.
  The same now holds for tuples that contain symbolic values. This also lets
  CrossHair reason about comparisons between symbolic and concrete dict views,
  like ``d.keys() == {1: 2}.keys()``.
* ``isdisjoint()`` on a concrete ``set``, ``frozenset``, or dict view no longer
  forces symbolic values in the other operand to be concrete. Neither do ``&``,
  ``|``, ``-``, and ``^`` with a concrete dict view on the left, when the right
  operand is symbolic or is a list or tuple containing symbolic values.
* Symbolic dict views now report the native view types from ``type()`` and
  ``isinstance()``, have the ``mapping`` attribute, and
  realize to native views.
* Fixed ``x in d.items()`` on a symbolic dict raising an error, rather than
  returning ``False``, when ``x`` is not a 2-tuple.
* Dropped support for Python 3.9. CrossHair now requires Python 3.10 or later.
* Symbolic strings now apply Python's final sigma rule in ``str.lower()``,
  ``str.capitalize()``, ``str.title()``, and ``str.swapcase()``: a capital sigma
  at the end of a word lowercases to "ς" rather than "σ".
* Symbolic ``memoryview`` objects now support the context manager protocol, as
  ``bz2.decompress`` and friends require on Python 3.15.
* ``functools.partial`` objects created during analysis now keep their
  original ``func``, so code that inspects a partial (such as Hypothesis's
  filter rewriting of ``partial(operator.le, bound)``) behaves as it does
  outside of CrossHair.
* Converting a symbolic integer to a float, and dividing symbolic integers, now
  raise ``OverflowError`` for results beyond the float range under the default
  (real-number) float model too. Symbolic floats in that model also stay within
  the float range, so realizing them no longer fails with ``OverflowError``.
* Fixed symbolic regular expression matching of repeats whose contents can
  match in more than one way (for example, ``(?:a|ab)*c`` or ``(?:a+)+a``).
* Fixed several differences between symbolic and real regex matches:
  ``Match.lastindex`` and ``lastgroup`` now name the group that closed last
  (and are ``None`` when no group participated); ``Match.pos`` reports the
  ``pos`` argument of ``search()`` and ``finditer()``; ``pos`` and ``endpos``
  are clamped to the string length; ``start()``, ``end()`` and ``span()``
  accept group names and return ``-1`` for unmatched groups; ``group()``
  rejects negative indices; and ``expand()`` handles escapes and unmatched
  groups.
* Fixed ``re.search()`` missing an empty match at the end of a symbolic
  string, and ``re.sub()`` dropping characters after empty matches.
* Formatting a symbolic string with a width, alignment, or precision now keeps the
  result symbolic in f-strings, ``format()``, and ``str.format()``, as it already did
  for ``%`` formatting.
* Keep symbolic arguments symbolic in ``bytes`` and ``bytearray`` methods called
  on a concrete receiver (``find``, ``rfind``, ``index``, ``rindex``, ``count``,
  ``replace``, ``startswith``, ``endswith``, ``partition``, ``rpartition``,
  ``removeprefix``, ``removesuffix``, the ``strip`` family, and ``translate``),
  and keep a symbolic separator symbolic in ``bytes.join`` and
  ``bytearray.join``. CrossHair can now find inputs for these arguments
  instead of guessing concrete values.
* Keep ``bytes`` and ``bytearray`` values symbolic in ``split``, ``rsplit``,
  ``splitlines``, ``ljust``, ``rjust``, ``center``, ``zfill``, ``expandtabs``,
  ``capitalize``, ``title``, and the ``is*`` predicates (``isalnum``,
  ``isalpha``, ``isascii``, ``isdigit``, ``islower``, ``isspace``,
  ``istitle``, ``isupper``), instead of realizing them.
* Fixed symbolic ``str.expandtabs()`` replacing each tab with a fixed number of
  spaces instead of padding to the next tab stop.
* Fixed symbolic ``str.split()`` and ``str.rsplit()`` (without a separator)
  stripping whitespace from the unsplit remainder when ``maxsplit`` is reached.
* ``%`` formatting of ``str`` templates now keeps the results of ``%s`` and ``%r``
  conversions symbolic, instead of realizing every argument. This also applies to
  the ``repr()`` of named tuples.
* Fixed ``%`` formatting of ``str`` templates raising ``TypeError`` when an
  argument's ``__repr__`` or ``__str__`` returned a symbolic string.
  (`see #672 <https://github.com/pschanely/CrossHair/issues/672>`__)
* ``repr()`` now raises ``TypeError``, as CPython does, when ``__repr__`` returns a
  non-string.
* Fixed ``str()``, ``repr()``, and ``ascii()`` raising ``TypeError`` on standard
  containers implemented in C (such as ``deque`` and ``OrderedDict``) that hold
  symbolic values.
* Fixed several divergences from CPython in symbolic ``struct`` and ``deque``
  operations: ``struct.pack_into`` now writes in place at negative offsets and
  rejects out-of-range or non-integer offsets (it previously grew the buffer);
  ``struct.iter_unpack`` raises argument errors when called rather than when
  iterated, and rejects buffers that are not a multiple of the struct size; and
  ``deque.index`` reports "x is not in deque" (not "list") before Python 3.14.
* ``list.index`` (and ``index`` on symbolic tuples and strings) no longer
  realizes symbolic ``start`` and ``stop`` bounds, and returns the correct
  position when given a ``start`` on a concrete list (it previously returned an
  offset from ``start``).


Version 0.0.118
---------------

* Fixed key ordering of mutated symbolic dicts: overwritten keys keep their
  position, and deleted-then-re-added keys move to the end.
  (`see #632 <https://github.com/pschanely/CrossHair/issues/632>`__)
* Fixed ``other | d`` taking values from the wrong operand when ``d`` is a
  symbolic dict, and ``d |= other`` creating a new dict instead of updating
  ``d`` in place.
  (`see #632 <https://github.com/pschanely/CrossHair/issues/632>`__)
* Fixed ``len()`` of a copy of a mutated symbolic dict, and the key order of
  ``dict()`` built from pairs with duplicate keys.
  (`see #632 <https://github.com/pschanely/CrossHair/issues/632>`__)
* ``diffbehavior`` now reports dicts that differ only in key order as different.
  (`see #632 <https://github.com/pschanely/CrossHair/issues/632>`__)
* ``math.floor()``, ``math.ceil()``, and ``math.trunc()`` now keep symbolic
  ``int``, ``float``, and ``bool`` arguments symbolic. Under the IEEE float
  model, ``__floor__``, ``__ceil__``, and ``__trunc__`` now return an ``int``.
  (`see #636 <https://github.com/pschanely/CrossHair/issues/636>`__)
* Symbolic values now report their emulated type's ``__doc__``, ``__class__``,
  and ``dir()``, where they used to report CrossHair's internal proxy class.
  For example, ``inspect.getdoc()`` on a symbolic ``int`` now returns
  ``int``'s docstring.
  (`see #637 <https://github.com/pschanely/CrossHair/issues/637>`__)
* Fixed ``bytes`` and ``bytearray`` ``%`` formatting raising ``TypeError`` for
  symbolic ``int``, ``float``, and ``bool`` arguments.
  (`see #638 <https://github.com/pschanely/CrossHair/issues/638>`__)
* The support map now measures kind-of-object tests (``inspect.isclass()``,
  ``callable()``, ``dataclasses.is_dataclass()``, ``typing.get_args()``, ...)
  on classes, functions, dataclasses and generic aliases, rather than only on
  ``int``.
  (`see #639 <https://github.com/pschanely/CrossHair/issues/639>`__)
* Fixed a ``ValueError`` when generating instances of classes whose ``__new__``
  and ``__init__`` signatures combine ``*args`` with keyword arguments.
* Support ``typing.Literal`` parameters, including inside containers. Numeric
  literal values are modeled as a single symbolic value.
  (`see #646 <https://github.com/pschanely/CrossHair/issues/646>`__)
* Choose among enum members with a balanced search rather than a linear chain of
  decisions.
* Fixed a search slowdown on functions that use floats: CrossHair realized
  other arguments prematurely, exploring several times more paths before
  finding a counterexample.
* Published prebuilt wheels for Linux on aarch64 (ARM), so installing on
  ARM Linux (including Docker on Apple silicon) no longer builds from source.
* ``os.path.splitroot()`` and ``os.path.normpath()`` (and so ``pathlib`` path
  parsing) now keep symbolic strings symbolic instead of raising ``TypeError``
  or realizing them, on Python versions where these are C functions.
  ``sys.intern()`` now passes symbolic strings through unchanged.
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__)
* ``pathlib`` parameters (``PurePath``, ``PurePosixPath``, ``PureWindowsPath``,
  ``Path`` and the host's concrete ``Path`` class) are now generated from a
  symbolic string, so CrossHair can find counterexamples involving their
  contents. This also fixes a ``TypeError`` for ``Path`` parameters on
  Python 3.15.
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__ and
  `#652 <https://github.com/pschanely/CrossHair/issues/652>`__)
* Fixed objects that cache their own hash (like ``pathlib`` paths) sometimes
  caching a wrong hash during analysis.
* CrossHair no longer reports "Unable to meet precondition" when the
  preconditions were met but every path was then abandoned (for example,
  because of a path timeout or an unsupported operation).
* A precondition that raises an exception listed in ``raises`` now counts as a
  failed precondition rather than a confirmed path.
* A ``RecursionError`` or ``MemoryError`` raised during symbolic execution is
  now reported only if it also occurs when the inputs are replayed
  concretely. Previously, CrossHair's own stack and memory use could produce
  bogus reports, such as a ``RecursionError`` from ``len(xs * 700)``.
* Fixed ``could not copy`` reports for arguments whose ``__reduce__`` passes
  symbolic values to a constructor or ``__setstate__`` that checks their types
  (for example, a ``pathlib.PurePath`` built from a symbolic ``str``).
  (`see #650 <https://github.com/pschanely/CrossHair/issues/650>`__)
* Fixed occasional crashes (segmentation faults or heap corruption) when another
  Python thread, such as a test runner's or a language server's, runs garbage
  collection while CrossHair is solving.


Version 0.0.117
---------------

* Check PEP 316 contracts on decorated functions (``functools.wraps``,
  ``functools.lru_cache``, and others that set ``__wrapped__``) against the
  undecorated function, instead of falsely confirming failing postconditions.
  The decorator itself no longer runs during analysis.
  (`see #626 <https://github.com/pschanely/CrossHair/issues/626>`__)
* Under the experimental cvc5 backend, ``float.as_integer_ratio()`` (and so
  ``fractions.Fraction(float)``) realizes IEEE-based symbolic floats instead of
  abandoning the path.
* Fixed ``math.sumprod()`` on generators of symbolic floats losing the
  extended precision of the concrete function.
* Fixed ``round(float, ndigits)`` on symbolic floats: it no longer overflows on
  very large or small ``ndigits``. IEEE-based symbolic floats now round exactly
  like CPython (half to even on the exact binary value) without realizing.
* ``float.as_integer_ratio()`` (and so ``fractions.Fraction(float)``) realizes
  only the sign and exponent of IEEE-based symbolic floats, not the whole value.
 * The language server now requires pygls 2.0 or newer.
 * Fixed the language server under pygls 2, which never reported problems for
   opened files.
 * Fixed the language server on Windows not clearing a file's problems while it
   is being edited.
 * ``crosshair watch`` and the language server now restart analysis only for the
   files that import a changed file, rather than for every file. Each file's
   analysis effort grows independently. Conditions that have been confirmed or
   refuted are not re-analyzed, and files stop being analyzed once their effort
   reaches its maximum, until something they depend on changes.
 * Fixed the language server's diagnostics and log messages under pygls 2.
 * ``crosshair watch`` and ``crosshair server`` now accept
   ``--max_uninteresting_iterations`` (125 by default; zero means no limit). Each
   file is analyzed with N^(1/3), N^(2/3), and then N iterations, so the most
   effort spent on a condition matches
   ``crosshair check`` with the same option.
 * The language server now sends a ``crosshair/status`` notification describing
   its progress on each open file, as described in the IDE integration guide.


Version 0.0.116
---------------

 * Fixed counterexamples and generated tests with invalid syntax when an
   aliased value was passed as a keyword argument. Assignment expressions are
   now parenthesized, as in ``f(a=(v1:=[]), b=v1)``.
   (`see #608 <https://github.com/pschanely/CrossHair/issues/608>`__)
 * Comparing a symbolic list, tuple, dict, set, frozenset, ``bytes``, or
   ``bytearray`` with ``==`` to a concrete value, or to another symbolic
   container of the same type, now stays symbolic, instead of splitting the
   search on each element. (Containers of objects or of IEEE floats still
   compare element by element.)
 * Fixed two symbolic lists (or tuples) with equal contents sometimes
   comparing unequal.
 * Fixed symbolic lists of IEEE floats comparing ``0.0`` and ``-0.0`` as
   unequal, and two NaNs as equal.
 * Fixed symbolic containers of ``int`` treating a non-integral number as one
   of their elements: for example, ``1.5 in t`` could be true for a tuple
   ``t`` containing ``1``, and ``d[1.5]`` could return ``d[1]``.
 * Fixed membership tests and lookups on symbolic containers of ``int``
   raising an error for ``nan`` and ``inf``, as in ``float("inf") in t``.
 * Fixed arguments annotated as ``Tuple[()]`` or ``tuple[()]`` being
   generated as tuples of any length.
 * Fixed ``repr()`` raising ``TypeError`` on a ``time.struct_time`` holding
   symbolic values, such as the result of ``date.timetuple()``.
 * ``repr()`` of a symbolic ``date.isocalendar()`` result now matches
   CPython: ``datetime.IsoCalendarDate(...)``.
 * ``decimal.Decimal(...)`` and ``decimal.Context`` methods now return real
   ``decimal.Decimal`` instances when no argument is symbolic, so these values
   remain ordinary ``Decimal`` objects after analysis.


Version 0.0.115
---------------

 * ``crosshair watch`` and the language server no longer report results for a
   file that was modified while it was being analyzed.
 * Results from paths with approximately modeled values are now re-run with
   concrete values before they're reported. Symbolic floats are modeled with
   real number arithmetic, which previously could produce counterexamples that
   don't actually fail. Such results are reported as the concrete run
   produces them: ``crosshair check`` and ``crosshair watch`` keep searching
   when a counterexample does not reproduce, ``crosshair search`` and
   ``crosshair diffbehavior`` skip results that do not reproduce, and
   ``crosshair cover`` takes return values, exceptions, and coverage from the
   concrete run.
 * Fixed ``crosshair check`` sometimes confirming a condition even though some
   paths were checked only with approximate (real number) float semantics.
 * Faster solving for integer true division (``int / int``) under the
   IEEE float representation. The overflow check is now a linear integer
   comparison instead of a float conversion.
 * Fixed symbolic ``bytearray`` methods (``split``, ``join``, ``capitalize``,
   ``center``, ``title``, and others) returning ``bytes`` instead of
   ``bytearray``. Symbolic dict views on Python < 3.13 are now
   ``dict_keys`` / ``dict_items`` / ``dict_values`` (``collections.abc`` view
   subclasses) and realize to real dict views.
 * Added symbolic ``bytearray.take_bytes`` (Python 3.15+).
 * Fixed ``reversed()`` on a mutated symbolic dict (for example, the result of
   ``|``) yielding overwritten keys twice.
   (`see #518 <https://github.com/pschanely/CrossHair/issues/518>`__)
 * Added ``check --list_targets``, which reports every potential target, whether
   it would be analyzed, and why not, without running the solver. Add ``--json``
   for machine-readable output. (`see #571
   <https://github.com/pschanely/CrossHair/issues/571>`__)
 * Fixed class invariants being checked on ``__init__`` when ``__init__`` has
   its own preconditions.
 * Fixed ``TypedDict`` arguments whose fields are string annotations (as under
   ``from __future__ import annotations``) or ``NotRequired``, which made every
   path with a non-empty instance fail to realize, so ``cover`` reported only
   empty ones. ``ReadOnly`` fields, ``TypedDict`` classes with no required keys,
   and ``typing_extensions.TypedDict`` classes are now handled as well.
   (`see #606 <https://github.com/pschanely/CrossHair/issues/606>`__)
 * Raised the minimum ``typing_extensions`` version to 4.11.0.


Version 0.0.114
---------------

 * Symbolic integers now work with values beyond Python's integer string
   conversion limit (``sys.set_int_max_str_digits``), both in solver
   constraints and when realized. Counterexamples show such integers in
   hexadecimal.
   (`see #285 <https://github.com/pschanely/CrossHair/issues/285>`__)
 * Fixed ``--unblock`` prefixes splitting arguments that contain colons. Use
   ``\:`` for a literal colon; ``\\`` now represents one literal backslash,
   so hand-written UNC prefixes must escape their doubled leading backslashes.
   ``explain()`` emits the escaped form. (`see #588
   <https://github.com/pschanely/CrossHair/issues/588>`__)

 * Fixed Windows argument-specific ``--unblock`` prefixes rejecting subprocesses
   whose arguments contain double quotes, backslash-escaped quotes, or quoted
   trailing backslashes. Prefixes are now matched against the arguments as
   decoded by the Windows C runtime, instead of shlex tokens.
   (`see #586 <https://github.com/pschanely/CrossHair/issues/586>`__)

 * ``base64.b32encode`` and ``base64.b32hexencode`` (and ``binascii.b2a_base32``
   on Python 3.15+) now operate on symbolic bytes. Previously, Python 3.14 was
   very slow on symbolic input, and Python 3.15 realized the input.
   (`see #565 <https://github.com/pschanely/CrossHair/issues/565>`__)

 * ``binascii.a2b_base32`` (and therefore ``base64.b32decode`` and
   ``base64.b32hexdecode``) now operate on symbolic bytes on Python 3.15+.

 * Fixed a crash ("Numeric operation on symbolic while not tracing") when
   realizing an object whose class defines ``__getstate__`` (or
   ``__getnewargs__``/``__getnewargs_ex__``) but inherits the default
   ``__reduce_ex__``, such as an ``attrs`` attribute.
   (`see #509 <https://github.com/pschanely/CrossHair/issues/509>`__)
 * Fixed a crash ("Numeric operation on symbolic while not tracing") in
   ``re.sub`` and ``re.subn`` when given a symbolic string.
   (`see #564 <https://github.com/pschanely/CrossHair/issues/564>`__)
 * Fixed internal errors when analyzed code raises an exception that holds a
   symbolic value, such as ``raise ValueError(x)``, a missing key in an
   ``OrderedDict``, or ``bytes.decode`` failing on symbolic bytes.
   (`see #563 <https://github.com/pschanely/CrossHair/issues/563>`__)
 * Fixed deep copies of symbolic containers sharing their nested mutable objects
   with the original. This caused ``__old__`` to reflect mutations to nested
   objects (producing false counterexamples or hiding real ones), and caused
   ``diffbehavior`` to report differences between identical functions.
   (`see #573 <https://github.com/pschanely/CrossHair/issues/573>`__)
 * Mutation checks (``post[...]``) now compare arguments with ``is`` or ``==``, and report
   an error instead of silently skipping the check when an argument cannot be
   deep-copied (as does reading ``__old__``). Previously, any argument whose class does not define ``__eq__``
   was reported as changed, and mutations of an argument that could not be
   copied went undetected (also in ``__old__``). Arguments of type ``object``
   are now copied for mutation checks and ``__old__``, and symbolic
   ``datetime.timezone`` values can now be copied.
   (see `#580 <https://github.com/pschanely/CrossHair/issues/580>`__,
   `#574 <https://github.com/pschanely/CrossHair/issues/574>`__, and
   `#577 <https://github.com/pschanely/CrossHair/issues/577>`__)
 * Fixed ``random()`` on a ``random.Random`` argument always returning ``0.0``,
   which caused CrossHair to confirm false postconditions.
   (`see #576 <https://github.com/pschanely/CrossHair/issues/576>`__)
 * Fixed several incorrect behaviors of symbolic ``collections.defaultdict``:
   ``in``, ``get()``, ``pop()``, and ``setdefault()`` no longer invoke the
   default factory for missing keys, and ``popitem()`` now removes the most
   recently inserted item.
 * Fixed symbolic ``collections.deque.maxlen`` being a method instead of an
   attribute.
 * Fixed symbolic values exposing CrossHair's internal ``__annotations__``.
   Symbolic lists, tuples, sets, and ``io.StringIO`` objects no longer have an
   ``__annotations__`` attribute, symbolic types report the annotations of the
   type they stand for, and symbolic callables report empty annotations.
   (`see #578 <https://github.com/pschanely/CrossHair/issues/578>`__)
 * Replace black, isort, and flake8 with ruff for linting and formatting.
   (no user-facing changes)


Version 0.0.113
---------------

 * Symbolic regular expression matching now supports numeric and named
   backreferences, including references to groups captured by repeated
   subpatterns and lookarounds. Groups captured inside positive lookarounds are
   now reported on the match object.
   (`see #552 <https://github.com/pschanely/CrossHair/issues/552>`__)

 * Arguments annotated with ``Annotated``, or with a ``type`` statement whose
   value is ``Annotated`` or a subscripted alias, are now analyzed as their
   underlying type instead of stopping analysis with an error.
   (`see #550 <https://github.com/pschanely/CrossHair/issues/550>`__)
 * Floor division, modulo, and ``divmod`` on symbolic floats now match CPython
   when floats are modeled as IEEE doubles. Previously, results could be wrong
   (for example, ``5.0 % 3.0`` produced ``-1.0`` and ``1.0 // 0.1`` produced
   ``10.0``), and the solver could run for minutes past its timeout. These
   operations now realize their operands under that model.
 * Converting a symbolic integer outside the double range to an IEEE-modeled
   float now raises ``OverflowError`` instead of producing infinity. Mixed
   integer/float comparisons remain exact, and integer true division converts
   the exact quotient rather than its operands. (`see #545
   <https://github.com/pschanely/CrossHair/issues/545>`__)
 * Fixed an intermittent internal ``AssertionError`` when generating arguments
   annotated with ``Callable``, and when copying such an argument after all of
   its return values had been used.
   (`see #562 <https://github.com/pschanely/CrossHair/pull/562>`__)


Version 0.0.112
---------------

 * ``struct`` formats with a native byte order (``@``, ``=``, or no prefix) now
   encode and decode integers using the host's byte order, instead of
   big-endian.
 * Symbolic ``deque`` objects now support ``<``, ``<=``, ``>``, and ``>=``.
 * Several standard library functions now accept symbolic arguments instead
   of raising ``TypeError``: ``hashlib.new`` and ``hashlib.scrypt``,
   ``lzma.compress`` and ``lzma.decompress``, and ``pickle.dumps``.
 * ``time.strptime`` and ``datetime.strptime`` with a symbolic format no
   longer break later calls with a concrete format.
 * Comparing or subtracting a symbolic ``date`` and a ``datetime`` now raises
   ``TypeError`` (or, for ``==``, returns ``False``), as it does in CPython.
 * ``int.from_bytes`` on a list now raises ``ValueError`` for values outside
   ``range(0, 256)``.
 * ``array.extend`` keeps the items appended before an out-of-range value,
   and ``array.fromlist`` rejects non-list arguments, as they do in CPython.
 * ``struct.unpack`` on symbolic bytes now raises the same errors as CPython
   for invalid formats, and accepts an empty format.
 * Subtracting a symbolic ``date`` or ``datetime`` from a concrete one, and
   ``astimezone`` with a concrete ``timezone``, no longer raise ``TypeError``.
 * Calling ``utcoffset``, ``tzname``, or ``dst`` on an aware symbolic
   ``datetime`` no longer realizes it unless its ``tzinfo`` is a custom
   ``tzinfo`` subclass.
 * Solver checks on symbolic strings are faster once a Unicode-aware method
   (such as ``upper``, ``isalpha``, or ``strip``) has been used. The Unicode
   tables are now encoded into each expression that uses them, instead of as
   global solver constraints that every later check had to process.


Version 0.0.111
---------------

 * Regular expression matching on symbolic strings no longer slices the string
   at every step of the match, which realized the current offset each time.
   This reduces the number of branches explored on regex-heavy code.
 * ``Pattern.match`` and friends on symbolic strings now return ``None`` when
   ``pos`` exceeds ``endpos``, and clamp negative ``pos`` and ``endpos`` to 0,
   as ``re`` does.
 * Support Python 3.15, and publish wheels for it.
 * Drop support for Python 3.8.
 * ``find`` and ``rfind`` on symbolic strings and bytes now return a symbolic
   index when an ``end`` is given, and ``count`` returns a symbolic total for a
   single-character needle, instead of branching once per position. Among
   other things, this makes ``json.JSONDecodeError`` much cheaper to construct
   for symbolic documents, because it computes its line and column numbers
   this way.
 * Taking an empty prefix of a symbolic string (for example, ``s[0:0]``) no
   longer fixes the string's length.
 * Comparing a sliced symbolic string or symbolic bytes value to another string
   or bytes value with ``==`` now branches once over all characters instead of
   once per character. Parsers that test literals such as ``s[i:i+5] == "false"``
   reach those literals in far fewer paths.
 * On Python 3.12+, instruction-level monitoring is switched on per function
   the first time it runs while tracing, instead of for every function in the
   process. Code that only ever runs while tracing is off (the SMT solver
   bindings, path bookkeeping, and most of CrossHair's own internals) is no
   longer instrumented at all; concrete loops inside such code ran about 8x
   slower before.
 * Ship precomputed sets of code points that have case mappings, numeric
   values, and character classes, alongside the existing Unicode category
   ranges. Previously, the first use of ``str.lower``, ``str.strip``,
   ``str.isdigit`` and similar methods on a symbolic string scanned every
   Unicode code point, which cost about two seconds per process on
   string-heavy code.
 * Ask the SMT solver about only one side of each new branch. CrossHair keeps
   the model from its most recent solver query and reuses it to decide the other
   side, and to realize symbolic values, without further queries. Solver calls
   per branch drop from about two to about one.
 * Build integer bound constraints, branch negations, Unicode character class
   interpretations, and the terms for iterating symbolic sets and dictionaries
   through direct Z3 API calls instead of z3py's operator overloads. The
   resulting expressions are unchanged, but are faster to construct.
 * Reduce the fixed cost of each execution path by about 1.3ms. Function
   patches are now installed once per analyzed condition rather than once per
   path, and ``sys.monitoring`` events are only restarted when a tracing module
   needs them.
 * Fix symbolic tuples misbehaving once an operation produced them. Concatenation,
   repetition, and slicing returned internal sequence structures: they compared
   equal to lists and sets holding the same items, allowed ordering comparisons
   and concatenation with lists, were unhashable, and appeared as
   ``SequenceConcatenation(...)`` or ``SliceView(...)`` in reprs and counterexample
   reports. ``bool()`` of a symbolic tuple raised ``TypeError``. Symbolic tuples now
   wrap their contents the way symbolic lists do. (#516)
 * Concatenating a symbolic ``list`` with a sequence of another type
   (``[1] + (2,)``) now raises ``TypeError``, as in CPython.
 * ``x *= n`` on a symbolic list now repeats it in place, so other references to
   the list see the change.
 * Symbolic ``array.array`` values display as ``array('l', [...])`` instead of as a
   list.
 * One-element tuples display with their trailing comma, ``(1,)``.
 * Fix stepped slices of symbolic tuples and lists (``t[::2]``) ignoring the step
   and returning every item in range.
 * Fix repeating a sliced symbolic ``bytes`` (``b[1:] * 2``) crashing the analysis,
   and repeating a symbolic ``bytearray`` returning ``bytes``.
 * ``date.isocalendar()`` and ``datetime.isocalendar()`` results now realize and
   pickle as plain tuples, as in CPython, instead of keeping symbolic fields.
 * ``cover``, ``diffbehavior``, and ``search`` no longer stop dead when the
   analyzed code behaves nondeterministically. They now skip the offending path,
   keep exploring, print a "not behaving deterministically" notice at the end,
   and exit with status 2. Previously ``cover`` aborted and discarded the
   examples it had already found, while ``diffbehavior`` and ``search`` crashed
   with an uncaught error.
 * Publish a WebAssembly wheel to PyPI, so CrossHair can run in the browser under
   Pyodide 314.x (the ``pyemscripten_2026_0`` platform, CPython 3.14).
   ``micropip.install("crosshair-tool")`` now resolves CrossHair and its
   dependencies without hand-hosted wheel URLs.
 * Detect the C ``_decimal`` extension directly instead of importing
   ``_pydecimal`` to detect its absence. Interpreters that ship ``_decimal``
   but omit the pure-Python ``_pydecimal`` (Pyodide, among others) raised
   ``ModuleNotFoundError`` while registering CrossHair's ``decimal`` support.
 * Skip, rather than abort collection of, the test modules that need an optional
   development dependency. Six modules imported ``numpy`` or ``hypothesis`` at
   module scope (four of them indirectly), so a missing one failed the whole
   test run instead of those modules.
 * Fix mutated symbolic containers comparing unequal to a concrete container of a
   different builtin type. After a mutation (``append``, ``extend``, ``insert``,
   a slice assignment, ...) a container's contents are held as a concatenation of
   pieces, and those pieces were compared with builtin equality, which is
   type-sensitive (``[1] != array("h", [1])``). A mutated symbolic
   ``array.array`` therefore never compared equal to a concrete ``array.array``,
   silently confirming contracts that had counterexamples.
 * Fix ``array.array.extend`` raising ``TypeError: object of type 'generator' has
   no len()``. Values destined for a mutable container are copied out of any
   argument that could change underneath it, but generators (and other
   non-sequence iterables) were passed straight through instead. They are now
   consumed into a list.
 * Fix several ``array.array`` divergences in the symbolic implementation.
   ``frombytes`` is now implemented: it decodes ``itemsize``-byte machine
   values and raises ``ValueError`` when the input length is not a multiple of
   ``itemsize``. (The old ``from_bytes`` helper was not a real ``array.array``
   method, so it is removed.) ``insert`` and item assignment now apply the
   per-typecode bounds check, raising ``OverflowError`` for out-of-range values
   on unsigned arrays, just like CPython. Value bounds for the ``i``, ``I``,
   ``l``, and ``L`` typecodes now match the platform's item size (they were
   previously too narrow). ``+``, ``+=``, and ``extend`` now raise
   ``TypeError`` for arrays of a different typecode, and ``+`` and ``+=`` also
   raise ``TypeError`` for non-array operands, just like CPython.
 * Fix various ``float ** float`` cases. A negative base with a fractional
   exponent (``(-8.0) ** (1/3)``, a ``complex`` concretely) was modeled as a
   real number, which could hang the SMT solver past its timeout.
   ``0 ** 0.0`` gave ``0.0`` instead of ``1.0``, powers involving infinity
   were computed incorrectly (``0.5 ** inf`` gave ``1.0``), and
   exponentiation of IEEE-modeled floats by a symbolic exponent gave up on the
   path. A zero exponent now yields ``1.0`` (leaving the base symbolic), a
   real-modeled base with a small positive integral exponent stays symbolic,
   and all other powers are computed concretely.


Version 0.0.110
---------------

 * Realize a symbolic source string passed to ``compile()`` instead of raising
   ``TypeError``. ``compile()`` (and everything routing through it —
   ``ast.parse``, ``ast.literal_eval``, ``dis.code_info``,
   ``code``/``codeop.compile_command``) needs a concrete source, so a symbolic
   one is now realized before compilation.
 * Fix various ``int ** int`` cases. A negative exponent
   (``5 ** -1``, a ``float`` concretely) was truncated to ``0`` and ``0 ** 0``
   was mis-solved as ``0`` instead of ``1``, while a large positive exponent
   realized to ``None``.
   A zero exponent now yields ``1`` (leaving the base symbolic), a negative one
   falls back to the concrete ``float`` result, and a symbolic exponent is
   realized (it defeats the solver anyway). Excessively large positive exponents
   that could exhaust memory now become skipped paths.
 * Fix ``bytes``/``bytearray`` ``find``/``rfind``/``index``/``rindex`` mishandling
   a large-negative ``start`` (or ``end``) argument. CPython clamps a bound that
   points before the beginning of the sequence to ``0``; the symbolic search
   instead offset the returned index by it, yielding a wrong (often negative)
   result. The adjusted bounds are now clamped like CPython. (``str`` shares the
   same search routine and is corrected too.)
 * Support the optional ``delete`` argument of ``bytes.translate`` /
   ``bytearray.translate``. Passing it previously raised ``TypeError`` (only the
   single translation-table form was modeled).
 * Realize symbolic integer arguments to ``socket.htonl`` / ``ntohl`` / ``htons``
   / ``ntohs`` / ``if_indextoname`` instead of raising ``TypeError``. These C
   helpers reject a symbolic proxy, so the argument is now realized before the
   call.
 * Fix a ``TypeError`` when checking a ``deal`` contract on a function with a
   keyword-only parameter, which was passed to the contract both positionally
   and by keyword. ``*args`` and ``**kwargs`` parameters are now forwarded to
   the contract correctly as well.
 * Fix a ``TypeError`` rendering a function's arguments (e.g. in a counterexample)
   when its ``*args`` or ``**kwargs`` were left unbound.
 * Fix a ``NameError`` when analyzing with ``max_iterations=0``.


Version 0.0.109
---------------

 * Model read-only ``memoryview``\ s. A symbolic ``memoryview`` was always
   backed by a mutable ``bytearray``, so its ``readonly`` flag was never
   ``True`` and writes always succeeded — where a concrete
   ``memoryview(b"...")`` raises ``TypeError``. Symbolic memoryviews now
   choose between a ``bytes`` (read-only) and ``bytearray`` (writable)
   backing. Slicing and realization also preserve the ``readonly`` flag
   (previously a slice of a ``toreadonly()`` view was writable again), and
   slices with a unit step now stay symbolic instead of realizing.
 * Fix out-of-range symbolic subscripts of concrete sequences silently returning
   an element instead of raising ``IndexError``. Indexing a concrete list or tuple
   with a symbolic key forced the key into the set of valid indices, so an
   out-of-range index (e.g. a negative one past ``-len``) could read a wrapped
   element rather than raising. The out-of-range case is now an explicit,
   reachable path. The same correction applies to indexing a concrete ``dict``
   with a symbolic key that may be absent (now reachably raises ``KeyError``).
 * Speed up symbolic subscripts of concrete sequences with primitive elements
   (``int``/``str``/``float``/``bool``). The matching element is now selected with
   an if-then-else chain wrapped directly around the result symbolic, instead of a
   flat disjunction asserted onto the path. The disjunction scaled superlinearly
   with the container size and lingered on the assertion stack to tax every later
   solve on the path; the new encoding is roughly linear and adds no assertion, so
   e.g. ``sampled_from`` over a large table is markedly cheaper.
 * Run subscripting, ``in``, ``.index()``, and ``.count()`` on ``range`` objects
   symbolically when given a symbolic argument. ``range(50)[i]`` with a symbolic
   ``i`` previously realized ``i`` (a solver query per subscript, and the result
   was pinned to a single concrete value); it now returns the symbolic
   ``start + step * i`` as an O(1) constraint. Likewise ``x in range(...)`` and
   ``range(...).index(x)`` now use closed-form bounds-and-divisibility
   constraints instead of realizing or iterating. This applies both to concrete
   ``range`` objects (a hot path for ``hypothesis`` users via
   ``st.sampled_from(range(...))``) and to symbolic ranges with a non-slice
   index.
 * Fix symbolic ``bytes.fromhex``/``bytearray.fromhex`` rejecting uppercase hex
   digits (``A``-``F``) as "non-hexadecimal", where concrete Python accepts them.
   This also made ``urllib.parse.unquote`` unusable symbolically (it builds a
   decode table over uppercase hex).
 * Support ``ipaddress.ip_network`` and ``ipaddress.ip_interface`` on symbolic
   arguments by realizing the argument and deferring to the real factory (they
   coerce via ``__int__``, which rejects a symbolic proxy).
 * Support the ``stat`` mode helpers (``S_ISDIR``, ``S_ISREG``, ``S_IFMT``,
   ``S_IMODE``, ``filemode``, ...) and the ``os`` device-number helpers
   (``major``, ``minor``, ``makedev``) on symbolic integers. These are C
   functions that rejected a symbolic argument outright ("an integer is
   required"); CrossHair now realizes the argument and defers to the real call.
 * Make symbolic ``str.rjust`` solvable instead of stalling the solver. It
   unconditionally built ``fillchar * max(0, width - len(self)) + self``; the
   branch where the receiver already meets the width flowed through that padding
   expression and left the solver hanging when searching for an input matching a
   concrete output. It now returns the receiver unchanged when it already meets
   the width and otherwise pads by the exact difference, mirroring ``str.center``.
 * Fix symbolic floats treating ``0`` (integer) and ``-0.0`` (float) as unequal.
   Cross-type equality involving IEEE float representation used z3's structural
   comparison rather than IEEE equality, so e.g. ``0 == -0.0`` could evaluate to
   ``False``. This surfaced as an unsound counterexample for
   ``st.lists(st.sampled_from([0, 0.0]), unique=True, min_size=1)`` (two "distinct"
   zeros), which could also trip an "Unexpected unsat" error while reporting the
   result.
 * Speed up symbolic subscripts of concrete sequences. Version 0.0.108 added
   negative-index support by including both the non-negative and negative index
   of every element when indexing with a symbolic key. When the index's sign is
   known (e.g. constrained to ``0 <= i < len(seq)``), only the reachable half is
   now generated. This roughly halves the solver cost of indexing into a
   concrete table of numbers or strings; indexing sequences of other objects
   sees a smaller improvement.
 * Run the ``bytes`` and ``bytearray`` search/match methods symbolically instead
   of realizing the whole value first. ``find``, ``rfind``, ``index``, ``rindex``,
   ``count``, ``replace``, ``startswith``, ``endswith``, ``removeprefix``, and
   ``removesuffix`` previously materialized the entire symbolic value to a concrete
   ``bytes`` -- so CrossHair could only fuzz them, never solve for an input. These
   now share the same symbolic codepoint algorithms as ``str``, so e.g.
   ``a.find(b'xy') == 2`` is solvable for a symbolic ``bytes``.
 * Run the ``bytes`` and ``bytearray`` ASCII case and whitespace transforms
   symbolically instead of realizing the whole value first. ``lower``, ``upper``,
   ``swapcase``, ``strip``, ``lstrip``, and ``rstrip`` previously materialized the
   symbolic value to concrete ``bytes``, so CrossHair could only fuzz them. Because
   ``bytes`` case mapping is ASCII-only (unlike ``str``, which needs the full
   Unicode tables), these stay symbolic with plain byte arithmetic, so e.g.
   ``a.lower() == b'hi'`` is now solvable for a symbolic ``bytes``.
 * Fix analysis of ``@staticmethod`` and ``@classmethod`` contracts inherited by a
   subclass that does not override them. Inherited methods have their receiver
   re-typed to the subclass; that rewrite was applied regardless of method kind, so
   a staticmethod's leading ordinary parameter was replaced (``snn(n: int)`` became
   ``snn(n: Subclass)``) and a classmethod received an *instance* where it expected
   the class. Both produced spurious ``EXEC_ERR`` results. An inherited staticmethod
   taking no arguments raised ``IndexError`` outright.


Version 0.0.108
---------------

 * Fix symbolic ``bytearray`` mutation (``append``, ``extend``, ``insert``, and
   ``__setitem__``) accepting values outside ``range(0, 256)``. Storing an
   out-of-range value (e.g. ``ba.append(256)`` or ``ba.extend([-1])``) silently
   succeeded, where concrete Python raises ``ValueError`` -- so CrossHair could
   unsoundly conclude a ``bytearray`` held a byte outside 0..255.
 * Support analysis of functions that take ``re.Match`` parameters. Previously
   this raised CrossHairUnsupported. Do not, however expect this to do much of
   anything useful. (CrossHair can mostly only analyze regex behaviors when the
   pattern is concrete, and an ``re.Match`` object has any pattern.
 * Fix symbolic ``decimal.Decimal`` arguments collapsing to ``Decimal(0)``. The
   symbolic factory built the coefficient from the *codepoints* of the digits
   ``"0"``..``"9"`` (48..57) instead of the digit values ``0``..``9``, so every
   nonzero coefficient was rejected during construction and only zero survived.
 * Fix regular expression matching under the ``re.ASCII`` flag wrongly excluding
   non-ASCII characters from literals, character ranges, and negated sets.
   ``re.ASCII`` restricts only the shorthand classes (``\w``, ``\d``, ``\s``),
   but CrossHair was clipping the whole matched character set to ASCII -- so, for
   example, ``re.compile('[^a]', re.ASCII).search('×')`` found no match and
   ``shlex.quote`` failed to quote strings containing non-ASCII characters.
 * Fix ``bytes`` and ``bytearray`` ``.startswith()``, ``.endswith()``,
   ``.removeprefix()``, and ``.removesuffix()`` raising a spurious ``TypeError``
   ("first arg must be bytes ... not SymbolicBytes") when called with a symbolic
   argument on Python 3.9-3.11. The prefix/suffix argument (including the
   tuple-of-prefixes form) is now realized before being handed to the underlying
   comparison. On Python 3.12+ the buffer protocol masked the issue, so only
   earlier versions were affected.
 * Begin Python 3.15 support, including ``struct``, ``re``, ``copy``,
   ``base64``, and ``unicodedata`` behavior changes in the standard library.
   (towards `#437 <https://github.com/pschanely/CrossHair/issues/437>`__)
 * Skip modeling ``decimal`` when the C ``_decimal`` extension is unavailable and
   the interpreter falls back to the pure-Python ``_pydecimal`` (e.g. Python
   3.15, which unbundled libmpdec, built without a system copy). CrossHair's
   ``Decimal`` shim mirrors the C extension, so modeling it against a different
   runtime could be unsound; concrete decimal code is unaffected, but symbolic
   ``Decimal`` arguments are unsupported on such builds.
 * Fix lexicographic ordering comparisons (``<``, ``<=``, ``>``, ``>=``) for
   symbolic lists and tuples. Symbolic lists previously raised a spurious
   ``TypeError`` for ``<=``/``>``/``>=`` (only ``<`` worked), because the
   ``functools.total_ordering``-generated operators dispatch through
   ``type(self)``, which CrossHair patches to the modeled type (``list``).
   Symbolic variable-length tuples (e.g. ``Tuple[int, ...]``) supported no
   ordering comparisons at all. Both now compare lexicographically and match
   the behavior of the corresponding concrete values.
 * Report ``NotImplementedError`` raised in analyzed code as a real error
   instead of silently treating the path as confirmed. Abstract classes are no
   longer analyzed directly (only their concrete subclasses are, along with any
   static/class methods), and ``@abstractmethod`` stubs are skipped, so genuinely
   abstract members do not produce false positives. A reachable
   ``raise NotImplementedError`` in a concrete method is now surfaced.


Version 0.0.107
---------------

 * Keep the bitwise operators ``&``, ``|``, and ``^`` between symbolic booleans
   symbolic (as logical and/or/xor), instead of upconverting to integers and
   realizing the operands. Previously these forced concrete values, because
   z3's integer sort has no bitwise operators; now they produce a single
   symbolic boolean and the search can still reach both sides.
 * Keep ``date``/``datetime`` leap-year detection symbolic: constructing a
   symbolic date no longer forks on whether its year is a leap year, so the
   year stays unrealized (e.g. both leap and common years remain reachable
   for a single symbolic date).
 * Represent symbolic ``date`` and ``datetime`` values internally by their
   proleptic Gregorian ordinal (days since 0001-01-01), decomposing the
   calendar fields (``year``/``month``/``day``) lazily -- only when a program
   actually reads them. Arithmetic and comparison (``+``/``-`` with a
   ``timedelta``, ``date - date``, ``<``, ``==``) now operate directly on the
   ordinal and stay linear for the solver, so counterexamples involving
   symbolic date/datetime arithmetic -- which previously forced the nonlinear
   calendar conversion into every operation and were slow and timing-flaky --
   are found quickly and reliably (e.g. ``start + timedelta(days=365)``
   landing in the same year on a leap year). A fresh symbolic date is also a
   single bounded integer with no day-validity constraint, since every ordinal
   is a valid date by construction. When a program *does* read a calendar field,
   the ordinal is decomposed into fresh symbolic ``year``/``month``/``day``
   variables linked back by a single bridge constraint, so field access stays
   non-forking and counterexamples that inspect fields are found far faster
   (e.g. constructing a ``date`` from a symbolic year and reading a field off the
   result).
   (resolves `#428 <https://github.com/pschanely/CrossHair/issues/428>`__)


Version 0.0.106
---------------

  * Compute ``date``/``datetime``/``time``/``timedelta`` comparisons
    (``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``) as single symbolic
    expressions over the component integers, instead of going through tuple
    comparison (which realized each component individually).  CrossHair can now
    directly discover specific dates as counterexamples -- e.g.
    ``post: d != datetime.date(2030, 2, 14)``.
  * **Behavior change:** ``--per_condition_timeout`` and ``--per_path_timeout``
    now measure process CPU time (``time.process_time``) instead of wall-clock
    time (``time.monotonic``). This makes timeouts more reproducible across
    machines and less affected by external CPU contention (e.g. busy CI runners),
    but means a path can run longer in wall-clock terms if the host is loaded.
    There is an internal timeout we configure for Z3 checks (usually equal to
    per_path_timeout * .5) that remains wall-clock, since this is enforced within
    Z3.
    (resolves `#422 <https://github.com/pschanely/CrossHair/issues/422>`__)


Version 0.0.105
---------------

 * Support parameterized generics (e.g. ``Container[int]``) when generating
   proxy objects: ``TypeVar`` bindings are now substituted into the
   constructor signature, and unresolvable forward references no longer
   cause a crash.
   Thank you for your contribution,
   `@rambip <https://github.com/rambip>`_!
   (resolves `#415 <https://github.com/pschanely/CrossHair/issues/415>`__)
 * Move call target normalization into the C tracer for additional speedup.
   Thank you for your contribution,
   `@nyashahama <https://github.com/nyashahama>`_!
 * Move call stack decoding into the C tracer for additional speedup.
   Thank you for your contribution,
   `@michael-schvarcz <https://github.com/michael-schvarcz>`_!
 * Allow realization of ``StringIO`` instances that have already been closed.


Version 0.0.104
---------------

 * Fix bug in StringIO realization when using \r\n newlines
 * Condense string equality checks against concrete strings into a single SMT query.
 * Fix reprs of dictionary view objects under python 3.13+
 * Add `smt_for_unification` capability to support replay of concrete-seeded paths.
   (see `hypothesis-crosshair#26 <https://github.com/pschanely/hypothesis-crosshair/issues/26>`__)


Version 0.0.103
---------------

  * Optimize tracing by avoiding unnecessary exception handling.
    The test suite sees a 28% speedup, and I expect natural use
    cases to benefit even more.
    Thank you for your contribution, `@wushunzhou <https://github.com/wushunzhou>`_!
  * Add some symbolic support for the ``struct`` module: int and bytes can often
    remain symbolic across (un)packing boundaries.
  * Improved symbolic support for ``str.split`` and ``re.split``.


Version 0.0.102
---------------

  * Adjust heuristics for container size realization. CrossHair will now (slightly)
    bias more towards exploration of different sizes.
  * Ensure weakrefs don't become prematurely collected. To make weakrefs more deterministic,
    CrossHair previously returned all weakrefs as empty, but some systems reasonably rely on
    those references working while strong references are held. Instead, we now trigger a
    garbage collection manually directly before accessing a weakref.
    (resolves
    `hypothesis-crosshair #48 <https://github.com/pschanely/hypothesis-crosshair/issues/48>`__ and
    `hypothesis-crosshair #49 <https://github.com/pschanely/hypothesis-crosshair/issues/49>`__)
  * Fix a potential ``CrossHairInternal: smt_fanout options are not exhaustive`` exception
    when calling str.translate on a concrete mapping table.


Version 0.0.101
---------------

  * Support user-defined exceptions for CrossHair's side-effect detection
    mechanism with a new ``--unblock`` command-line option.
    (resolves `#383 <https://github.com/pschanely/CrossHair/issues/383>`__)


Version 0.0.100
---------------

  * Cleanly cap the path tree when nondeterminism is detected while detaching a
    path. This prevents an issue where the non-deterministic path could get
    marked as successfully exhausted.


Version 0.0.99
--------------

  * Properly realize symbolics inside dictionary views (keys(), values(), items())
    when passed across realization boundaries.


Version 0.0.98
--------------

  * Reduce solver calls by remembering integer bounds collected
    during execution.
  * Improve concrete-symbolic datetime interoperability.
  * Support pygls v2 (used for the lsp server)
  * Fix some minor memory leaks in the extension module.
  * Fix incompatibility with z3 v4.15.4.0.
    (see `#381 <https://github.com/pschanely/CrossHair/issues/381>`__)


Version 0.0.97
--------------

  * Added support for Python 3.14


Version 0.0.96
--------------

  * Make some effort to minimize the size of examples produced by the
    ``crosshair cover`` command.
  * Extract a timeout extension capability
    (for use with the hypothesis-crosshair extension)
  * Encourage the cover command to produce smaller inputs.
  * Fix long-time regression: Allow symbolic functions to return different
    values (even when the arguments remain the same). This is especially
    important in zero-argument use cases (e.g. ``time()`` and ``rand()``).
      * Note: This change may cause problems for you if you were previously
        expecting symbolic functions to be "pure".
      * Note: This also impacts symbolics that are dependent on symbolic
        functions, like ``DefaultDict``.
  * Improve performance for indexing into large containers with symbolic
    keys, when the continer values are not atomically SMT-representable.
  * Fix intercept-ability and inspection behaviors for functions producted
    by ``functools.partial()``.
  * Fix some rare issues with ``str.startswith()`` / ``str.endswith()``:
      * Removed error when the real method is explicitly invoked on a symbolic.
      * Corrected the behavior when finding the empty string while using
        start/end to index off the left side of the string.


Version 0.0.95
--------------

  * Corrected some broken behaviors using in-place operators on symbolics
    of type ``object``; especially ``//=`` which incorrectly raised an
    ``AttributeError``.


Version 0.0.94
--------------

  * Add missing support for the `type` statement introduced in Python 3.12.
    (fixes `#362 <https://github.com/pschanely/CrossHair/issues/362>`__)
  * Improve documentation and warning messages for assert-mode checking.
    (inspired by
    `this thread <https://github.com/pschanely/CrossHair/issues/361#issuecomment-3019563904>`__)


Version 0.0.93
--------------

  * Fix a false-positive when using the multi-iterable variant of ``map()``.
  * Fix an unexpected "operation on symbolic while not tracing" internal error
    with user-defined objects that customize some dunder methods like ``__int__()``,
    ``__round__()``, etc.


Version 0.0.92
--------------

  * Fix a diff_behavior regression that could cause CrossHair to decide
    that equivalent sets are different.
    (fixes `#359 <https://github.com/pschanely/CrossHair/issues/359>`__)


Version 0.0.89, 0.0.90, 0.0.91
--------------

  * Yanked or never released, due to publishing issues.


Version 0.0.88
--------------

  * Fix an AttributeError on "FormatStashingValue" after handling a string
    formatting exception.
  * Ensure a symbolic float with a -0.0 value evaluates to False in a boolean
    context.
  * Fix a missing argument error when attempting to copy a concrete date
    object while tracing.


Version 0.0.87
--------------

  * Prevent os.posix_spawn from triggering side-effect detection under
    certain whitelisted modules.
  * Fix a build error on Python 3.13.3 release.
  * Preserve symbolics when masking low bits in all cases.
    (we used to only do this for 0xFF and smaller masks)
    This fixes `hypothesis-crosshair#32 <https://github.com/pschanely/hypothesis-crosshair/issues/32>`__.


Version 0.0.86
--------------

  * Preserve symbolic when indexing a concrete container of atomic values with a
    symbolic index.
    (partly fixes `#332 <https://github.com/pschanely/CrossHair/issues/332>`__)
  * Increase solver timeout after finding a counterexample (so that we can be more
    sure realizing the inputs won't fail)


Version 0.0.85
--------------

  * Do not always realize symbolic booleans on identity comparisons.
  * Start making preparations for Python 3.14 (as of alpha 6)
  * Do not let time functions return ``float("inf")``
    (fixes `#345 <https://github.com/pschanely/CrossHair/issues/345>`__)
  * Do not actually sleep when encountering ``time.sleep()``!
    (fixes `#346 <https://github.com/pschanely/CrossHair/issues/346>`__)


Version 0.0.84
--------------

  * Prevent ``OverflowError: int too large to convert to float`` that can
    happen when running ``crosshair watch`` on some codebases.
    (fixes `#340 <https://github.com/pschanely/CrossHair/issues/340>`__)
  * Added support for untyped namedtuples as arguments.
    CrossHair doesn't ever do much with untyped values, but this fixes an
    issue where attempting to generate them would prevent analysis entirely.
  * Completed our unittest-to-pytest transition. No behavioral changes.
    (fixes `#337 <https://github.com/pschanely/CrossHair/issues/337>`__;
    thanks `aksh16 <https://github.com/aksh16>`__!)
  * Add ``py.typed`` marker to facilitate typed plugin development.
    (fixes `#341 <https://github.com/pschanely/CrossHair/issues/341>`__)


Version 0.0.83
--------------

  * Fix FPRef.is_int AttributeError when using mixed float+int exponentiation.
    (fixes `#336 <https://github.com/pschanely/CrossHair/issues/336>`__)


Version 0.0.82
--------------

  * Preserve symbolics in more math.copysign use cases.
  * Disable stack-based nondeterminism checks.
    In rare cases
    (see `this thread <https://github.com/HypothesisWorks/hypothesis/pull/4034#issuecomment-2606415404>`__),
    the stack-based nondeterminism checks can be overly conservative.
    CrossHair will still check and require that the solver is queried
    deterministically.


Version 0.0.81
--------------

  * Fixes a build issue that could result in corrupted wheels.
    (fixes `#330 <https://github.com/pschanely/CrossHair/issues/330>`__)
    There are no code-level changes in this release.


Version 0.0.80
--------------

  * The ``diffbehavior`` command supports a new command-line option,
    ``--expection_equivalence=ALL|SAME_TYPE|TYPE_AND_MESSAGE`` to configure
    whether raised exceptions are considered different or not.
    (addresses `#234 <https://github.com/pschanely/CrossHair/issues/324>`__;
    thanks `Abhiram98 <https://github.com/Abhiram98>`__!)
  * Continue attempting to treat NaNs/generators as equal for ``diffbehavior``.
    (didn't quite get it right last time)


Version 0.0.79
--------------

  * Treat NaNs and generators with the same contents as equal for the
    purposes of the ``diffbehavior`` command.
    (in most cases; see :ref:`the diffbehavior notes <diff_behavior_caveats>` for more details)
  * Tighten the cases where we suppress exceptions for potentially
    unsupported operations.
    (fixes `#234 <https://github.com/pschanely/CrossHair/issues/234>`__
    and `#322 <https://github.com/pschanely/CrossHair/issues/322>`__)


Version 0.0.78
--------------

  * Support for Python 3.13!
  * Fix a spurious error when passing a symbolic as the 2nd argument to math.copysign.
  * Remove support for checking hypothesis contracts.
    (because it's far more effective to use
    `CrossHair as a hypothesis backend <https://github.com/pschanely/hypothesis-crosshair>`__.)


Version 0.0.77
--------------

  * Remove support for Python 3.7.
  * Prevent boolean combinations of some symbolic frozensets from erroring.
  * Make various improvements to our symbolic support for the ``fractions``
    standard library module.
  * Raise the correct exception type when attempting to parse an int using
    a floating-point base.


Version 0.0.76
--------------

  * Patches an embarassing bug in the prior version's ``math.copysign``
    implementation.


Version 0.0.75
--------------

  * Add symbolic support for ``math.copysign``.
  * Avoid crash when trying to generate a symbolic for the empty tuple type
    (``Tuple[()]``)
  * Fix ``re.Pattern`` symbolic generation. ``re.Match`` generation, which was
    previously nonfunctional, has been explicitly marked as unsupported.
    Note that these only have to do with evaluating contracts on functions that
    consume Pattern or Match objects. More typical usages of regexes, such as
    matching a symbolic string against a concrete pattern remains fully
    supported.


Version 0.0.74
--------------

  * Report NotDeterministic per-condition. Previously, this detection would
    prevent further analysis.
  * Prevent some causes of NotDeterministic when using codebases that rely
    on weakrefs.
    (partially fixes `#313 <https://github.com/pschanely/CrossHair/issues/313>`__)


Version 0.0.73
--------------

  * Avoid "transient value" CrossHairInternal error when generating a
    datastructure that contains itself.
    (partially fixes `#307 <https://github.com/pschanely/CrossHair/issues/307>`__)


Version 0.0.72
--------------

  * Add symbolic support for full-fedelity floating point behaviors.
    Previously, CrossHair would approximate float behavior using
    mathmatical real numbers. Now, CrossHair will (infrequently) attempt
    executions using z3's support for reasoning about floating
    point arithmetic. Unfortunately, this kind of reasoning is
    often slow or impossibly slow, particularly in the presence of
    integer-float conversions.
    Expect to need long run times, and set ``--per_path_timeout=`` to
    many mintes.


Version 0.0.71
--------------

  * Ensure symbolic dictionaries realize to native dictionaries.
    (fixes `#304 <https://github.com/pschanely/CrossHair/issues/304>`__)


Version 0.0.70
--------------

  * Fix error when symbolically indexing into a sequence of unhashable objects.
    (a regression since v0.0.68)


Version 0.0.69
--------------

  * Fix a possible interpreter stack corruption when running in Python 3.12.
  * Fix a potential data corruption during deep realization involving
    short-lived objects.
  * Fix a regression from 0.0.68 in debug logging for SMT decisions.


Version 0.0.68
--------------

  * Intercept frozenset construction so that it can interact better with
    symbolics.
    (fixes `#290 <https://github.com/pschanely/CrossHair/issues/290>`__)
  * Fix a possible under-approximation with a symbolic set when it is
    accessed but not iterated.
  * Improve diversity of index choices when (symbolically) indexing into
    a concrete sequence.
  * Add support for collapsing paths when (symbolically) indexing into a
    concrete sequence that contains duplicates.


Version 0.0.67
--------------

  * Remove the possibility of accidentally shared state when performing
    certain set operations.
    (fixes `#297 <https://github.com/pschanely/CrossHair/issues/297>`__)
  * Avoid z3 parser error when performing a negated comparison between
    a symbolic and nonfinite float.
    (fixes `#292 <https://github.com/pschanely/CrossHair/issues/292>`__)


Version 0.0.66
--------------

  * Fix memoryview construction from symbolic bytes.
  * Fix error constructing int.from_bytes with an unsized iterable argument.
    (fixes `#291 <https://github.com/pschanely/CrossHair/issues/291>`__)
  * Add symbolic support for base64 encode/decode
    (fixes `#293 <https://github.com/pschanely/CrossHair/issues/293>`__)
  * Fix various cases where differently typed symbolic containers would compare
    equal. (e.g. ``[] == ()``)
  * Do not downgrade the entire interpreter's heapq module to the pure-python
    version.


Version 0.0.65
--------------

  * Fix spurious error calling ``abs()`` on a symbolic boolean.
    (fixes `#283 <https://github.com/pschanely/CrossHair/issues/283>`__)
  * Improve performance of int-to-strring conversions
  * Fix incorrect symbolic behavior when parsing a >10 base integer string
  * Fix unexpected error calling zlip.compress on a symbolic byte string
    (fixes `#286 <https://github.com/pschanely/CrossHair/issues/286>`__)
  * Fix NotDeterministic error when attempting to use netmasks from the
    ``ipaddress`` module.
  * Fix an incorrect return value from filehandle write()s in the presence
    of newline transformations.
  * Remove the possibility of accidentally shared state when constructing
    a dictionary from another dictionary.
  * Fix unexpected error when attempting to hash a symbolic frozenset.


Version 0.0.64
--------------

  * Fix re.IGNORECASE when applied to non-simple case transformations.
    (fixes `#274 <https://github.com/pschanely/CrossHair/issues/274>`__)
  * Fix dict() constructor when argument is a Mapping (but not a dict).
    (fixes `#275 <https://github.com/pschanely/CrossHair/issues/275>`__)
  * Add support for bytes-based regexes
    (fixes `#276 <https://github.com/pschanely/CrossHair/issues/276>`__)
  * Fix PurePath when constructed with a symbolic string
    (fixes `#280 <https://github.com/pschanely/CrossHair/issues/280>`__)


Version 0.0.63
--------------

  * Fix unexpected exception when code under analysis uses dict
    (fixes `#279 <https://github.com/pschanely/CrossHair/issues/279>`__)
  * Fix unexpected exception when attempt to use ** on a dictionary with
    symbolic keys.


Version 0.0.62
--------------
  * Fix realization for classes with custom ``__reduce__`` implementations
    (e.g. Fraction)
  * Made adjustments to ensure crosshair modules are reloadable.
  * Add a symbolic implementation of ``math.gcd()``.
  * Avoid crash when using codecs w/o symbolic implementations.
    (fixes `#271 <https://github.com/pschanely/CrossHair/issues/271>`__)


Version 0.0.61
--------------
  * Add missing hash method for symbolic bytes
  * Avoid errors when attempting to use hashlib on symbolics.
  * Support offset/limit args in ``regex.match()``.
  * Add (early) suport for the ``decimal`` module.


Version 0.0.60
--------------
  * Add missing support for most arithmetic float operators when there is
    a symbolic on the right and a non-symbolic on the left.
  * Add symbolic support for alternative bases on the ``int`` constructor.
  * Fix spurious error when calling the ``int`` constructor with the base
    specified as a kyword argument.
  * Handle more cases of calling a native unbound method on a symbolic,
    e.g. ``dict.items(d)``.


Version 0.0.59
--------------
  * Fixed spurious errors when calling math.log (and other math functions)
    (fixes `hypothesis-crosshair#14 <https://github.com/pschanely/hypothesis-crosshair/issues/14>`__)
  * Fixed crash when repr'ing a namedtuple
    (fixes `#267 <https://github.com/pschanely/CrossHair/issues/267>`__)


Version 0.0.58
--------------

  * [**breaking change**] CrossHair will now test ``float`` arguments with
    ``math.nan``, ``math.inf``, and ``-math.inf``.
    This is likely to find new counterexamples in your codebase.
    To avoid these counterexamples, add ``isfinite(x)`` preconditions as appropriate.

    As a temporary measure to give you time to add preconditions, you can avoid this
    behavior entirely by setting an environment variable:
    ``CROSSHAIR_ONLY_FINITE_FLOATS=1``.
    Support for this environment variable will likely be removed in the near future,
    but share your opinions in
    `this discussion <https://github.com/pschanely/CrossHair/discussions/266>`__.


Version 0.0.57
--------------

  * Remove deprecation warnings for Python 3.12


Version 0.0.56
--------------

  * Remove sre_parse deprecation warning in Python 3.11


Version 0.0.55
--------------

  * Upgraded z3 version to 4.13.0.0. (which has binary wheels for apple silicon!)
  * Fixed a bug that caused crosshair to sometimes silently swallow a keyboard
    interrupt.
  * Fixed errors calling repr on various containers with symbolic contents.
  * Implemented days-in-month validity checking as SMT constraints.
    (slightly improves ``datetime.date`` performance)
  * Added a missing type check on the argument to symbolic dictionary's
    ``__or__`` method.


Version 0.0.54
--------------

  * Tweaked reference maangement to remove a memory leak that impacted
    the crosshair plugin for hypothesis.
  * Added support for ``NewType``.
    (fixes `#259 <https://github.com/pschanely/CrossHair/issues/259>`__)


Version 0.0.53
--------------

  * Fixed a regression from v0.0.50 that produced in empty dictionaries
    when constructing from iterators.
    (fixes `#257 <https://github.com/pschanely/CrossHair/issues/257>`__)


Version 0.0.52
--------------

  * Fixed **many** issues revealed by running the
    `hypothesis-jsonschema <https://github.com/python-jsonschema/hypothesis-jsonschema>`__
    test suite using the CrossHair backend. In particular:

    * Support additional arguments passed to set union/intersection/etc.
    * Avoid over-eager KeyError on empty dict.pop with a default.
    * Add support for identity comparisons involving some symbolics.
    * Inline cpython's pure python json implementation
      (instead of destricutively reloading and avoiding the c implementation)
    * Support slices on symbolic range() objects.
    * Support None as a first argument to filter.


Version 0.0.51
--------------

  * Populate several missing methods on symbolic ``set`` instances.
    (this is long overdue - we had large gaps in our test suite there)
  * Add symbolic implementations for ``hex`` and ``fromhex`` for ``bytes``
    instances and friends.


Version 0.0.50
--------------

  * Avoid hashing (and therefore, realizaion) of symbolic values when added to a
    concrete set or as a dictionary key.
    This enables symbolic reasoning is a vast number of realistic use cases, but
    comes with overhead; note that some use cases will be experience degraded
    performance.


Version 0.0.49
--------------

  * Fix regression that removed default timeouts for ``crosshair cover``
    (fixes `#243 <https://github.com/pschanely/CrossHair/issues/243>`__)
  * Avoid error on irrational values, when they can be realized.
    (fixes `#242 <https://github.com/pschanely/CrossHair/issues/242>`__)
  * Add support for ``--max_uninteresting_iterations`` to diffbehavior
  * Fix symbolic StringIO position after overwrite.
  * Fix and clean up command line docs.


Version 0.0.48
--------------

* Make various changes to prepare for Python 3.13 support.
* Use ``sys.montioring`` instead of ``sys.settrace`` in Python 3.12 and later
  for opcode and invocation intercepts.
  (but don't expect a speed boost from this yet)


Version 0.0.47
--------------

* Prevent erroneous TypeError when untyped values are realized to strings
  and concatenated.
  (fixes `#235 <https://github.com/pschanely/CrossHair/issues/235>`__)
* Prevent internal fatal error when attempting to invoke a symbolic integer
  as a function.
  (fixes `#236 <https://github.com/pschanely/CrossHair/issues/236>`__)


Version 0.0.46
--------------

* Add support for Python 3.12.
* Fix counterexample formatting for compound (*a, **kw) parameters.
* Add optimizations for symbolic ``list.index`` calls.
* Check staticmethods on the ``crosshair cover`` command.
* Add support for symbolic writes to concrete StringIO instances.
* Add support for mod, floordiv, & divmod over float point numbers.
* Add support for float arguments to datetime.timedelta.


Version 0.0.45
--------------

* [**breaking change**] Fully re-worked CrossHair's default stopping conditions.
  By default, there is no ``--per_condition_timeout``. Instead, there is a
  default ``--max_uninteresting_iterations=5`` when no other stopping criteria
  has been specified.

  Consider using ``--max_uninteresting_iterations`` instead of timeout options;
  it will invest more time on harder problems, and less time on easier ones.
* ``crosshair watch`` and LSP-based IDE integrations will invest differing
  amounts of time exploring conditions, based on how frequently it is able to
  increase code coverage. (previously, it would invest the same amount of effort
  in each condition) The new behavior should be **much** more effective in
  projects with any reasonable number of conditions!
* Add symbolic support for ``list.index()``.
* Fix a crash when attempting to slice a concrete list using a symbolic step.
* Ensure symbolic ``str.capitalize()`` lowercases characters after the first.
* Fix generated pytest import statements for identifiers nested inside classes.


Version 0.0.44
--------------

* Complete the enum-formatting fix for issue
  `#216 <https://github.com/pschanely/CrossHair/issues/216>`__.
  (not all cases were handled in the previous release)


Version 0.0.43
--------------

* Add multi-target support for  ``crosshair cover``.
  Prior to this, you could only cover a single function at a time.
  So now you can generate tests for a whole source file at once, e.g.
  ``crosshair cover mycode.py --example_output_format=pytest``.
* Emit enums in a form that is more suitable for evaluation later.
  (fixes `#216 <https://github.com/pschanely/CrossHair/issues/216>`__)
* ``crosshair cover`` now includes a check for the exception message when
  producing ``pytest.raises`` blocks.
  (fixes `#217 <https://github.com/pschanely/CrossHair/issues/217>`__;
  thank you `Tomasz Kosiński <https://github.com/azewiusz>`_!)


Version 0.0.42
--------------

* Fixed a long-standing regression: we were missing opportunities for bug
  discovery with subclasses inside container types.


Version 0.0.41
--------------

* Add ``--output_all_examples`` option for outputting every example with
  a new best score when optimizing with the ``crosshair search`` command.


Version 0.0.40
--------------

* Ensure that Ctrl-C is never considered an exception produced by the code under
  analysis.
  (fixes `#206 <https://github.com/pschanely/CrossHair/issues/206>`__)
* Make ``crosshair watch`` Show tracebacks for errors during import.
  (fixes `#202 <https://github.com/pschanely/CrossHair/issues/202>`__)
* Add ``--argument_formatter`` option to customize the output of the
  ``crosshair search`` command.


Version 0.0.39
--------------

* Introduce path search heuristic based on code coverage.
* Optimize containment checks in symbolic strings.
  (fixes `#207 <https://github.com/pschanely/CrossHair/issues/207>`__)


Version 0.0.38
--------------

* Add a new (highly experimental) ``crosshair search`` command.
  Some people have been using ``crosshair check`` to look for counterexamples that
  they intend or expect to find. The ``crosshair search`` command is an easier and
  more featureful way to do this, and includes an option to search for inputs that
  score best along some objective.
  There is nothing in the official docs yet for this, but fiddle with it on the command
  line and give some feedback in a GitHub discussion!
* The ``--example_output_format=argument_dictionary`` option for the cover command
  never actually output a dictionary! This is now fixed with the similarly named option
  ``--example_output_format=arg_dictionary``; the old option will issue a warning for a
  few releases and then be removed.


Version 0.0.37
--------------

* Avoid false positive counterexample when user code handles ``Exception``.
  (fixes `#196 <https://github.com/pschanely/CrossHair/issues/196>`__)
* Reduce path explosion when parsing integers from a string.
* Fix CrossHair build from source distribution (notably affects Linux arm64 & Apple
  silicon).
  We still don't ship binary packages to PyPI (GitHub actions still does not have
  runners?) but at least you should be able to build on your own.
  (Fixes `#197 <https://github.com/pschanely/CrossHair/issues/197>`__)


Version 0.0.36
--------------

* Add pygls 1.0 compatibility. (this is for the LSP server)


Version 0.0.35
--------------

* Complete Python 3.11 support!
* Add symbolic branch collapsing for ``any()`` and ``all()``. This can significantly
  reduce the number of branches to explore when these functions are applied to symbolic
  inputs.
* Preserve symbolic bools through the ``not`` operator.
* Fix premature path exhaustion when CrossHair attempts to generate ``TypedDict``
  instances inside containers.
  (see `this discussion <https://github.com/pschanely/CrossHair/discussions/193>`__)
* Fix crash when attempting to create an instance of a user-defined class that has an
  argument named ``typ``.
  (fixes `#191 <https://github.com/pschanely/CrossHair/issues/191>`__)


Version 0.0.34
--------------

* Save hypothesis counterexamples to the hypothesis database.
  Now, regular runs of hypothesis will try inputs that CrossHair has found.
  (thanks `Zac-HD <https://github.com/Zac-HD>`__!)
* Fix a regression in ``crosshair watch`` that crashes when the code under test attempts
  to print to stdout.
* Fix issue with the new C tracer that could result in the tracer unexpectedly remaining
  engaged.
* Require ``crosshair watch`` file arguments exist on disk at launch time.
  (they can still disappear/reappear during execution without issue, however)


Version 0.0.33
--------------

* Implement several optimizations; CrossHair is >2X faster on nearly all of the
  `official benchmarks <https://github.com/pschanely/crosshair-benchmark>`__!
* Switch to an opcode tracer written in C. Build binary wheels on major platforms.
* Optimize nondeterminism checking and z3 API usage; reuse SMT decisions.
* Fix regex bug: count chars #28-#31 as whitespace in Unicode mode.
* Switch to use pre-commit for code checks. (no user-facing changes)
* Supply encoding for setup.py's open().
  (fixes `#179 <https://github.com/pschanely/CrossHair/issues/179>`__)


Version 0.0.32
--------------

* [**breaking change**] Change how custom classes are shown in counterexamples.
  Previously, CrossHair would call repr() on the instance of the custom class.
  Now, CrossHair will create an eval()able string that mimics how CrossHair created the
  instance originally (and repr() is not used in the counterexample generation).
  (fixes `#164 <https://github.com/pschanely/CrossHair/issues/164>`__)
* [**breaking change**] Implement a different strategy for symbolic Callables.
  Now, symbolic callables simply invent a list of return values that are simply
  handed out, one at a time.
  This means that Callable counterexamples may be quite a bit more ugly.
  On the other hand, this new strategy fixes soundness issues and adds support for
  complex argument and return types. (only atomic types were supported previously)
* [**breaking change**] Make it easier to work with timeouts. Now, if you specify a
  ``--per_condition_timeout=`` parameter, CrossHair scales the ``--per_path_timeout=``
  default accordingly (namely, to the square root of the per_condition_timeout).
  That means just increasing the per_condition_timeout is sufficient uniformly scale up
  the amount of effort to put into a problem.
* (Finally!) Upgrade our z3 version to the latest (4.11.2.0).
  Reach out if you notice significant changes in your environments!
* Make some performance enhancements when type annotations are missing or incomplete
  (e.g. ``x: list`` instead of ``x: List[int]``).
* Add missing f-string support for formatting, e.g. ``f"{item!r}: {price:02d}"``.
* Fix issues in ``diffbehavior`` and ``cover`` where an ``IgnoreAttempt`` exception
  could escape and cause the process to abnormally exit.
* Fix a bug where ``splitlines()`` was not splitting on "\\r" characters.
* Fix a bug where CrossHair mistakenly evaluated ``" ".isprintable()`` to False.


Version 0.0.31
--------------

* LSP server: ensure the watcher thread has enough time to kill workers on shutdown.
* Fix bug in which str/repr for bytes objects returned the NotImplemented object.


Version 0.0.30
--------------

* Fix important issues with list concatenation and slicing: ensure arguments are
  always evaluated properly, and that results are real symbolic lists.
* Explicitly shut down the LSP server's worker pool when getting a shutdown message
  from the client. Reduces the possibility of leaked workers. Ensure your VSCode
  extension is updated, too!
* Unify comment parsing behavior for "raises" phrases in docstrings.
  (for consistency with other contract syntaxes, unparsable PEP316 raises phrases no
  longer produce syntax errors)
* Preserve symbolics across int-to-str conversions.
* Fix deque issues with extend(), extendleft(), and equality comparisons.
* Improve performance in counterexample generation and regex against literals.


Version 0.0.29
--------------

* Add support for symbolic containment checks in concrete dictionaries.
* Fix several issues with the LSP server on windows.
* Fix `cover` command errors when applied to wrapped functions and methods of
  dataclasses.


Version 0.0.28
--------------

* Do not manually set ``typing.TYPE_CHECKING`` to True.
  This is a **breaking change** - unfortunately, too many regular and correct typing
  guards will not work at runtime with TYPE_CHECKING on.
  (for one, you can use a guard to protect an import of a ``.pyi`` module,
  e.g. pytorch in `#172 <https://github.com/pschanely/CrossHair/issues/172>`__ )
  CrossHair will now only be able to understand types that are present and resolvable
  at runtime.
  (previously it might have been able to resolve types in more cases, e.g. the circular
  dependencies in `#32 <https://github.com/pschanely/CrossHair/issues/32>`__ )


Version 0.0.27
--------------

* Automatically disable ``lru_cache`` and ``cache`` decorations during analysis.
  (this prevents nondeterministic errors when analyzing code that uses them!)
* Disable side-effect detection when importing modules.
  (fixes `#172 <https://github.com/pschanely/CrossHair/issues/172>`__)
* Reduce path explosions when checking for symbolic string containment in a concrete
  string.
* Fix unexpected nondeterminism exception when calling ``urllib.parse``.
* Finish making sure ``unicodedata`` functions are tolerant to symbolic string arguments.
* Make ``heapq`` functions tolerant to symbolic list arguments.


Version 0.0.26
--------------

* Fix crash when running ``crosshair cover`` over functions that raise exceptions.
  (fixes `#171 <https://github.com/pschanely/CrossHair/issues/171>`__)
* Add symbolic handling when the callback used in ``map``, ``filter``,
  ``reduce``, or ``partial`` is native and intolerant to symbolics.
  (string functions, most commonly)
* Allow writes to the "nul" file on Windows.
* Add various preparations for Python 3.11.

Version 0.0.25
--------------

* Add the ``crosshair server`` command. This starts a Language Server Protocol (LSP)
  server that can simplify integration with several IDEs.
  (look for new versions of the VSCode extension that use this soon; consider
  contributing one for your favorite editor!)
* Present counterexamples that describe argument aliasing using the
  "walrus" operator, e.g. ``foo([a:=[], [], a])`` to describe a counterexample that
  takes a list of three empty sublists, where the first and third are the same list.
  (fixes `#48 <https://github.com/pschanely/CrossHair/issues/48>`__)
  Note that CrossHair does not yet reliably detect all kinds of aliasing problems;
  see `this issue <https://github.com/pschanely/CrossHair/issues/47>`__ in particular.
* Fix code parse error over docstrings with blank lines.
* Fix bug when ``get()`` is called with a numeric symbolic key on a concrete
  dictionary.
* Fix crash when ``re.match()`` or ``re.finditer()`` is invoked on a sliced string.
* Ensure the ``key=`` function of ``itertools.groupby`` can be intercepted with
  ``register_patch()``.
* Correctly lowercase mid-word, mixed-case characters when titlecasing a string.
* Fix a crash when the checked code imports additional modules at runtime which define
  new namedtuples.


Version 0.0.24
--------------

* CrossHair can now invent symbolic return values for many calls like ``time.time`` and
  ``random.randrange``. See
  `this issue <https://github.com/pschanely/CrossHair/issues/162>`__ for what's
  supported.
* Allow subprocess spawning by standard library modules like ``uuid``, ``plaftorm``, and
  ``ctypes``. Previously, CrossHair would crash on some calls/platforms, complaining about
  side effects.
  (fixes `#163 <https://github.com/pschanely/CrossHair/issues/163>`__)


Version 0.0.23
--------------

* Add support for attaching a contract to an external function.
  Among other things, this can help you check code involving nondeterministic functions
  like ``time.time()``.
  See `the docs <https://crosshair.readthedocs.io/en/latest/plugins.html#adding-contracts-to-external-functions>`__
  for all the details.
  (thanks to `lmontand <https://github.com/lmontand>`__ for this massive effort!)
* Upgrade code health internally: added isort and expanded flake8 checks.
  (thanks to `nicpayne713 <https://github.com/nicpayne713>`__ and `orsinium <https://github.com/orsinium>`__!)
* Correctly handle preconditions with recursive calls to the contracted function.
  (see `this test <https://github.com/pschanely/CrossHair/commit/c424a0b7060cc22d4afc6c9ffa9cc4ea49bc330d#diff-224c946e97220722461766d8cdb828c3b57945c8f435a572e06bc8f00bb23637>`__)
* Fix symbolic ``str.capitalize()`` behavior in python 3.7.
* CrossHair now has datetime support that doesn't destructively modify the system's
  datetime module.
  (fixes `#159 <https://github.com/pschanely/CrossHair/issues/159>`__)


Version 0.0.22
--------------

* Added a new `specs_complete` directive: use this to let functions
  return any value confirming to their contract.
  This can be useful for
  (`ensuring you don't depend on implementation details <https://crosshair.readthedocs.io/en/latest/case_studies.html#contractual-semver>`__).
* Fix formatting symbolic enums as decimals.
* Use comparisons to guess types for untyped values.
* Permit writes to /dev/null, allowing imports for pytorch.
  (`see #157 <https://github.com/pschanely/CrossHair/issues/157>`__)
* Resolve types dependent on TYPE_CHECKING guards in more cases.
  (`see #158 <https://github.com/pschanely/CrossHair/issues/158>`__)
* Made various diagnostic improvements for ``-v`` output.
* Mix up the message-of-the-day when exiting ``crosshair watch``.
* Implemented minor performance and search heuristic improvements.


Version 0.0.21
--------------

* Add support for memoryview.
  (`see #153 <https://github.com/pschanely/CrossHair/issues/153>`__)
* Use pure-python code for
  `Cython <https://cython.org/>`__
  modules that distribute it.
  This enables symbolic reasoning for modules like
  `Pydantic <https://pydantic-docs.helpmanual.io/>`__
  that include both pure and binary versions.
* Add path search heuristics to bias for code coverage.
* Fix bug in newline detection for ``str.splitlines``.
* Fix bug for title-case characters in ``str.capitalize``.
* Correctly model when ``isinstance``/``issubclass`` over symbolics raise exceptions.
* Completed Python 3.10 support.


Version 0.0.20
--------------

* Complete symbolic support for all string methods!
  (`see #39 <https://github.com/pschanely/CrossHair/issues/39>`__)
* Complete symbolic support JSON encode and decode!
* Add symbolic support for ascii, latin-1, and utf8 encode and decode.
* Add symbolic support for StringIO.
* Fix bugs in string comparisons, re.finditer, isinstance, delete-by-slice.
* Add symbolic support for set comprehensions.
* Add minor optimizations for tracing and repeated slicing.
* Skip copies for uncopy-able arguments
  (`see #146 <https://github.com/pschanely/CrossHair/issues/146>`__)
* Fix bug for special cases when ``__new__`` should be called without ``__init__``


Version 0.0.19
--------------

* Completed full symbolic regex support!

  * The remaining features were non-greedy matching (``.*?``),
    word boundaries (``\b``),
    and negated sets (``[^abc]``).

* Fixed crash on clean installation which expected Deal to be installed - that
  dependency is now fully optional.
  (`issue <https://github.com/pschanely/CrossHair/issues/132>`__)
* Avoid crash when ``crosshair watch`` has been running for a while on trivial cases.
  (`issue <https://github.com/pschanely/CrossHair/issues/131>`__)
* Add symbolic support for f-strings.
* Add symbolic support for dictionary comprehensions with symbolic keys.


Version 0.0.18
--------------

* Add support for counterexamples in full Unicode!
  (previously, we'd only find counterexamples in latin-1)
* Add support for checking Deal contracts!
  (:ref:`details <analysis_kind_deal>`)
* Add fixes for
  `collections.deque <https://github.com/pschanely/CrossHair/commit/7df7f86531ba0fbc9a0f3658bee3621951a2099b>`__,
  `float rounding false-positives <https://github.com/pschanely/CrossHair/commit/28217d157be93cfcd445fb50d2955dd7366615b9>`__,
  `dict.pop <https://github.com/pschanely/CrossHair/commit/d8e153d3762a18727d55cbdc524309e9b7f22d12>`__, and
  `nondeterminism detection <https://github.com/pschanely/CrossHair/commit/4f3f9afbeb8b20723c2b623d705326cfcde4f6fe>`__.
* Give
  `reproducible failures <https://github.com/pschanely/CrossHair/commit/3ea61be9e5d2da4adc563e65db8edc391601acea>`__
  for code involving random number generation.
* Add symbolic support for string predicates:
  isalpha, isspace, isascii, isdecimal, isdigit, islower, isnumeric, isprintable,
  isalnum, and istitle.
* Expand symbolic regex support: search, sub, subn, finditer, re.MULTILINE,
  lookahead/lookbehind, and lastindex/lastgroup.


Version 0.0.17
--------------

* Add support for checking Hypothesis tests!
  (:ref:`details <analysis_kind_hypothesis>`)
* **Important**: The ``--analysis_kind=assert`` option is no longer enabled by default.
  (it was spuriously detecting functions for analysis too regularly)
  Enable assert-mode explicitly on the command line if you use CrossHair this way.
* Support the ``analysis_kind`` option in code comment "directives."
* Add some minimal symbolic support for the standard library ``array`` module.
* Add symbolic support for ``bytearray``.
* Expand symbolic support for ord(), chr(), and integer round().
* Expand symbolic support for some bitwise operations and ``int.bit_length``.


Version 0.0.16
--------------

* Add new ``crosshair cover`` command.
  (`details <https://crosshair.readthedocs.io/en/latest/cover.html>`__)
* Implement and document CrossHair's plugin system.
  (`details <https://crosshair.readthedocs.io/en/latest/plugins.html>`__)
* 3rd party Cython modules sometimes include both binary and pure versions of the code.
  Now CrossHair can access the pure Python code in such distributions, allowing it to
  symbolically execute them.
* Add symbolic support for integer and float parsing.
* Add symbolic support for indexing into concrete dictionaries with symbolic keys.
* Add regex support for the whitespace ("\\s") class.
  (regex support is still ASCII-only right now though)
* Miscellaneous fixes: string indexing, numeric promotions, named regex groups


Version 0.0.15
--------------

* Fix regression for ``watch`` command, which crashed when watched files have a syntax
  error.
* Fix ``watch`` command to consistently detect when files are deleted.
* `Expand <https://github.com/pschanely/CrossHair/issues/112>`__ symbolic handling for
  some string containment use cases.
* Refactored tracing intercept logic to support arbitrary opcode interceptions
  (will unlock new symbolic strategies)


Version 0.0.14
--------------

* The type() function is now patched (it no longer reveals symbolic types).
* Completed Python 3.9 support.
* Refined (make less magical) and documented custom class suggestions.
* Fixed out-of-bounds slicing in certain cases.
* Fixed regression breaking check by class name.
* Fixed crash on "watch ." and an excessive auditwall block on os.walk.
* Fixed issue targeting by line number.
* Fixed error on no command line arguments.


Version 0.0.13
--------------

* Further simplification of ``crosshair watch`` output for broader terminal support.


Version 0.0.12
--------------

* Use simpler ``crosshair watch`` screen clearing mechanism for terminals like Thonny's.
* Several string methods can now be reasoned about symbolically: split, find, replace,
  index, partition, count, and more.
  (thanks `Rik-de-Kort <https://github.com/Rik-de-Kort>`_!)
* Fixed various bugs, including a few specific to icontract analysis.
* Modestly increased regex cases that CrossHair handles. (including named groups!)


Version 0.0.11
--------------

* `Enable <https://github.com/pschanely/CrossHair/issues/84>`__
  analysis when only preconditions exist. (this is useful if you just want to catch
  exceptions!)
* Added ``--report_verbose`` option to customize whether you get verbose multi-line
  counterexample reports or the single-line, machine-readable reporting.
  (`command help <https://crosshair.readthedocs.io/en/latest/command-line_interface.html#check>`__)
* Added workaround for missing ``crosshair watch`` output in the PyCharm terminal.
* Assorted bug fixes:
  `1 <https://github.com/pschanely/CrossHair/pull/90>`__,
  `2 <https://github.com/pschanely/CrossHair/pull/92>`__,
  `3 <https://github.com/pschanely/CrossHair/commit/95b6dd1bff0ab186ac61c153fc15d231f7020f1c>`__,
  `4 <https://github.com/pschanely/CrossHair/commit/1110d8f81ff967f11fc1439ef4abcf301276f309>`__


Version 0.0.10
--------------

* Added support for checking
  `icontract <https://github.com/Parquery/icontract>`_
  postconditions.
  (`details <https://crosshair.readthedocs.io/en/latest/kinds_of_contracts.html#analysis-kind-icontract>`__)
* Added support for checking plain ``assert`` statements.
  (`details <https://crosshair.readthedocs.io/en/latest/kinds_of_contracts.html#assert-based-contracts>`__)
* Expanded & refactored the
  `documentation <https://crosshair.readthedocs.io/en/latest/index.html>`__.
  (thanks `mristin <https://github.com/mristin>`_!)
* Advanced internal code standards: black, mypy, pydocstyle, and more.
  (thanks `mristin <https://github.com/mristin>`_!)
* Added basic protection against dangerous side-effects with ``sys.addaudithook``.
* Analysis can now be targeted by function at line number; e.g. ``crosshair check foo.py:42``
* Modules and functions may include a directive comment like ``# crosshair: on`` or
  ``# crosshair: off`` to customize targeting.
* Realization heuristics enable solutions for some use cases
  `like this <https://github.com/pschanely/CrossHair/blob/b47505e7957e5f22a05dd6a785429b6b3f408a68/crosshair/libimpl/builtinslib_test.py#L353>`__
  that are challenging for Z3.
* Enable symbolic reasoning about getattr and friends.
  (`example <hhttps://github.com/pschanely/CrossHair/blob/main/crosshair/examples/PEP316/bugs_detected/getattr_magic.py>`__)
* Fixes or improvements related to:

  * builtin tolerance for symbolic values
  * User-defined class proxy generation
  * Classmethods on int & float.
  * Floordiv and mod operators
  * ``list.index()`` and list ordering
  * The ``Final[]`` typing annotation
  * xor operations over sets


Version 0.0.9
-------------

* Introduce :ref:`the diffbehavior command <diffbehavior>` which finds
  inputs that distinguish the behavior of two functions.
* Upgrade to the latest release of Z3 (4.8.9.0)
* Fix `an installation error on Windows <issue_41_>`_.
* Fix a variety of other bugs.

.. _issue_41: https://github.com/pschanely/CrossHair/issues/41
