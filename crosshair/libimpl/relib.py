import operator
import re
import sys
from array import array
from unicodedata import category

if sys.version_info < (3, 11):
    import sre_parse as re_parser
else:
    import re._parser as re_parser  # type: ignore

from sys import maxunicode
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
    cast,
)

from crosshair import smt
from crosshair.core import (
    SymbolicFactory,
    deep_realize,
    realize,
    register_patch,
    register_type,
    with_realized_args,
)
from crosshair.libimpl.builtinslib import SymbolicInt
from crosshair.libimpl.builtinslib.byteslike import BytesLike
from crosshair.libimpl.builtinslib.sequences import as_index
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.libimpl.builtinslib.text import split_parts_lazy
from crosshair.statespace import IgnoreAttempt, context_statespace
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing
from crosshair.unicode_categories import CharMask, get_char_set, get_unicode_categories
from crosshair.util import (
    CrossHairInternal,
    CrossHairValue,
    assert_tracing,
    debug,
    is_iterable,
)

ANY = re_parser.ANY
ASSERT = re_parser.ASSERT
ASSERT_NOT = re_parser.ASSERT_NOT
AT = re_parser.AT
AT_BEGINNING = re_parser.AT_BEGINNING
AT_BEGINNING_STRING = re_parser.AT_BEGINNING_STRING
AT_BOUNDARY = re_parser.AT_BOUNDARY
AT_END = re_parser.AT_END
AT_END_STRING = re_parser.AT_END_STRING
AT_NON_BOUNDARY = re_parser.AT_NON_BOUNDARY
ATOMIC_GROUP = getattr(re_parser, "ATOMIC_GROUP", None)  # Python 3.11+
BRANCH = re_parser.BRANCH
CATEGORY = re_parser.CATEGORY
CATEGORY_DIGIT = re_parser.CATEGORY_DIGIT
CATEGORY_NOT_DIGIT = re_parser.CATEGORY_NOT_DIGIT
CATEGORY_NOT_SPACE = re_parser.CATEGORY_NOT_SPACE
CATEGORY_NOT_WORD = re_parser.CATEGORY_NOT_WORD
CATEGORY_SPACE = re_parser.CATEGORY_SPACE
CATEGORY_WORD = re_parser.CATEGORY_WORD
GROUPREF = re_parser.GROUPREF
IN = re_parser.IN
LITERAL = re_parser.LITERAL
MAX_REPEAT = re_parser.MAX_REPEAT
MAXREPEAT = re_parser.MAXREPEAT
MIN_REPEAT = re_parser.MIN_REPEAT
NEGATE = re_parser.NEGATE
NOT_LITERAL = re_parser.NOT_LITERAL
POSSESSIVE_REPEAT = getattr(re_parser, "POSSESSIVE_REPEAT", None)  # Python 3.11+
RANGE = re_parser.RANGE
SUBPATTERN = re_parser.SUBPATTERN
parse = re_parser.parse


class ReUnhandled(Exception):
    pass


_ALL_BYTES_TYPES = (bytes, bytearray, memoryview, array)
_STR_AND_BYTES_TYPES = (str, *_ALL_BYTES_TYPES)
_NO_CHAR = CharMask([])
_ANY_CHAR = CharMask([(0, maxunicode + 1)])
_ANY_NON_NEWLINE_CHAR = _ANY_CHAR.subtract(CharMask([ord("\n")]))
_ASCII_CHAR = CharMask([(0, 128)])
_ASCII_WHITESPACE_CHAR = CharMask([(9, 14), 32])
_UNICODE_WHITESPACE_CHAR = _ASCII_WHITESPACE_CHAR.union(
    CharMask(
        [
            # NOTE: Although 28-31 are in the ASCII range, they only count as whitespace
            # when matching in unicode mode:
            (28, 32),
            133,
            160,
            5760,
            (8192, 8203),
            (8232, 8234),
            8239,
            8287,
            12288,
        ]
    )
)

_CASEABLE_CHARS = None


def caseable_chars():
    global _CASEABLE_CHARS
    if _CASEABLE_CHARS is None:
        codepoints = []
        for i in range(sys.maxunicode + 1):
            ch = chr(i)
            # Exclude the (large) "Other Letter" group that doesn't caseswap:
            if category(ch) in ("Lo"):
                assert ch.casefold() == ch
            else:
                codepoints.append(ch)

        _CASEABLE_CHARS = "".join(codepoints)
    return _CASEABLE_CHARS


_UNICODE_IGNORECASE_MASKS: Dict[int, CharMask] = {}  # codepoint -> CharMask


def unicode_ignorecase_mask(cp: int) -> CharMask:
    mask = _UNICODE_IGNORECASE_MASKS.get(cp)
    if mask is None:
        chars = caseable_chars()
        matches = re.compile(re.escape(chr(cp)), re.IGNORECASE).findall(chars)
        mask = CharMask([ord(c) for c in matches])
        _UNICODE_IGNORECASE_MASKS[cp] = mask
    return mask


def single_char_mask(
    parsed: Tuple[object, Any], flags: int, ord=ord, chr=chr
) -> Optional[CharMask]:
    """
    Compute a CharMask from a parsed regex.

    Takes a pattern object, like those returned by sre_parse.parse().
    Returns None if `parsed` is not a single-character regular expression.
    Returns a list of valid codepoint or codepoint ranges if it can find them, or raises
    ReUnhandled if such an expression cannot be determined.
    """
    op, arg = parsed
    isascii = re.ASCII & flags
    if op in (LITERAL, NOT_LITERAL):
        if re.IGNORECASE & flags:
            ret = unicode_ignorecase_mask(arg)
            if isascii:
                ret = ret.intersect(_ASCII_CHAR)
        else:
            ret = CharMask([arg])
        if op is NOT_LITERAL:
            ret = ret.invert()
    elif op is RANGE:
        lo, hi = arg
        if re.IGNORECASE & flags:
            ret = CharMask(
                [
                    # TODO: among other issues, this doesn't handle multi-codepoint caseswaps:
                    (ord(chr(lo).lower()), ord(chr(hi).lower()) + 1),
                    (ord(chr(lo).upper()), ord(chr(hi).upper()) + 1),
                ]
            )
            if isascii:
                ret = ret.intersect(_ASCII_CHAR)
        else:
            ret = CharMask([(lo, hi + 1)])
    elif op is IN:
        ret = CharMask([])
        negate = arg and arg[0][0] is NEGATE
        if negate:
            arg = arg[1:]
        for term in arg:
            submask = single_char_mask(term, flags, ord=ord, chr=chr)
            if submask is None:
                raise ReUnhandled("IN contains non-single-char expression")
            ret = ret.union(submask)
        if negate:
            ret = ret.invert()
    elif op is CATEGORY:
        cats = get_unicode_categories()
        # re.ASCII restricts only these shorthands to ASCII -- NOT literals,
        # ranges, or negated sets, so it is applied per-class here (not as a
        # blanket clip of the final mask).
        if arg == CATEGORY_DIGIT:
            digit = cats["Nd"]
            return digit.intersect(_ASCII_CHAR) if isascii else digit
        elif arg == CATEGORY_NOT_DIGIT:
            digit = cats["Nd"]
            if isascii:
                digit = digit.intersect(_ASCII_CHAR)
            return digit.invert()
        elif arg == CATEGORY_SPACE:
            return _ASCII_WHITESPACE_CHAR if isascii else _UNICODE_WHITESPACE_CHAR
        elif arg == CATEGORY_NOT_SPACE:
            ws = _ASCII_WHITESPACE_CHAR if isascii else _UNICODE_WHITESPACE_CHAR
            return ws.invert()
        elif arg == CATEGORY_WORD:
            word = get_char_set("word")
            return word.intersect(_ASCII_CHAR) if isascii else word
        elif arg == CATEGORY_NOT_WORD:
            word = get_char_set("word")
            if isascii:
                word = word.intersect(_ASCII_CHAR)
            return word.invert()
        else:
            raise ReUnhandled("Unsupported category: ", arg)
    elif op is ANY and arg is None:
        return _ANY_CHAR if re.DOTALL & flags else _ANY_NON_NEWLINE_CHAR
    else:
        return None
    return ret


Span = Tuple[int, Union[int, SymbolicInt]]
Captures = Mapping[int, Span]


def _is_newline(codepoint: Union[int, SymbolicInt]) -> smt.ExprRef:
    return smt.eq(SymbolicInt._coerce_to_smt_sort(codepoint), smt.int_val(ord("\n")))


def _traced_binop(a, op, b):
    if isinstance(a, CrossHairValue) or isinstance(b, CrossHairValue):
        with ResumedTracing():
            return op(a, b)
    return op(a, b)


class _MatchPart:
    def __init__(self, groups: List[Optional[Span]], last_closed: Optional[int] = None):
        self._groups = groups
        self._last_closed = last_closed

    def _fullspan(self) -> Span:
        span = self._groups[0]
        assert span is not None
        return span

    def _clamp_all_spans(self, start, end):
        groups = self._groups
        for idx, span in enumerate(groups):
            if span is not None:
                span_start, span_end = span
                with ResumedTracing():
                    if span_start == span_end:
                        if span_start < start:
                            groups[idx] = (start, start)
                        if span_start > end:
                            groups[idx] = (end, end)

    def isempty(self):
        start, end = self._groups[0]
        return _traced_binop(end, operator.le, start)

    def __bool__(self):
        return True

    def __repr__(self):
        return f"<re.Match object; span={self.span()!r}, match={self.group()!r}>"

    def _add_match(self, suffix_match: "_MatchPart") -> "_MatchPart":
        groups: List[Optional[Span]] = [None] * max(
            len(self._groups), len(suffix_match._groups)
        )
        for idx, g in enumerate(self._groups):
            groups[idx] = g
        for idx, g in enumerate(suffix_match._groups):
            if g is not None:
                groups[idx] = g
        my_start = self._fullspan()[0]
        suffix_end = suffix_match._fullspan()[1]
        groups[0] = (my_start, suffix_end)
        last_closed = suffix_match._last_closed
        if last_closed is None:
            last_closed = self._last_closed
        return _MatchPart(groups, last_closed)

    def start(self, group=0):
        return self._groups[group][0]

    def end(self, group=0):
        return self._groups[group][1]

    def span(self, group=0):
        return self._groups[group]

    def captures_over(self, base: Captures) -> Captures:
        """Return ``base`` updated with the groups this match sets."""
        captures = dict(base)
        for group_num, span in enumerate(self._groups):
            if group_num and span is not None:
                captures[group_num] = span
        return captures


def _parse_template(
    template: Union[str, bytes], pattern: re.Pattern
) -> List[Union[str, bytes, int]]:
    """Split an `expand()` template into literal parts and group numbers."""
    parsed = re_parser.parse_template(template, pattern)
    if isinstance(parsed, tuple):  # Python < 3.12
        group_positions, parts = parsed
        parts = list(parts)
        for position, group_number in group_positions:
            parts[position] = group_number
        return [part for part in parts if part is not None]
    return parsed


class _Match(_MatchPart, CrossHairValue):
    def __init__(self, groups, pos, endpos, regex, orig_str, last_closed):
        # fill None in unmatched groups:
        while len(groups) < regex.groups + 1:
            groups.append(None)
        super().__init__(groups, last_closed)
        self.pos = pos
        self.endpos = endpos
        self.re = regex
        self.string = orig_str
        self.lastindex = last_closed
        self.lastgroup = None
        for name, num in regex.groupindex.items():
            if num == last_closed:
                self.lastgroup = name

    def __ch_pytype__(self):
        return re.Match

    def __ch_deep_realize__(self, memo):
        # We cannot manually create realistic Match instances.
        # Realize our contents - it's better than nothing
        return _Match(
            deep_realize(self._groups, memo),
            realize(self.pos),
            realize(self.endpos),
            deep_realize(self.re, memo),
            realize(self.string),
            self.lastindex,
        )

    def __getitem__(self, idx):
        return self.group(idx)

    def _group_index(self, group: Union[int, str]) -> int:
        group = realize(group)
        if isinstance(group, str):
            if group in self.re.groupindex:
                return self.re.groupindex[group]
        elif isinstance(group, int) and 0 <= group < len(self._groups):
            return group
        raise IndexError("no such group")

    def span(self, group=0):
        span = self._groups[self._group_index(group)]
        return (-1, -1) if span is None else span

    def start(self, group=0):
        return self.span(group)[0]

    def end(self, group=0):
        return self.span(group)[1]

    def expand(self, template):
        with NoTracing():
            parts = _parse_template(realize(template), self.re)
        empty = template[:0]
        pieces = []
        for part in parts:
            if isinstance(part, int):
                value = self.group(part)
                pieces.append(empty if value is None else value)
            else:
                pieces.append(part)
        return empty.join(pieces)

    def group(
        self, *nums: Union[int, str]
    ) -> Union[Optional[str], Tuple[Optional[str], ...]]:
        if not nums:
            nums = (0,)
        ret: List[Optional[str]] = []
        for num in nums:
            group = self._groups[self._group_index(num)]
            if group is None:
                ret.append(None)
            else:
                start, end = group
                ret.append(self.string[start:end])
        if len(nums) == 1:
            return ret[0]
        else:
            return tuple(ret)

    def _group_or_default(self, idx: int, default: object) -> object:
        if self._groups[idx] is None:
            return default
        return self.group(idx)

    def groups(self, default=None):
        return tuple(
            self._group_or_default(idx, default) for idx in range(1, len(self._groups))
        )

    def groupdict(self, default=None):
        return {
            name: self._group_or_default(idx, default)
            for name, idx in self.re.groupindex.items()
        }


_REMOVE = object()


def _patt_replace(list_tree: List, from_obj: object, to_obj: object = _REMOVE) -> List:
    """
    >>> _patt_replace([[], [2, None]], None, 3)
    [[], [2, 3]]
    >>> _patt_replace([[], [None, 7]], None, _REMOVE)
    [[], [7]]
    """
    for idx, child in enumerate(list_tree):
        if child is from_obj:
            if to_obj is _REMOVE:
                return list_tree[:idx] + list_tree[idx + 1 :]
            else:
                return [(to_obj if x is from_obj else x) for x in list_tree]
        if not is_iterable(child):
            continue
        newchild = _patt_replace(child, from_obj, to_obj)
        if newchild is not child:
            # Found it; make a copy of this list with the new item:
            newlist = list(list_tree)
            newlist[idx] = newchild
            return newlist
    # nothing changed; re-use the original list
    return list_tree


_END_GROUP_MARKER = object()
_REPETITIONS = object()


def _matches_at_most_one_way(patterns: Iterable[Any]) -> bool:
    """
    Return whether `patterns` can match in at most one way at a given offset.

    >>> import sre_parse
    >>> _matches_at_most_one_way(sre_parse.parse('a[bc](d)'))
    True
    >>> _matches_at_most_one_way(sre_parse.parse('ab?'))
    False
    """
    for op, arg in patterns:
        if op is SUBPATTERN:
            if not _matches_at_most_one_way(arg[3]):
                return False
        elif op in (BRANCH, MIN_REPEAT, MAX_REPEAT):
            return False
    return True


def _internal_match_patterns(
    top_patterns: List[Any],  # (A parsed regex from sre_parse)
    flags: int,
    string: Union[AnySymbolicStr, BytesLike],
    offset: int,
    captures: Captures,
    allow_empty: bool = True,
    ord=ord,
    chr=chr,
) -> Optional[_MatchPart]:
    """
    Recursively match an ``sre_parse`` pattern list against ``string``
    starting at ``offset``, returning a ``_MatchPart`` or ``None``.
    One recursion shape is sequential: match the first pattern node, then match
    ``top_patterns[1:]`` at the new offset.
    Another is search-style: repeats and branches call back into this function
    with alternate subproblems (different repetition counts, branch lists, or
    rewritten lists via ``_patt_replace``).
    Instead of traditional backtracking, use ``fork_on`` (below) to split the
    execution path, essentially making each decision upfront.

    Structure:

    - List-shaped recursion: ``p :: rest`` — consume ``p``, recurse on ``rest``
      at ``prefix.end()`` (see ``continue_matching``).
    - Choice recursion: repeats try "more repetitions" vs "stop here" (and stop
      after a zero-width optional repetition); branches try the first alternative
      then peel alternatives with ``_patt_replace``.
    - Rewriting recursion: a repetition is unrolled in front of the remaining
      patterns, so that a later failure can retry other matches of its contents.
    - Committed recursion: atomic groups and possessive repeats match their
      contents in isolation, then continue without retrying other matches.

    captures:
        Group spans that backreferences resolve against: groups set before
        ``offset`` on the current path, including those set inside positive
        lookarounds.

    allow_empty:
        If ``False``, a successful match must include at least one non-zero-width
        step along the path from *this* invocation.

    >>> import sre_parse
    >>> from crosshair.core_and_libs import standalone_statespace, NoTracing
    >>> from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
    >>> with standalone_statespace, NoTracing():
    ...     string = LazyIntSymbolicStr(list(map(ord, 'aabb')))
    ...     _internal_match_patterns(sre_parse.parse('a+'), 0, string, 0, {}).span()
    ...     _internal_match_patterns(sre_parse.parse('ab'), 0, string, 1, {}).span()
    (0, 2)
    (1, 3)
    """
    space = context_statespace()

    if len(top_patterns) == 0:
        return _MatchPart([(offset, offset)]) if allow_empty else None
    pattern = top_patterns[0]

    # Note: do not type local functions (see the fork_on TODO)
    def continue_matching(prefix):
        """Call this once you've matched top_patterns[0] and want to match the rest."""
        sub_allow_empty = allow_empty if prefix.isempty() else True
        suffix = _internal_match_patterns(
            top_patterns[1:],
            flags,
            string,
            prefix.end(),
            prefix.captures_over(captures),
            sub_allow_empty,
            ord=ord,
            chr=chr,
        )
        if suffix is None:
            return None
        return prefix._add_match(suffix)

    def isolated_repetitions(subpattern, min_repeat, max_repeat):
        """
        Match repetitions one after another, never retrying an earlier one.

        Yields the combined match for each allowed number of repetitions, in
        increasing order. Stops at the first failure or, once `min_repeat` is
        reached, after a zero-width repetition.
        """
        reps = 0
        overall_match = _MatchPart([(offset, offset)])
        if min_repeat == 0:
            yield overall_match
        while reps < max_repeat:
            submatch = _internal_match_patterns(
                subpattern,
                flags,
                string,
                overall_match.end(),
                overall_match.captures_over(captures),
                True,
                ord=ord,
                chr=chr,
            )
            if submatch is None:
                return
            overall_match = overall_match._add_match(submatch)
            reps += 1
            if reps >= min_repeat:
                yield overall_match
                if submatch.isempty():
                    return

    # TODO: Using a typed internal function triggers __hash__es inside the typing
    # module. Seems like this casues nondeterminism due to a global LRU cache used by
    # the typing module.
    def fork_on(expr, sz):
        """Attempt to match `sz` chars with an SMT expression."""
        if space.smt_fork(expr):
            return continue_matching(
                _MatchPart([(offset, _traced_binop(offset, operator.add, sz))])
            )
        else:
            return None

    def is_word_char(index):
        with ResumedTracing():
            char = ord(string[index])
        smt_char = SymbolicInt._coerce_to_smt_sort(char)
        return get_char_set("word").smt_matches(smt_char)

    mask = single_char_mask(pattern, flags, ord=ord, chr=chr)
    if mask is not None:
        with ResumedTracing():
            if any([offset < 0, offset >= len(string)]):
                return None
            char = ord(string[offset])
        if isinstance(char, int):  # Concrete int? Just check it!
            if mask.covers(char):
                return continue_matching(
                    _MatchPart([(offset, _traced_binop(offset, operator.add, 1))])
                )
            else:
                return None
        smt_ch = SymbolicInt._coerce_to_smt_sort(char)
        return fork_on(mask.smt_matches(smt_ch), 1)

    op, arg = pattern
    if op in (MIN_REPEAT, MAX_REPEAT):
        min_repeat, max_repeat, subpattern = arg
        if _matches_at_most_one_way(subpattern):
            candidates = isolated_repetitions(subpattern, min_repeat, max_repeat)
            if op is MAX_REPEAT:
                candidates = reversed(list(candidates))
            for candidate in candidates:
                overall_match = continue_matching(candidate)
                if overall_match is not None:
                    return overall_match
            return None
        return _internal_match_patterns(
            [(_REPETITIONS, (op, min_repeat, max_repeat, subpattern, None, set()))]
            + list(top_patterns)[1:],
            flags,
            string,
            offset,
            captures,
            allow_empty,
            ord=ord,
            chr=chr,
        )
    elif op is _REPETITIONS:
        repeat_op, min_repeat, max_repeat, subpattern, prior_offset, failures = arg
        repeated_nothing = prior_offset is not None and bool(
            _traced_binop(offset, operator.eq, prior_offset)
        )
        state = None
        if isinstance(offset, int):
            state = (
                offset,
                min_repeat,
                max_repeat,
                repeated_nothing,
                allow_empty,
                *captures.items(),
            )
            if state in failures:
                return None
        rest = list(top_patterns)[1:]
        one_more = [
            *subpattern,
            (
                _REPETITIONS,
                (
                    repeat_op,
                    max(min_repeat - 1, 0),
                    max_repeat if max_repeat == MAXREPEAT else max_repeat - 1,
                    subpattern,
                    offset if min_repeat == 0 else None,
                    failures,
                ),
            ),
            *rest,
        ]
        if min_repeat > 0:
            attempts = [one_more]
        elif max_repeat == 0 or repeated_nothing:
            attempts = [rest]
        elif repeat_op is MIN_REPEAT:
            attempts = [rest, one_more]
        else:
            attempts = [one_more, rest]
        for attempt in attempts:
            matched = _internal_match_patterns(
                attempt,
                flags,
                string,
                offset,
                captures,
                allow_empty,
                ord=ord,
                chr=chr,
            )
            if matched is not None:
                return matched
        if state is not None:
            failures.add(state)
        return None
    elif op is ATOMIC_GROUP:
        matched = _internal_match_patterns(
            arg, flags, string, offset, captures, True, ord=ord, chr=chr
        )
        if matched is None:
            return None
        return continue_matching(matched)
    elif op is POSSESSIVE_REPEAT:
        min_repeat, max_repeat, subpattern = arg
        repetitions = list(isolated_repetitions(subpattern, min_repeat, max_repeat))
        if not repetitions:
            return None
        return continue_matching(repetitions[-1])
    elif op is BRANCH and arg[0] is None:
        # NOTE: order matters - earlier branches are more greedily matched than later branches.
        branches = arg[1]
        first_path = list(branches[0]) + list(top_patterns)[1:]
        submatch = _internal_match_patterns(
            first_path, flags, string, offset, captures, allow_empty, ord=ord, chr=chr
        )
        if submatch is not None:
            return submatch
        if len(branches) <= 1:
            return None
        else:
            return _internal_match_patterns(
                _patt_replace(top_patterns, branches, branches[1:]),
                flags,
                string,
                offset,
                captures,
                allow_empty,
                ord=ord,
                chr=chr,
            )
    elif op is AT:
        if arg in (AT_BEGINNING, AT_BEGINNING_STRING):
            begins_string = fork_on(
                smt.eq(SymbolicInt._coerce_to_smt_sort(offset), smt.int_val(0)), 0
            )
            if begins_string:
                return begins_string
            if arg is AT_BEGINNING and re.MULTILINE & flags:
                with ResumedTracing():
                    prev_char = ord(string[offset - 1])
                return fork_on(_is_newline(prev_char), 0)
            return None
        with ResumedTracing():
            remaining_len = len(string) - offset
        smt_remaining_len = SymbolicInt._coerce_to_smt_sort(remaining_len)
        ends_string = space.smt_fork(smt.le(smt_remaining_len, smt.int_val(0)))
        if arg in (AT_END, AT_END_STRING):
            if ends_string:
                return continue_matching(_MatchPart([(offset, offset)]))
            if arg is AT_END_STRING:
                return None
            multiline = bool(re.MULTILINE & flags)
            if not multiline and isinstance(remaining_len, int) and remaining_len != 1:
                return None
            with ResumedTracing():
                next_char = ord(string[offset])
            at_end = _is_newline(next_char)
            if not multiline:
                at_end = smt.and_(smt.eq(smt_remaining_len, smt.int_val(1)), at_end)
            return fork_on(at_end, 0)
        elif arg in (AT_BOUNDARY, AT_NON_BOUNDARY):
            begins_string = offset == 0
            if begins_string and ends_string:
                if arg == AT_NON_BOUNDARY and sys.version_info >= (3, 14):
                    return continue_matching(_MatchPart([(offset, offset)]))
                return None
            left_expr = smt.false if begins_string else is_word_char(offset - 1)
            right_expr = smt.false if ends_string else is_word_char(offset)
            at_boundary_expr = smt.xor(left_expr, right_expr)
            if arg == AT_NON_BOUNDARY:
                at_boundary_expr = smt.not_(at_boundary_expr)
            return fork_on(at_boundary_expr, 0)
    elif op in (ASSERT, ASSERT_NOT):
        direction_int, subpattern = arg
        positive_look = op == ASSERT
        if direction_int == 1:
            matched = _internal_match_patterns(
                subpattern, flags, string, offset, captures, True, ord=ord, chr=chr
            )
        else:
            assert direction_int == -1
            minwidth, maxwidth = subpattern.getwidth()
            if minwidth != maxwidth:
                raise re.error("")
            rewound = offset - minwidth
            if rewound < 0:
                matched = None
            else:
                matched = _internal_match_patterns(
                    subpattern, flags, string, rewound, captures, True, ord=ord, chr=chr
                )
        if bool(matched) != bool(positive_look):
            return None
        if matched is None:
            return continue_matching(_MatchPart([(offset, offset)]))
        lookaround = _MatchPart(
            [(offset, offset), *matched._groups[1:]], matched._last_closed
        )
        return continue_matching(lookaround)
    elif op is SUBPATTERN:
        groupnum, _a, _b, subpatterns = arg
        if (_a, _b) != (0, 0):
            raise ReUnhandled("unsupported subpattern args")
        new_top = (
            list(subpatterns)
            + [(_END_GROUP_MARKER, (groupnum, offset))]
            + list(top_patterns)[1:]
        )
        return _internal_match_patterns(
            new_top, flags, string, offset, captures, allow_empty, ord=ord, chr=chr
        )
    elif op is _END_GROUP_MARKER:
        group_num, begin = arg
        group = _MatchPart([(offset, offset)] + [None] * group_num, group_num)
        group._groups[group_num] = (begin, offset)
        return continue_matching(group)
    elif op is GROUPREF:
        if re.IGNORECASE & flags:
            raise ReUnhandled("case-insensitive backreference")
        captured = captures.get(arg)
        if captured is None:
            return None
        capture_start, capture_end = captured
        with ResumedTracing():
            capture_length = capture_end - capture_start
            if offset + capture_length > len(string):
                return None
            char_pairs = [
                (ord(string[offset + i]), ord(string[capture_start + i]))
                for i in range(capture_length)
            ]
        same = smt.and_(
            *(
                smt.eq(
                    SymbolicInt._coerce_to_smt_sort(current_char),
                    SymbolicInt._coerce_to_smt_sort(previous_char),
                )
                for current_char, previous_char in char_pairs
            )
        )
        return fork_on(same, capture_length)
    raise ReUnhandled(op)


@assert_tracing(False)
def _match_pattern(
    compiled_regex: re.Pattern,
    orig_str: Union[AnySymbolicStr, BytesLike],
    pos: int,
    endpos: Optional[int] = None,
    subpattern: Optional[List] = None,
    allow_empty=True,
    ord=ord,
    chr=chr,
    start: Optional[int] = None,
) -> Optional[_Match]:
    """
    Match `compiled_regex` at `start` (default: `pos`) within `orig_str`.

    `pos` and `endpos` are clamped like `re` does and reported on the match.
    """
    if subpattern is None:
        subpattern = cast(List, parse(compiled_regex.pattern, compiled_regex.flags))
    with ResumedTracing():
        has_endpos = endpos is not None
        pos, endpos = _clamp_bounds(pos, endpos, len(orig_str))
        pos = realize(pos)
        trimmed_str = orig_str[:endpos] if has_endpos else orig_str
        if start is None:
            start = pos
        if start > endpos:
            return None
    matchpart = _internal_match_patterns(
        subpattern,
        compiled_regex.flags,
        trimmed_str,
        start,
        {},
        allow_empty,
        ord=ord,
        chr=chr,
    )
    if matchpart is None:
        return None
    match_start, match_end = matchpart._fullspan()
    if _traced_binop(match_start, operator.eq, match_end):
        with ResumedTracing():
            orig_len = len(orig_str)
        matchpart._clamp_all_spans(0, orig_len)
    return _Match(
        matchpart._groups,
        pos,
        endpos,
        compiled_regex,
        orig_str,
        matchpart._last_closed,
    )


@assert_tracing(True)
def _realize_bounds(pos: object, endpos: object) -> Tuple[int, Optional[int]]:
    """Convert `pos` and `endpos` to concrete integers, keeping an `endpos` of None."""
    return (
        realize(as_index(pos)),
        None if endpos is None else realize(as_index(endpos)),
    )


def _clamp_bounds(pos: int, endpos: Optional[int], length: int) -> Tuple[int, int]:
    """Clamp `pos` and `endpos` into ``[0, length]``, as `re` does."""
    pos = min(max(pos, 0), length)
    endpos = length if endpos is None else min(max(endpos, 0), length)
    return pos, endpos


def _compile(*a):
    # Symbolic regexes aren't supported, and it's expensive to perform compilation
    # with tracing enabled.
    with NoTracing():
        return re._compile(*deep_realize(a))


@assert_tracing(True)
def _check_str_or_bytes(patt: re.Pattern, obj: Any):
    if not isinstance(patt, re.Pattern):
        raise TypeError  # TODO: e.g. "descriptor 'search' for 're.Pattern' objects doesn't apply to a 'str' object"
    if not isinstance(obj, _STR_AND_BYTES_TYPES):
        raise TypeError(f"expected string or bytes-like object, got '{type(obj)}'")
    if isinstance(patt.pattern, str):
        if isinstance(obj, str):
            return (chr, ord)
        raise TypeError("cannot use a bytes pattern on a string-like object")
    else:
        if isinstance(obj, _ALL_BYTES_TYPES):
            return (lambda i: bytes([i]), lambda i: i)
        raise TypeError("cannot use a string pattern on a bytes-like object")


def _finditer_symbolic(
    patt: re.Pattern,
    string: Union[AnySymbolicStr, BytesLike],
    pos: int,
    endpos: int,
    chr=chr,
    ord=ord,
) -> Iterable[_Match]:
    with NoTracing():
        subpattern = cast(List, parse(patt.pattern, patt.flags))
    last_match_was_empty = False
    start = pos
    while True:
        with NoTracing():
            if start > endpos:
                break
            allow_empty = not last_match_was_empty
            match = _match_pattern(
                patt,
                string,
                pos,
                endpos,
                subpattern,
                allow_empty=allow_empty,
                chr=chr,
                ord=ord,
                start=start,
            )
            last_match_was_empty = False
            if not match:
                start += 1
                continue
        yield match
        with NoTracing():
            if match.start() == match.end():
                if not allow_empty:
                    raise CrossHairInternal("Unexpected empty match")
                last_match_was_empty = True
            else:
                start = match.end()


def _finditer(
    self: re.Pattern,
    string: Union[str, AnySymbolicStr, bytes],
    pos: int = 0,
    endpos: Optional[int] = None,
) -> Iterable[Union[re.Match, _Match]]:
    chr, ord = _check_str_or_bytes(self, string)
    pos, endpos = _realize_bounds(pos, endpos)
    strlen = len(string)
    with NoTracing():
        is_symbolic = isinstance(string, (AnySymbolicStr, BytesLike))
        if is_symbolic:
            pos, endpos = _clamp_bounds(pos, endpos, realize(strlen))
    if is_symbolic:
        try:
            yield from _finditer_symbolic(
                self,
                string,  # type: ignore[arg-type]
                pos,
                endpos,
                chr=chr,
                ord=ord,
            )
            return
        except ReUnhandled as e:
            with NoTracing():
                debug("Unsupported symbolic regex", self.pattern, e)
    if endpos is None:
        yield from re.Pattern.finditer(self, realize(string), pos)
    else:
        yield from re.Pattern.finditer(self, realize(string), pos, endpos)


def _fullmatch(
    self: re.Pattern, string: Union[str, AnySymbolicStr, bytes], pos=0, endpos=None
):
    pos, endpos = _realize_bounds(pos, endpos)
    with NoTracing():
        if isinstance(string, (AnySymbolicStr, BytesLike)):
            with ResumedTracing():
                chr, ord = _check_str_or_bytes(self, string)
            try:
                compiled = cast(List, parse(self.pattern, self.flags))
                compiled.append((AT, AT_END_STRING))
                return _match_pattern(
                    self, string, pos, endpos, compiled, chr=chr, ord=ord
                )
            except ReUnhandled as e:
                debug("Unsupported symbolic regex", self.pattern, e)
        if endpos is None:
            return re.Pattern.fullmatch(self, realize(string), pos)
        else:
            return re.Pattern.fullmatch(self, realize(string), pos, endpos)


def _match(
    self, string: Union[str, AnySymbolicStr], pos=0, endpos=None
) -> Union[None, re.Match, _Match]:
    pos, endpos = _realize_bounds(pos, endpos)
    with NoTracing():
        if isinstance(string, (AnySymbolicStr, BytesLike)):
            with ResumedTracing():
                chr, ord = _check_str_or_bytes(self, string)
            try:
                return _match_pattern(self, string, pos, endpos, chr=chr, ord=ord)
            except ReUnhandled as e:
                debug("Unsupported symbolic regex", self.pattern, e)
        if endpos is None:
            return re.Pattern.match(self, realize(string), pos)
        else:
            return re.Pattern.match(self, realize(string), pos, endpos)


@assert_tracing(True)
def _split(
    self: re.Pattern,
    string: str,
    maxsplit: int = 0,
) -> List:
    _check_str_or_bytes(self, string)
    if not isinstance(maxsplit, int) or not isinstance(self, re.Pattern):
        raise TypeError
    with NoTracing():
        if self.groups > 0 or not isinstance(string, CrossHairValue):
            return self.split(realize(string), realize(maxsplit))
    return split_parts_lazy(self, string, realize(maxsplit))


@assert_tracing(True)
def _search(
    self: re.Pattern,
    string: Union[str, AnySymbolicStr, bytes],
    pos: int = 0,
    endpos: Optional[int] = None,
) -> Union[None, re.Match, _Match]:
    chr, ord = _check_str_or_bytes(self, string)
    pos, endpos = _realize_bounds(pos, endpos)
    mylen = string.__len__()
    with NoTracing():
        if isinstance(string, (AnySymbolicStr, BytesLike)):
            pos, endpos = _clamp_bounds(pos, endpos, realize(mylen))
            try:
                subpattern = cast(List, parse(self.pattern, self.flags))
                for start in range(pos, endpos + 1):
                    match = _match_pattern(
                        self,
                        string,
                        pos,
                        endpos,
                        subpattern,
                        chr=chr,
                        ord=ord,
                        start=start,
                    )
                    if match:
                        return match
                return None
            except ReUnhandled as e:
                debug("Unsupported symbolic regex", self.pattern, e)
        if endpos is None:
            return re.Pattern.search(self, realize(string), pos)
        else:
            return re.Pattern.search(self, realize(string), pos, endpos)


def _sub(self, repl, string, count=0):
    result, _ = _subn(self, repl, string, count)
    return result


@assert_tracing(True)
def _subn(
    self: re.Pattern, repl: Union[str, Callable], string: str, count: int = 0
) -> Tuple[str, int]:
    if not isinstance(self, re.Pattern):
        raise TypeError
    if isinstance(repl, _STR_AND_BYTES_TYPES):
        _check_str_or_bytes(self, repl)

        def replfn(m):
            return m.expand(repl)

    elif callable(repl):
        replfn = repl
    else:
        raise TypeError
    _check_str_or_bytes(self, string)
    if not isinstance(count, int):
        raise TypeError
    pieces = []
    replacements = 0
    unreplaced_start = 0
    for match in self.finditer(string):
        if count != 0 and replacements >= count:
            break
        pieces.append(string[unreplaced_start : match.start()])
        pieces.append(replfn(match))
        unreplaced_start = match.end()
        replacements += 1
    pieces.append(string[unreplaced_start:])
    return (string[:0].join(pieces), replacements)


# A few concrete patterns tried first (forked over) to curate the path tree
# toward common match shapes -- zero/one/two groups, and a non-zero start.  The
# final branch compiles an arbitrary realized string, so the space of patterns
# stays complete (if painfully slow to explore): omitting it would restrict
# symbolic patterns to these shapes and let CrossHair unsoundly confirm false
# universals, the way pinning Decimal to zero once did.
_COMMON_PATTERNS = [
    re.compile(pattern, re.DOTALL)
    for pattern in (r"(.*)", r"(.*)(.*)", r"([0-9]+)", r".*")
]


def _make_pattern(factory: SymbolicFactory, typ=None) -> re.Pattern:
    space = factory.space
    for idx, pattern in enumerate(_COMMON_PATTERNS):
        if space.smt_fork(desc=f"re_common_pattern_{idx}"):
            return pattern
    return re.compile(realize(factory(str, "_pattern")))


# Python code cannot instantiate re.Match directly, so we derive one from the
# existing (sound) match machinery: search a symbolic string with a symbolic
# pattern and IgnoreAttempt on no-match, so every Match handed out is a real,
# reachable result.
def _make_match(factory: SymbolicFactory) -> re.Match:
    string = factory(str, "_string")
    pattern = factory(re.Pattern, "_pattern")
    with ResumedTracing():
        match = pattern.search(string)
        if match is None:
            raise IgnoreAttempt("string did not match pattern")
        return match


def make_registrations():
    register_type(re.Pattern, _make_pattern)
    register_type(re.Match, _make_match)
    register_patch(re._compile, _compile)
    register_patch(re.Pattern.search, _search)
    register_patch(re.Pattern.match, _match)
    if hasattr(re.Pattern, "prefixmatch"):  # Python 3.15+
        register_patch(re.Pattern.prefixmatch, _match)
    register_patch(re.Pattern.fullmatch, _fullmatch)
    register_patch(re.Pattern.split, _split)
    register_patch(re.Pattern.findall, with_realized_args(re.Pattern.findall))
    register_patch(re.Pattern.finditer, _finditer)
    register_patch(re.Pattern.sub, _sub)
    register_patch(re.Pattern.subn, _subn)
