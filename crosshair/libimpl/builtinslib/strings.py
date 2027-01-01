import codecs
import operator as ops
import re
import string
import sys
from abc import abstractmethod
from collections.abc import Mapping
from itertools import zip_longest
from numbers import Integral
from sys import maxunicode
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple, Type, Union

from crosshair import smt
from crosshair.core import (
    deep_realize,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_realized_args,
    with_symbolic_self,
)
from crosshair.libimpl.builtinslib import (
    _MISSING,
    _NO_OVERRIDE,
    _REFLECTED_METHOD_FOR_OP,
    SymbolicBool,
    SymbolicInt,
    invoke_dunder,
    invoke_dunder_or_realize,
    invoke_text_dunder,
    lookup_dunder,
    make_concrete_or_symbolic,
    smt_not,
    try_subclass_reflected,
    typeable_value,
)
from crosshair.libimpl.builtinslib.sequences import (
    SequenceConcatenation,
    SliceView,
    SymbolicBoundedIntTuple,
    SymbolicList,
)
from crosshair.libimpl.builtinslib.text import (
    AbcString,
    _join,
    select_first,
)
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing
from crosshair.unicode_categories import (
    SmtFn,
    smt_casefold_1st,
    smt_casefold_2nd,
    smt_casefold_3rd,
    smt_casefold_changes,
    smt_casefold_has_2nd,
    smt_casefold_has_3rd,
    smt_is_alnum,
    smt_is_alpha,
    smt_is_ascii,
    smt_is_case_ignorable,
    smt_is_cased,
    smt_is_decimal,
    smt_is_digit,
    smt_is_lower,
    smt_is_newline,
    smt_is_numeric,
    smt_is_printable,
    smt_is_space,
    smt_is_title,
    smt_is_upper,
    smt_lower_1st,
    smt_lower_2nd,
    smt_lower_changes,
    smt_lower_has_2nd,
    smt_title_1st,
    smt_title_2nd,
    smt_title_3rd,
    smt_title_changes,
    smt_title_has_2nd,
    smt_title_has_3rd,
    smt_upper_1st,
    smt_upper_2nd,
    smt_upper_3rd,
    smt_upper_changes,
    smt_upper_has_2nd,
    smt_upper_has_3rd,
)
from crosshair.util import (
    CrossHairInternal,
    CrossHairValue,
    EmulatesTypeAttributes,
    assert_tracing,
    name_of_type,
)

_ASCII_IDENTIFIER_RE = re.compile("[a-zA-Z_][a-zA-Z0-9_]*")


class AnySymbolicStr(AbcString, EmulatesTypeAttributes):
    _ch_select_first = staticmethod(select_first)

    def __ch_is_deeply_immutable__(self) -> bool:
        return True

    def __deepcopy__(self, memo):
        return self

    def __ch_pytype__(self):
        return str

    @abstractmethod
    def __ch_realize__(self):
        # AnySymbolicStr is an ABC (via AbcString), so a concrete subclass that
        # forgets to override __ch_realize__ fails to instantiate. Reaching this
        # body means that enforcement was bypassed, which is a CrossHair bug.
        raise CrossHairInternal("abstract AnySymbolicStr.__ch_realize__ reached")

    def __str__(self):
        with NoTracing():
            return self.__ch_realize__()

    def __repr__(self):
        return repr(self.__str__())  # TODO symbolic repr'ing should be possible

    def _cmp_op(self, other, op):
        assert op in (ops.lt, ops.le, ops.gt, ops.ge)
        res = try_subclass_reflected(str, self, other, _REFLECTED_METHOD_FOR_OP[op])
        if res is not _NO_OVERRIDE:
            return res
        if not isinstance(other, str):
            raise TypeError
        eq = self._eq_str(other) if hasattr(self, "_eq_str") else NotImplemented
        if eq is NotImplemented:
            eq = self == other
        if eq:
            return True if op in (ops.le, ops.ge) else False
        for mych, otherch in zip_longest(iter(self), iter(other)):
            if mych == otherch:
                continue
            if mych is None:
                lessthan = True
            elif otherch is None:
                lessthan = False
            else:
                lessthan = ord(mych) < ord(otherch)
            return lessthan if op in (ops.lt, ops.le) else not lessthan
        assert False

    def __lt__(self, other):
        return self._cmp_op(other, ops.lt)

    def __le__(self, other):
        return self._cmp_op(other, ops.le)

    def __gt__(self, other):
        return self._cmp_op(other, ops.gt)

    def __ge__(self, other):
        return self._cmp_op(other, ops.ge)

    def __bool__(self):
        return realize(self.__len__() > 0)

    def capitalize(self):
        if self.__len__() == 0:
            return ""
        return self[0].title() + "".join(
            [self._lower_at(idx) for idx in range(1, len(self))]
        )

    def casefold(self):
        if len(self) != 1:
            return "".join([ch.casefold() for ch in self])
        char = self[0]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_casefold_changes(smt_codepoint)):
                return char
            smt_1st = smt_casefold_1st(smt_codepoint)
            if not space.smt_fork(smt_casefold_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_casefold_2nd(smt_codepoint)
            if not space.smt_fork(smt_casefold_has_3rd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
            smt_3rd = smt_casefold_3rd(smt_codepoint)
            return LazyIntSymbolicStr(
                [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
            )

    def encode(self, encoding="utf-8", errors="strict"):
        return codecs.encode(self, encoding, errors)

    def _chars_in_maskfn(self, maskfn: smt.ExprRef, ret_if_empty=False):
        # Holds common logic behind the str.is* methods
        space = context_statespace()
        with ResumedTracing():
            if self.__len__() == 0:
                return ret_if_empty
            for char in self:
                codepoint = ord(char)
                with NoTracing():
                    smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                    if not space.smt_fork(maskfn(smt_codepoint)):
                        return False
        return True

    def isalnum(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_alnum)

    def isalpha(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_alpha)

    def isascii(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_ascii, ret_if_empty=True)

    def isdecimal(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_decimal)

    def isdigit(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_digit)

    def isidentifier(self):
        if _ASCII_IDENTIFIER_RE.fullmatch(self):
            return True
        elif self.isascii():
            return False
        # The full unicode rules are complex! Resort to realization.
        # (see https://docs.python.org/3.3/reference/lexical_analysis.html#identifiers)
        with NoTracing():
            return realize(self).isidentifier()

    def islower(self):
        with NoTracing():
            space = context_statespace()
        if self.__len__() == 0:
            return False
        found_one = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                # (istitle covers title and upper)
                if space.smt_fork(smt_is_title(smt_codepoint)):
                    return False
                if space.smt_fork(smt_is_lower(smt_codepoint)):
                    found_one = True
        return found_one

    def isnumeric(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_numeric)

    def isprintable(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_printable, ret_if_empty=True)

    def isspace(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_space)

    def istitle(self):
        with NoTracing():
            space = context_statespace()
        expect_upper = True
        found_char = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if space.smt_fork(smt_is_title(smt_codepoint)):
                    if not expect_upper:
                        return False
                    expect_upper = False
                    found_char = True
                elif space.smt_fork(smt_is_lower(smt_codepoint)):
                    if expect_upper:
                        return False
                else:  # (uncased)
                    expect_upper = True
        return found_char

    def isupper(self):
        with NoTracing():
            space = context_statespace()
        if self.__len__() == 0:
            return False
        found_one = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if space.smt_fork(smt_is_upper(smt_codepoint)):
                    found_one = True
                elif space.smt_fork(
                    smt.or_(smt_is_lower(smt_codepoint), smt_is_title(smt_codepoint))
                ):
                    return False
        return found_one

    def join(self, itr):
        return _join(self, itr, self_type=str, item_type=str)

    def lower(self):
        return "".join([self._lower_at(idx) for idx in range(len(self))])

    def _lower_at(self, idx: int):
        """Lowercase the character at `idx`, as a part of lowercasing this string."""
        char = self[idx]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_lower_changes(smt_codepoint)):
                return char
            if space.smt_fork(smt.eq(smt_codepoint, smt.int_val(0x3A3))):
                with ResumedTracing():
                    lower_sigma = 0x3C3 - self._is_final_sigma_at(idx)
                return LazyIntSymbolicStr([lower_sigma])
            smt_1st = smt_lower_1st(smt_codepoint)
            if not space.smt_fork(smt_lower_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_lower_2nd(smt_codepoint)
            return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])

    def _is_final_sigma_at(self, idx: int) -> bool:
        """
        Whether the capital sigma at `idx` is at the end of a word.

        The result is symbolic rather than a branch.
        """
        cased_before = False
        for before in range(idx):
            ignorable = self._char_at_matches(before, smt_is_case_ignorable)
            cased = self._char_at_matches(before, smt_is_cased)
            cased_before = (ignorable & cased_before) | (smt_not(ignorable) & cased)
        cased_after = False
        all_ignorable_so_far = True
        for after in range(idx + 1, len(self)):
            ignorable = self._char_at_matches(after, smt_is_case_ignorable)
            cased = self._char_at_matches(after, smt_is_cased)
            cased_after = cased_after | (
                all_ignorable_so_far & smt_not(ignorable) & cased
            )
            all_ignorable_so_far = all_ignorable_so_far & ignorable
        return cased_before & smt_not(cased_after)

    def _char_at_matches(self, idx: int, maskfn: SmtFn) -> bool:
        codepoint = ord(self[idx])
        with NoTracing():
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            return SymbolicBool(maskfn(smt_codepoint))  # type: ignore

    def lstrip(self, chars=None):
        if chars is None:

            def filter(ch):
                return ch.isspace()

        elif isinstance(chars, str):

            def filter(ch):
                return ch in chars

        else:
            raise TypeError
        for idx, ch in enumerate(self):
            if not filter(ch):
                return self[idx:]
        return ""

    def rstrip(self, chars=None):
        if chars is None:

            def filter(ch):
                return ch.isspace()

        elif isinstance(chars, str):

            def filter(ch):
                return ch in chars

        else:
            raise TypeError
        end = self.__len__()
        while end > 0 and filter(self[end - 1]):
            end -= 1
        return self[:end]

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)

    def swapcase(self):
        with NoTracing():
            space = context_statespace()
        ret = ""
        for idx, char in enumerate(self):
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                is_lower = space.smt_fork(smt_is_lower(smt_codepoint))
                is_upper = not is_lower and space.smt_fork(smt_is_upper(smt_codepoint))
            if is_lower:
                ret += char.upper()
            elif is_upper:
                ret += self._lower_at(idx)
            else:
                ret += char
        return ret

    def _title_one_char(self, smt_codepoint: smt.ExprRef):
        space = context_statespace()
        smt_1st = smt_title_1st(smt_codepoint)
        if not space.smt_fork(smt_title_has_2nd(smt_codepoint)):
            return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
        smt_2nd = smt_title_2nd(smt_codepoint)
        if not space.smt_fork(smt_title_has_3rd(smt_codepoint)):
            return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
        smt_3rd = smt_title_3rd(smt_codepoint)
        return LazyIntSymbolicStr(
            [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
        )

    def title(self):
        with NoTracing():
            space = context_statespace()
            do_upper = True
            ret = ""
        for idx, ch in enumerate(self):
            codepoint = ord(ch)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if not space.smt_fork(smt_is_cased(smt_codepoint)):
                    ret += ch
                    do_upper = True
                    continue
                if not do_upper:
                    with ResumedTracing():
                        ret += self._lower_at(idx)
                    continue
                # Title case this one
                if space.smt_fork(smt_title_changes(smt_codepoint)):
                    ret += self._title_one_char(smt_codepoint)
                else:
                    # Already title cased
                    ret += ch
                do_upper = False
        return ret

    def translate(self, table: Mapping[int, Union[int, str, None]]) -> str:
        retparts: List[str] = []
        for ch in self:
            try:
                target = table[ord(ch)]
            except (KeyError, IndexError):
                retparts.append(ch)
                continue
            if isinstance(target, int):
                retparts.append(chr(target))
            elif isinstance(target, str):
                retparts.append(target)
            elif target is not None:
                raise TypeError
        return "".join(retparts)

    def upper(self):
        if len(self) != 1:
            return "".join([ch.upper() for ch in self])
        char = self[0]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_upper_changes(smt_codepoint)):
                return char
            smt_1st = smt_upper_1st(smt_codepoint)
            if not space.smt_fork(smt_upper_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_upper_2nd(smt_codepoint)
            if not space.smt_fork(smt_upper_has_3rd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
            smt_3rd = smt_upper_3rd(smt_codepoint)
            return LazyIntSymbolicStr(
                [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
            )


class LazyIntSymbolicStr(AnySymbolicStr, CrossHairValue):
    """
    A symbolic string that lazily generates SymbolicInt-based characters as needed.

    It is backed by a concrete list of (SymbolicInt) codepoints.
    """

    def __init__(
        self, smtvar: Union[str, Sequence[Union[int, SymbolicInt]]], typ: Type = str
    ):
        assert typ == str
        if isinstance(smtvar, str):
            self._codepoints: Sequence[int] = SymbolicBoundedIntTuple(
                [(0, maxunicode)], smtvar
            )
        elif isinstance(
            smtvar,
            (
                SymbolicBoundedIntTuple,
                SliceView,
                SequenceConcatenation,
                list,  # TODO: are we sharing mutable state here?
                tuple,
            ),
        ):
            self._codepoints = smtvar
        elif isinstance(smtvar, SymbolicList):
            self._codepoints = smtvar.inner  # use the (immutable) contents
        else:
            raise CrossHairInternal(
                f"Unexpected LazyIntSymbolicStr initializer of type {type(smtvar)}"
            )

    def __ch_realize__(self) -> object:
        codepoints = deep_realize(self._codepoints)
        return "".join(map(chr, codepoints))

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional[CrossHairValue]:
        if isinstance(val, str):
            return LazyIntSymbolicStr(list(map(ord, val)))
        return None

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if isinstance(other_value, str):
            return smt_for_python_eq(self._codepoints, list(map(ord, other_value)))
        return None

    def __hash__(self):
        return hash(self.__str__())

    def __len__(self):
        return self._codepoints.__len__()

    def __contains__(self, other):
        if len(other) == 0:
            return True
        _, match, _ = self.partition(other)
        return match != ""

    def _eq_str(self, other):
        with NoTracing():
            mypoints = self._codepoints
            if isinstance(other, LazyIntSymbolicStr):
                otherpoints = other._codepoints
            elif isinstance(other, str):
                otherpoints = [ord(ch) for ch in other]
            else:
                return NotImplemented
            if isinstance(mypoints, (list, tuple)) and isinstance(
                otherpoints, (list, tuple)
            ):
                if len(mypoints) != len(otherpoints):
                    return False
                with ResumedTracing():
                    return all([a == b for a, b in zip(mypoints, otherpoints)])
            with ResumedTracing():
                return mypoints == otherpoints

    def __eq__(self, other):
        res = try_subclass_reflected(str, self, other, "__eq__")
        if res is not _NO_OVERRIDE:
            return res
        return self._eq_str(other)

    def __ne__(self, other):
        res = try_subclass_reflected(str, self, other, "__ne__")
        if res is not _NO_OVERRIDE:
            return res
        eq = self._eq_str(other)
        if eq is NotImplemented:
            return NotImplemented
        return not bool(eq)

    def __getitem__(self, i):
        with NoTracing():
            if not isinstance(i, (Integral, slice)):
                raise TypeError(type(i))
            # This could/should? be symbolic by naming all the possibilities.
            # Note the slice case still must realize the return length.
            # Especially because we no longer explore realization trees except
            # as a last resort.
            i = deep_realize(i)
            with ResumedTracing():
                newcontents = self._codepoints[i]
            if not isinstance(i, slice):
                newcontents = [newcontents]
            return LazyIntSymbolicStr(newcontents)

    # # TODO: let's try overriding __iter__ too for performance:
    # def __iter__(self):
    #     for ch in self._codepoints:
    #         with NoTracing():
    #             ret = LazyIntSymbolicStr([ch])
    #         yield ret

    @classmethod
    def _force_into_codepoints(cls, other):
        assert not is_tracing()
        other = typeable_value(other)
        if isinstance(other, LazyIntSymbolicStr):
            return other._codepoints
        elif isinstance(other, str):
            return list(map(ord, other))
        elif isinstance(other, AnySymbolicStr):
            with ResumedTracing():
                return list(map(ord, other))
        else:
            raise TypeError

    def __add__(self, other):
        res = try_subclass_reflected(str, self, other, "__radd__")
        if res is not _NO_OVERRIDE:
            return res
        with NoTracing():
            newpoints = LazyIntSymbolicStr._force_into_codepoints(other)
            return LazyIntSymbolicStr(self._codepoints + newpoints)

    def __radd__(self, other):
        with NoTracing():
            newpoints = LazyIntSymbolicStr._force_into_codepoints(other)
            return LazyIntSymbolicStr(newpoints + self._codepoints)

    def __mul__(self, other):
        if isinstance(other, Integral):
            ret = ""
            while other > 0:
                ret += self
                other -= 1
            return ret
        return NotImplemented

    __rmul__ = __mul__

    # Hooks for the shared symbolic algorithms in AbcString (find/partition/...):
    @property
    def _ch_codepoints(self):
        return self._codepoints

    def _ch_make(self, codepoints):
        with NoTracing():
            return LazyIntSymbolicStr(codepoints)

    def _ch_operand_points(self, operand):
        if not isinstance(operand, str):
            raise TypeError
        return [ord(ch) for ch in operand]

    def _ch_is_space(self, point):
        with NoTracing():
            smt_point = SymbolicInt._coerce_to_smt_sort(point)
            return context_statespace().smt_fork(smt_is_space(smt_point))

    def _ch_is_line_break(self, point):
        with NoTracing():
            smt_point = SymbolicInt._coerce_to_smt_sort(point)
            return context_statespace().smt_fork(smt_is_newline(smt_point))


def _chr(i: int) -> Union[str, LazyIntSymbolicStr]:
    if i < 0 or i > 0x10FFFF:
        raise ValueError
    with NoTracing():
        if isinstance(i, SymbolicInt):
            return LazyIntSymbolicStr([i])
    return chr(realize(i))


def _ord(c: str) -> int:
    if len(c) != 1:
        raise TypeError
    with NoTracing():
        if isinstance(c, LazyIntSymbolicStr):
            return c._codepoints[0]
    return ord(realize(c))


def _str(*a, **kw) -> Union[str, AnySymbolicStr]:
    with NoTracing():
        if len(a) == 1 and not kw:
            (self,) = a
            if isinstance(self, AnySymbolicStr):
                return self
            with ResumedTracing():
                return invoke_text_dunder(self, "__str__")
    return str(*map(realize, a), **deep_realize(kw))


class TextLayout(NamedTuple):
    """
    How to fit text into a field.

    `align` is one of "<", ">", or "^". A `precision` of None does not truncate.
    """

    align: str
    fill: str = " "
    width: int = 0
    precision: Optional[int] = None


@assert_tracing(True)
def _lay_out_text(text: str, layout: TextLayout) -> str:
    """Truncate and then pad a (possibly symbolic) string."""
    align, fill, width, precision = layout
    if precision is not None:
        text = text[:precision]
    if width == 0:
        return text
    if align == "<":
        return text.ljust(width, fill)
    if align == "^":
        text = text.rjust((width + len(text)) // 2, fill)
        return text.ljust(width, fill)
    return text.rjust(width, fill)


_TEXT_FORMAT_SPEC = re.compile(
    r"""
    (?: (?P<fill> . )? (?P<align> [<>^] ) )?
    (?P<zero> 0 )?
    (?P<width> [0-9]{0,9} )
    (?: \. (?P<precision> [0-9]{1,9} ) )?
    s?
    """,
    re.VERBOSE | re.DOTALL,
)


@assert_tracing(False)
def _parse_text_format_spec(format_spec: str) -> Optional[TextLayout]:
    """
    Parse a `format()` specification for a string.

    Returns None if the specification is invalid or uses rare features.
    """
    match = _TEXT_FORMAT_SPEC.fullmatch(format_spec)
    if match is None:
        return None
    precision = match["precision"]
    return TextLayout(
        align=match["align"] or "<",
        fill=match["fill"] or ("0" if match["zero"] else " "),
        width=int(match["width"] or 0),
        precision=None if precision is None else int(precision),
    )


def _format(obj: object, format_spec: str = "") -> Union[str, AnySymbolicStr]:
    with NoTracing():
        if isinstance(format_spec, AnySymbolicStr):
            format_spec = realize(format_spec)
        if isinstance(obj, AnySymbolicStr) and isinstance(format_spec, str):
            layout = _parse_text_format_spec(format_spec)
            if layout is not None:
                with ResumedTracing():
                    return _lay_out_text(obj, layout)  # type: ignore
        obj = deep_realize(obj)
        uses_str = format_spec == "" and (
            lookup_dunder(type(obj), "__format__") is object.__dict__["__format__"]
        )
    if uses_str:
        return str(obj)
    result = invoke_dunder(obj, "__format__", format_spec)
    if result is not _MISSING:
        return result
    return format(obj, format_spec)


def _object_str(self: object) -> str:
    return invoke_dunder_or_realize(self, "__repr__")  # type: ignore


def _sys_intern(string: str) -> str:
    with NoTracing():
        if isinstance(string, AnySymbolicStr):
            # TODO: Revisit once IS_OP is intercepted for symbolic strings; this
            # result is not identical to other interned strings of equal value.
            return string
    return sys.intern(string)


def _str_join(self, itr) -> str:
    return _join(self, itr, self_type=str, item_type=str)


def _str_format(self, /, *a, **kw) -> Union[AnySymbolicStr, str]:
    # positional-only: str.format takes a "self" keyword field ("{self}".format(self=x))
    template = realize(self)
    return string.Formatter().format(template, *a, **kw)


def _str_format_map(self, map) -> Union[AnySymbolicStr, str]:
    template = realize(self)
    return string.Formatter().vformat(template, (), map)


_PERCENT_SPEC = re.compile(
    r"""
    %% |
    %
    (?: \( (?P<key> [^()]* ) \) )?
    (?P<layout>
      (?P<flags> [-+\ #0]* )
      (?P<width> \* | [0-9]{0,9} )
      (?: \. (?P<precision> \* | [0-9]{0,9} ) )?
    )
    [hlL]?
    (?P<conversion> [diouxXeEfFgGcrsa] )
    """,
    re.VERBOSE,
)


_TEXT_CONVERTERS = {"s": str, "r": repr, "a": ascii}


@assert_tracing(False)
def _parse_percent_template(
    template: str,
) -> Optional[Tuple[List[Tuple[str, re.Match]], str]]:
    """
    Split a percent-formatting template into its conversion specifiers.

    Returns (literal prefix, specifier) pairs and the trailing literal, or None if
    the template is malformed or uses an unusual combination of features.
    """
    specs: List[Tuple[str, re.Match]] = []
    literal = ""
    pos = 0
    for match in _PERCENT_SPEC.finditer(template):
        skipped = template[pos : match.start()]
        if "%" in skipped:
            return None
        literal += skipped
        pos = match.end()
        if match["conversion"] is None:
            literal += "%"
        else:
            specs.append((literal, match))
            literal = ""
    if "%" in template[pos:]:
        return None
    keyed = [spec for _, spec in specs if spec["key"] is not None]
    if keyed and (
        len(keyed) != len(specs) or any("*" in spec["layout"] for spec in keyed)
    ):
        return None
    return specs, literal + template[pos:]


def _is_percent_mapping(value: object) -> bool:
    if isinstance(value, (str, tuple)):
        return False
    with NoTracing():
        return lookup_dunder(type(value), "__getitem__") is not _MISSING


@assert_tracing(False)
def _percent_text_layout(spec: re.Match) -> TextLayout:
    precision = spec["precision"]
    return TextLayout(
        align="<" if "-" in spec["flags"] else ">",
        width=int(spec["width"] or 0),
        precision=None if precision is None else int(precision or 0),
    )


def _str_percent_format(self, other):
    if not isinstance(self, str):
        raise TypeError(
            "descriptor '__mod__' requires a 'str' object but "
            f"received a '{name_of_type(type(self))}'"
        )
    template = realize(self)
    with NoTracing():
        parsed = _parse_percent_template(template)
        specs, suffix = parsed or ([], "")
        keyed = bool(specs) and specs[0][1]["key"] is not None
        num_args = sum(1 + spec["layout"].count("*") for _, spec in specs)
    values = other if isinstance(other, tuple) else (other,)
    with NoTracing():
        if isinstance(values, tuple):
            # Ignore the overrides of tuple subclasses, as native formatting does.
            values = tuple.__getitem__(values, slice(None))
    if not specs:
        args_match = False
    elif keyed:
        args_match = _is_percent_mapping(other)
    elif isinstance(other, tuple):
        args_match = len(values) == num_args
    else:
        args_match = num_args == 1
    if not args_match:
        return template.__mod__(deep_realize(other))

    pieces = []
    arg_idx = 0
    for literal, spec in specs:
        pieces.append(literal)
        layout_args = ()
        if keyed:
            arg = other[spec["key"]]
        else:
            arg_end = arg_idx + spec["layout"].count("*")
            layout_args = deep_realize(tuple(values[arg_idx:arg_end]))
            arg = values[arg_end]
            arg_idx = arg_end + 1
        conversion = spec["conversion"]
        if conversion in _TEXT_CONVERTERS:
            arg = _TEXT_CONVERTERS[conversion](arg)
            conversion = "s"
            with NoTracing():
                can_lay_out = isinstance(arg, AnySymbolicStr) and not layout_args
                layout = _percent_text_layout(spec) if can_lay_out else None
            if layout is not None:
                pieces.append(_lay_out_text(arg, layout))
                continue
        native_spec = "%" + spec["layout"] + conversion
        native_args = (*layout_args, deep_realize(arg))
        try:
            pieces.append(native_spec.__mod__(native_args))
        except (TypeError, ValueError, OverflowError):
            # Error messages can mention an argument's position in the full template.
            return str.__mod__(template, deep_realize(other))
    pieces.append(suffix)
    return "".join(pieces)


def _str_startswith(self, substr, start=None, end=None) -> bool:
    with NoTracing():
        if isinstance(self, LazyIntSymbolicStr):
            with ResumedTracing():
                return self.startswith(substr, start, end)
        elif not isinstance(self, str):
            raise TypeError
        # Handle native values with native implementation:
        if type(substr) is str:
            return self.startswith(substr, start, end)
        if type(substr) is tuple:
            if all(type(s) is str for s in substr):
                return self.startswith(substr, start, end)
        symbolic_self = LazyIntSymbolicStr([ord(c) for c in self])
    return symbolic_self.startswith(substr, start, end)


def _str_contains(
    self: str, other: Union[str, AnySymbolicStr]
) -> Union[bool, SymbolicBool]:
    with NoTracing():
        if not isinstance(self, str):
            raise TypeError
        if not isinstance(other, AnySymbolicStr):
            return self.__contains__(other)
        my_codepoints = [ord(c) for c in self]
        with ResumedTracing():
            len_to_find = realize(len(other))
            other_codepoints: List = [ord(c) for c in other]
        num_options = len(self) + 1 - len_to_find
        other_codepoints = list(map(SymbolicInt._coerce_to_smt_sort, other_codepoints))
        codepoint_options = [
            my_codepoints[i : i + len_to_find] for i in range(num_options)
        ]
        conjunctions = (
            smt.and_(
                *(
                    smt.eq(cp1, smt.int_val(cp2))
                    for (cp1, cp2) in zip(other_codepoints, cps)
                )
            )
            for cps in codepoint_options
        )
        return SymbolicBool(smt.or_(*conjunctions))


def make_registrations() -> None:
    register_type(str, make_concrete_or_symbolic(LazyIntSymbolicStr))
    register_patch(chr, _chr)
    register_patch(ord, _ord)

    # Patches on str
    # Note that we even patch methods with no arguments like str.isspace() - this
    # handles (unlikely) situations like str.isspace(<symbolic string>).
    names_to_str_patch = [
        "capitalize",
        "casefold",
        "center",
        "count",
        "endswith",
        "expandtabs",
        "find",
        # TODO patch str.format str.format_map?
        "index",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "isidentifier",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        # TODO patch str.join?
        "ljust",
        "lower",
        "lstrip",
        "partition",
        "replace",
        "rfind",
        "rindex",
        "rjust",
        "rpartition",
        "rsplit",
        "rstrip",
        "split",
        "splitlines",
        # TODO: patch startswith?
        "strip",
        "swapcase",
        "title",
        "translate",
        "upper",
        "zfill",
        "removeprefix",
        "removesuffix",
    ]
    for name in names_to_str_patch:
        assert hasattr(str, name), f"'{name}' not on str"
        orig_impl = getattr(str, name)
        register_patch(orig_impl, with_symbolic_self(LazyIntSymbolicStr, orig_impl))

    register_patch(str, _str)
    register_patch(object.__dict__["__str__"], _object_str)
    register_patch(sys.intern, _sys_intern)
    register_patch(str.encode, with_realized_args(str.encode))
    register_patch(format, _format)
    register_patch(str.format, _str_format)
    register_patch(str.format_map, _str_format_map)
    register_patch(str.startswith, _str_startswith)
    register_patch(str.__contains__, _str_contains)
    register_patch(str.join, _str_join)
    register_patch(str.maketrans, with_realized_args(str.maketrans, deep=True))
    register_patch(str.__repr__, with_symbolic_self(LazyIntSymbolicStr, str.__repr__))
    register_patch(str.__mod__, _str_percent_format)
