import collections.abc
import operator as ops
import re
from collections import UserString
from numbers import Integral
from sys import version_info
from typing import Callable, List, Mapping, Sequence, Type, TypeVar, Union

from crosshair import smt
from crosshair.core import deep_realize, realize
from crosshair.libimpl.builtinslib import SymbolicBool, SymbolicInt, force_to_smt_sort
from crosshair.tracers import NoTracing
from crosshair.util import assert_tracing, name_of_type

# Similar to UserString, but allows you to lazily supply the contents
# when accessed.

# Sadly, this illusion doesn't fully work: various Python operations
# require a actual strings or subclasses.
# (see related issue: https://bugs.python.org/issue16397)

# TODO: Our symbolic strings likely already override most of these methods.
# Consider removing this class.

_MISSING = object()


def _real_string(thing: object):
    with NoTracing():
        return thing.data if isinstance(thing, (UserString, AbcString)) else thing


def _real_affix(thing: object):
    # startswith/endswith accept a single prefix/suffix OR a tuple of them
    if isinstance(thing, tuple):
        return tuple(_real_string(t) for t in thing)
    return _real_string(thing)


def _real_int(thing: object):
    return thing.__int__() if isinstance(thing, Integral) else thing


def _unfindable_range(start, end, mylen: int) -> bool:
    """Emulate the preliminary bounds checks CPython makes before searching for a
    substring (in str.find, str.startswith, etc)."""
    if start is None or start == 0 or start <= -mylen:
        return False
    # `start` is defined and points past 0:
    if end is None or end >= mylen:
        return start > mylen
    # `end` is defined and points before the end of the string:
    if start < 0:
        start += mylen
    if end < 0:
        end += mylen
    return start > end


def _matches_at(points, index: int, subpoints):
    sublen = len(subpoints)
    if sublen == 1:
        return points[index] == subpoints[0]
    # all()/zip defers the character comparisons into one SMT query.
    return all(a == b for a, b in zip(points[index : index + sublen], subpoints))


class AbcString(collections.abc.Sequence, collections.abc.Hashable):
    """
    Implement just ``__str__``.

    Useful for making lazy strings.
    """

    data = property(lambda s: s.__str__())

    def __repr__(self):
        return repr(self.data)

    def __hash__(self):
        return hash(self.data)

    def __eq__(self, string):
        return self.data == _real_string(string)

    def __lt__(self, string):
        return self.data < _real_string(string)

    def __le__(self, string):
        return self.data <= _real_string(string)

    def __gt__(self, string):
        return self.data > _real_string(string)

    def __ge__(self, string):
        return self.data >= _real_string(string)

    def __contains__(self, char):
        return _real_string(char) in self.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    def __add__(self, other):
        other = _real_string(other)
        if isinstance(other, str):
            return self.data + other
        return self.data + str(other)

    def __radd__(self, other):
        other = _real_string(other)
        if isinstance(other, str):
            return other + self.data
        return str(other) + self.data

    def __mul__(self, n):
        return self.data * n

    def __rmul__(self, n):
        return self.data * n

    def __mod__(self, args):
        return self.data % args

    def __rmod__(self, template):
        return str(template) % self.data

    # the following methods are defined in alphabetical order:
    def capitalize(self):
        return self.data.capitalize()

    def casefold(self):
        return self.data.casefold()

    def center(self, width, fillchar=_MISSING):
        fillpoint = self._ch_fill_point(fillchar)
        margin = self._ch_margin(width)
        left = margin // 2
        if margin % 2 == 1 and width % 2 == 1:
            left += 1
        return self._ch_pad(left, margin - left, fillpoint)

    def count(self, sub, start=None, end=None):
        subpoints = self._ch_search_operand_points(sub)
        sliced = self[start:end]
        if len(subpoints) == 0:
            return len(sliced) + 1
        if len(subpoints) == 1:
            points = sliced._ch_codepoints
            return sum(_matches_at(points, i, subpoints) for i in range(len(sliced)))
        total, pos, step = 0, 0, len(subpoints)
        while True:
            idx = sliced.find(sub, pos)
            if idx == -1:
                return total
            total += 1
            pos = idx + step

    def encode(self, encoding=_MISSING, errors=_MISSING):
        if encoding is not _MISSING:
            if errors is not _MISSING:
                return self.data.encode(encoding, errors)
            return self.data.encode(encoding)
        return self.data.encode()

    def endswith(self, suffix, start=None, end=None):
        if isinstance(suffix, tuple):
            return any(self.endswith(s, start, end) for s in suffix)
        suffixpoints = self._ch_operand_points(suffix)
        slen = len(suffixpoints)
        matchable = self if start is None and end is None else self[start:end]
        if slen == 0:
            return not _unfindable_range(start, end, len(self))
        if slen > len(matchable):
            return False
        tail = matchable._ch_codepoints[-slen:]
        return all(a == b for a, b in zip(tail, suffixpoints))

    def expandtabs(self, tabsize=8):
        if not isinstance(tabsize, Integral):
            raise TypeError
        tabsize = _real_int(tabsize)
        result = []
        column = 0
        for point in self._ch_codepoints:
            if point == 9:  # tab
                if tabsize > 0:
                    width = tabsize - column % tabsize
                    result.extend([32] * width)
                    column += width
            elif any([point == 10, point == 13]):
                result.append(point)
                column = 0
            else:
                result.append(point)
                column += 1
        return self._ch_make(result)

    # ---- shared symbolic string/bytes algorithms -------------------------
    # These work on the underlying codepoint/byte sequence, so a symbolic
    # receiver stays symbolic (no realization).  str and bytes differ only in
    # element domain and result type; subclasses supply the hooks below.
    @property
    def _ch_codepoints(self):
        raise NotImplementedError

    def _ch_make(self, codepoints):
        """Build an instance of the receiver's own type from a codepoint seq."""
        raise NotImplementedError

    def _ch_operand_points(self, operand):
        """Validate a needle/separator operand; return its codepoint seq."""
        raise NotImplementedError

    def _ch_is_space(self, point):
        """Whether ``point`` is whitespace for split()'s default separator."""
        raise NotImplementedError

    def _ch_is_line_break(self, point):
        """Whether ``point`` ends a line for splitlines()."""
        raise NotImplementedError

    def _ch_search_operand_points(self, operand):
        """Like ``_ch_operand_points`` but for the find/index/count family, which
        accepts a superset of operands (bytes/bytearray also take a single int
        byte value).  Defaults to the strict form."""
        return self._ch_operand_points(operand)

    def _ch_fill_point(self, fillchar):
        if fillchar is _MISSING:
            return 32  # space
        fillpoints = self._ch_operand_points(fillchar)
        if len(fillpoints) != 1:
            raise TypeError
        return fillpoints[0]

    def _ch_margin(self, width):
        """The (concrete) number of fill points needed to reach ``width``."""
        if not isinstance(width, Integral):
            raise TypeError
        return _real_int(max(0, width - len(self)))

    def _ch_pad(self, left, right, fillpoint):
        return (
            self._ch_make([fillpoint] * left)
            + self
            + self._ch_make([fillpoint] * right)
        )

    def _ch_select_first(self, conditions, values, default):
        """Return the value paired with the first true condition, or ``default``."""
        for condition, value in zip(conditions, values):
            if condition:
                return value
        return default

    def _find(self, sub, start=None, end=None, from_right=False):
        # Search the codepoint sequence directly (not via partition, which is
        # strict about operand type): find/index accept an int byte value that
        # partition rejects.
        subpoints = self._ch_search_operand_points(sub)
        mylen = len(self)
        to_end = end is None
        if start is None:
            start = 0
        elif start < 0:
            start += mylen
            if start < 0:  # CPython clamps a still-negative start to 0
                start = 0
        if end is None:
            end = mylen
        elif end < 0:
            end += mylen
            if end < 0:  # CPython clamps a still-negative end to 0
                end = 0
        matchable = self if start == 0 and to_end else self[start:end]
        if len(subpoints) == 0:
            # CPython oddity: the empty string is findable when over-slicing off
            # the left side but not the right ('' .find('', 3, 4) == -1).
            if len(matchable) == 0 and start > min(mylen, max(end, 0)):
                return -1
            return max(min(end, mylen), 0) if from_right else max(start, 0)
        points = matchable._ch_codepoints
        span = len(matchable) - len(subpoints)
        positions = range(span, -1, -1) if from_right else range(0, span + 1)
        if to_end:
            # Stopping at the first match avoids fixing a symbolic string's length.
            for i in positions:
                if _matches_at(points, i, subpoints):
                    return start + i
            return -1
        return self._ch_select_first(
            [_matches_at(points, i, subpoints) for i in positions],
            [start + i for i in positions],
            -1,
        )

    def find(self, sub, start=None, end=None):
        return self._find(sub, start, end, from_right=False)

    def format(self, *args, **kwds):
        return self.data.format(*args, **kwds)

    def format_map(self, mapping):
        return self.data.format_map(mapping)

    def index(self, sub, start=None, end=None):
        idx = self.find(sub, start, end)
        if idx == -1:
            raise ValueError
        return idx

    def isalpha(self):
        return self.data.isalpha()

    def isalnum(self):
        return self.data.isalnum()

    def isascii(self):
        return self.data.isascii()

    def isdecimal(self):
        return self.data.isdecimal()

    def isdigit(self):
        return self.data.isdigit()

    def isidentifier(self):
        return self.data.isidentifier()

    def islower(self):
        return self.data.islower()

    def isnumeric(self):
        return self.data.isnumeric()

    def isprintable(self):
        return self.data.isprintable()

    def isspace(self):
        return self.data.isspace()

    def istitle(self):
        return self.data.istitle()

    def isupper(self):
        return self.data.isupper()

    def join(self, seq):
        return self.data.join(seq)

    def ljust(self, width, fillchar=_MISSING):
        fillpoint = self._ch_fill_point(fillchar)
        return self._ch_pad(0, self._ch_margin(width), fillpoint)

    def lower(self):
        return self.data.lower()

    def lstrip(self, chars=None):
        return self.data.lstrip(_real_string(chars))

    maketrans = str.maketrans

    def partition(self, sep):
        seppoints = self._ch_operand_points(sep)
        if len(seppoints) == 0:
            raise ValueError
        mypoints = self._ch_codepoints
        seplen = len(seppoints)
        for start in range(1 + len(mypoints) - seplen):
            if _matches_at(mypoints, start, seppoints):
                return (
                    self._ch_make(mypoints[:start]),
                    self._ch_make(seppoints),
                    self._ch_make(mypoints[start + seplen :]),
                )
        return (self, self._ch_make([]), self._ch_make([]))

    def replace(self, old, new, count=-1):
        oldpoints = self._ch_operand_points(old)
        self._ch_operand_points(new)  # validate the replacement's type
        if count == 0:
            return self
        if len(self) == 0:
            if len(oldpoints) == 0:
                return self._ch_make(self._ch_operand_points(new))
            return self
        if len(oldpoints) == 0:
            return new + self[:1] + self[1:].replace(old, new, count - 1)
        prefix, match, suffix = self.partition(old)
        if len(match) == 0:
            return self
        return prefix + new + suffix.replace(old, new, count - 1)

    def rfind(self, sub, start=None, end=None):
        return self._find(sub, start, end, from_right=True)

    def rindex(self, sub, start=None, end=None):
        idx = self.rfind(sub, start, end)
        if idx == -1:
            raise ValueError
        return idx

    def rjust(self, width, fillchar=_MISSING):
        fillpoint = self._ch_fill_point(fillchar)
        return self._ch_pad(self._ch_margin(width), 0, fillpoint)

    def rpartition(self, sep):
        seppoints = self._ch_operand_points(sep)
        if len(seppoints) == 0:
            raise ValueError
        mypoints = self._ch_codepoints
        seplen = len(seppoints)
        for start in range(len(mypoints) - seplen, -1, -1):
            if _matches_at(mypoints, start, seppoints):
                return (
                    self._ch_make(mypoints[:start]),
                    self._ch_make(seppoints),
                    self._ch_make(mypoints[start + seplen :]),
                )
        return (self._ch_make([]), self._ch_make([]), self)

    def rsplit(self, sep=None, maxsplit=-1):
        if not isinstance(maxsplit, Integral):
            raise TypeError
        maxsplit = _real_int(maxsplit)
        if sep is None:
            return self._rsplit_whitespace_default(maxsplit)
        seplen = len(self._ch_operand_points(sep))
        if seplen == 0:
            raise ValueError("empty separator")
        if maxsplit == 0:
            return [self[:]]
        last_occurence = self.rfind(sep)
        if last_occurence == -1:
            return [self[:]]
        new_maxsplit = -1 if maxsplit < 0 else maxsplit - 1
        ret = self[:last_occurence].rsplit(sep, new_maxsplit)
        ret.append(self[last_occurence + seplen :])
        return ret

    def _rsplit_whitespace_default(self, maxsplit: int):
        parts: List["AbcString"] = []
        rest = self.rstrip()
        while len(rest) > 0:
            if len(parts) == maxsplit:
                parts.append(rest)
                break
            points = rest._ch_codepoints
            idx = len(rest) - 1
            while idx >= 0 and not self._ch_is_space(points[idx]):
                idx -= 1
            parts.append(rest[idx + 1 :])
            rest = rest[: max(idx, 0)].rstrip()
        parts.reverse()
        return parts

    def rstrip(self, chars=None):
        return self.data.rstrip(_real_string(chars))

    def split(self, sep=None, maxsplit=-1):
        if not isinstance(maxsplit, Integral):
            raise TypeError
        if sep is None:
            return self._split_whitespace_default(maxsplit)
        seplen = len(self._ch_operand_points(sep))
        if seplen == 0:
            raise ValueError("empty separator")
        if maxsplit == 0:
            return [self[:]]
        first_occurence = self.find(sep)
        if first_occurence == -1:
            return [self[:]]
        new_maxsplit = -1 if maxsplit < 0 else maxsplit - 1
        ret = [self[:first_occurence]]
        ret.extend(self[first_occurence + seplen :].split(sep, new_maxsplit))
        return ret

    def _split_whitespace_default(self, maxsplit: int):
        parts: List["AbcString"] = []
        rest = self.lstrip()
        while len(rest) > 0:
            if len(parts) == maxsplit:
                parts.append(rest)
                break
            points = rest._ch_codepoints
            restlen = len(rest)
            idx = 0
            while idx < restlen and not self._ch_is_space(points[idx]):
                idx += 1
            parts.append(rest[:idx])
            rest = rest[idx:].lstrip()
        return parts

    def splitlines(self, keepends=False):
        if version_info < (3, 12) and not isinstance(keepends, int):
            raise TypeError
        points = self._ch_codepoints
        mylen = len(points)
        for idx, point in enumerate(points):
            if not self._ch_is_line_break(point):
                continue
            end = idx + 1
            if point == 13 and end < mylen and points[end] == 10:  # \r\n
                end += 1
            token = self[:end] if keepends else self[:idx]
            return [token] + self[end:].splitlines(keepends)
        return [self[:]] if mylen > 0 else []

    def startswith(self, prefix, start=None, end=None):
        if isinstance(prefix, tuple):
            return any(self.startswith(p, start, end) for p in prefix)
        prefixpoints = self._ch_operand_points(prefix)
        if start is None and end is None:
            matchable = self
        else:
            # The empty string is findable off the left side but not the right.
            if _unfindable_range(start, end, len(self)):
                return False
            matchable = self[start:end]
        plen = len(prefixpoints)
        if plen > len(matchable):
            return False
        head = matchable._ch_codepoints[:plen]
        return all(a == b for a, b in zip(head, prefixpoints))

    def strip(self, chars=None):
        return self.data.strip(_real_string(chars))

    def swapcase(self):
        return self.data.swapcase()

    def title(self):
        return self.data.title()

    def translate(self, table: Mapping[int, Union[int, str, None]]) -> str:
        return self.data.translate(table)

    def upper(self):
        return self.data.upper()

    def zfill(self, width):
        zeros = self._ch_make([48] * self._ch_margin(width))
        points = self._ch_codepoints
        if len(points) > 0 and any([points[0] == 43, points[0] == 45]):  # + or -
            return self[:1] + zeros + self[1:]
        return zeros + self

    def removeprefix(self, prefix: str) -> "AbcString":
        if self.startswith(prefix):
            return self[len(prefix) :]
        return self

    def removesuffix(self, suffix: str) -> "AbcString":
        if self.endswith(suffix):
            suffixlen = len(suffix)
            if suffixlen == 0:
                return self
            return self[:-suffixlen]
        return self


_T = TypeVar("_T")


@assert_tracing(True)
def split_parts_lazy(
    patt: re.Pattern, string: Union[str, bytes], maxsplit: int
) -> List:
    """Like ``re.split(patt, string, maxsplit)`` without capturing groups or
    zero-width delimiter semantics (those use :func:`_ORIGINAL_PATTERN_SPLIT`).

    ``maxsplit`` follows :func:`re.split` / :meth:`re.Pattern.split`, not
    :meth:`str.split`: ``0`` means unlimited splits; any negative value means
    no splits (the whole string is one segment).
    """
    concrete_ms = realize(maxsplit)
    n = realize(len(string))
    if not isinstance(concrete_ms, int):
        raise TypeError
    parts: List = []
    pos = 0
    splits = 0
    unlimited = concrete_ms == 0
    empty_tail: Union[str, bytes] = (
        b"" if isinstance(string, (bytes, bytearray)) else ""
    )
    while True:
        if not unlimited and splits >= concrete_ms:
            parts.append(string[pos:])
            break
        m = patt.search(string, pos)
        if m is None:
            parts.append(string[pos:])
            break
        if realize(m.start()) == realize(m.end()):
            with NoTracing():
                return patt.split(realize(string), concrete_ms)
        parts.append(string[pos : m.start()])
        pos = m.end()
        splits += 1
        if pos == n:
            parts.append(empty_tail)
            break
    return parts


def select_first(
    conditions: Sequence[Union[bool, SymbolicBool]],
    values: Sequence[Union[int, SymbolicInt]],
    default: int,
) -> Union[int, SymbolicInt]:
    """
    Return the value paired with the first true condition, or ``default``.

    Symbolic conditions yield a symbolic result rather than a branch.
    """
    with NoTracing():
        result: Union[int, SymbolicInt] = default
        for condition, value in zip(reversed(conditions), reversed(values)):
            if isinstance(condition, SymbolicBool):
                result = SymbolicInt(
                    smt.ite(
                        condition.var,
                        force_to_smt_sort(value, SymbolicInt),
                        force_to_smt_sort(result, SymbolicInt),
                    )
                )
            elif condition:
                result = value
        return result


def _join(self: _T, itr: Sequence, self_type: Type[_T], item_type: Type) -> _T:
    # An slow implementation of join for str/bytes, but describable in terms of
    # concatenation, which we can do symbolically.
    # Realizes the length of the argument but not the contents.
    if not isinstance(self, self_type):
        raise TypeError
    result = self_type()
    for idx, item in enumerate(itr):
        if not isinstance(item, item_type):
            raise TypeError
        if idx > 0:
            result = result + self  # type: ignore
        result = result + item
    return result


_NATIVELY_FORMATTED_TYPES = (
    str,
    bytes,
    bytearray,
    int,
    float,
    complex,
    bool,
    type(None),
)


class _RealizingFormatArg:
    """Presents a value to native `str` formatting, with realized string results."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __repr__(self) -> str:
        return realize(repr(self.value))

    def __str__(self) -> str:
        return realize(str(self.value))

    def __index__(self) -> int:
        return ops.index(self.value)  # type: ignore

    def __int__(self) -> int:
        return int(self.value)  # type: ignore

    def __float__(self) -> float:
        return float(self.value)  # type: ignore


def _realizing_format_arg(value: object) -> object:
    if type(value) in _NATIVELY_FORMATTED_TYPES or hasattr(value, "__getitem__"):
        return value
    value_type = type(value)
    if value_type.__repr__ is object.__repr__ and value_type.__str__ is object.__str__:
        # Such an object cannot produce a symbolic str, so keep native errors.
        return value
    return _RealizingFormatArg(value)


def _make_percent_format(typ: type) -> Callable:
    """Make a ``typ.__mod__`` patch that realizes the formatting arguments."""

    def percent_format(self, other):
        # Almost nobody uses percent formatting anymore, so it's
        # probably OK to realize here.
        # TODO: However, collections.namedtuple still uses percent formatting to
        # do reprs, so we should consider handling the special case when there
        # are only "%r" substitutions.
        if not isinstance(self, typ):
            raise TypeError(
                f"descriptor '__mod__' requires a '{typ.__name__}' object but "
                f"received a '{name_of_type(type(self))}'"
            )
        other = deep_realize(other)
        if typ is str:
            if isinstance(other, tuple):
                other = tuple(map(_realizing_format_arg, other))
            else:
                other = _realizing_format_arg(other)
        return self.__mod__(other)

    return percent_format
