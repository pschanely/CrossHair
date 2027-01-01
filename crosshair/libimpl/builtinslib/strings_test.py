import sys
from typing import Dict, List, Tuple

import pytest

from crosshair.core import deep_realize, proxy_for_type, realize, standalone_statespace
from crosshair.libimpl.builtinslib import SymbolicInt
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, EXEC_ERR, POST_FAIL
from crosshair.test_util import check_exec_err, check_states
from crosshair.tracers import NoTracing, ResumedTracing


def test_str___bool__() -> None:
    def f(a: str) -> str:
        """post: a"""
        return a

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str___mul___method() -> None:
    def f(a: str) -> str:
        """
        Can this string-trippling-function produce a 6-character string?

        post: len(_) != 6
        """
        return 3 * a

    check_states(f, POST_FAIL)


def test_str___mul___ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        assert not space.is_possible(len(a * 3 + 2 * a) != 10)


def test_str___mul___by_symbolic_fail() -> None:
    def f(i: int) -> str:
        """post: len(_) != 6"""
        return "a\x00b" * i

    check_states(f, POST_FAIL)


def test_str___mul___full_symbolic_multiply_unknown() -> None:
    def f(s: str, i: int) -> str:
        """
        pre: s and i > 0
        post: _[0] == s[0]
        """
        return s * i

    check_states(f, CANNOT_CONFIRM)


def test_str___add___prefixing_fail() -> None:
    def f(a: str, indent: bool) -> str:
        """post: len(_) == len(a) + indent"""
        return ("  " if indent else "") + a

    check_states(f, POST_FAIL)


def test_str___add___prefixing_ok() -> None:
    def f(a: str, indent: bool) -> str:
        """post: len(_) == len(a) + (2 if indent else 0)"""
        return ("  " if indent else "") + a

    check_states(f, CONFIRMED)


@pytest.mark.demo
def test_str___contains___method() -> None:
    def f(a: str) -> str:
        """
        What 3 characters can we append to "purple" so that the result contains "please"?

        pre: len(a) == 3
        post: "please" not in _
        """
        return "purple" + a

    check_states(f, POST_FAIL)


def test_str_slice_equals_literal_forks_once(space) -> None:
    with NoTracing():
        string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(len(string) >= 5)
        head = string[0:5]
        nodes_before = len(space.choices_made)
        is_false = head == "false"
        assert len(space.choices_made) == nodes_before
        assert space.is_possible(is_false)
        assert space.is_possible(not is_false)
        assert head != "no"


def test_str_find_does_not_realize_string_length() -> None:
    def f(a: str) -> str:
        """post: len(_) != 100"""
        a.find("abc")
        return a

    check_states(f, POST_FAIL)


def test_str_find_with_limits_ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert not space.is_possible(a.find("abc", 1, 3) != -1)


@pytest.mark.parametrize("method", ["find", "rfind", "count"])
def test_str_search_with_end_stays_symbolic(space, method) -> None:
    string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(len(string) >= 4)
        result = getattr(string, method)("\n", 0, 4)
        results = [r for r in (-1, 0, 1, 2, 3) if space.is_possible(result == r)]
        if method == "count":
            assert results == [0, 1, 2, 3]
        else:
            assert results == [-1, 0, 1, 2, 3]


def test_str_find_with_negative_limits_fail(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert space.is_possible(a.find("ab", -2, 3) != -1)


def test_str_ljust_fail() -> None:
    def f(s: str) -> str:
        """post: len(_) == len(s)"""
        return s.ljust(3, " ")

    check_states(f, POST_FAIL)


def test_str_rfind_with_limits_ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert not space.is_possible(a.rfind("abc", 1, 3) != -1)


def test_str_rfind_with_negative_limits_fail(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert space.is_possible(a.rfind("ab", -2, 3) != -1)


def test_str_rindex_fail() -> None:
    def f(a: str) -> int:
        """post: _ != 2"""
        try:
            return a.rindex("abc")
        except ValueError:
            return 0

    check_states(f, POST_FAIL)


def test_str_rindex_err() -> None:
    def f(a: str) -> int:
        """post: True"""
        return a.rindex("abc", 1, 3)

    check_states(f, EXEC_ERR)


def test_str_rjust_fail() -> None:
    def f(s: str) -> str:
        """post: len(_) == len(s)"""
        return s.rjust(3, "x")

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str_replace_method() -> None:
    def f(a: str) -> str:
        """
        Can this function return a changed string?

        post: _ == a
        """
        return a.replace("abc", "x", 1)

    check_states(f, POST_FAIL)


def test_str_startswith(space) -> None:
    symbolic_char = proxy_for_type(str, "x")
    symbolic_empty = proxy_for_type(str, "y")
    with ResumedTracing():
        space.add(len(symbolic_char) == 1)
        space.add(len(symbolic_empty) == 0)
        assert symbolic_char.startswith(symbolic_empty)
        assert symbolic_char.startswith(symbolic_char)
        assert symbolic_char.startswith(("foo", symbolic_empty))
        assert not symbolic_char.startswith(("foo", "bar"))
        assert symbolic_char.startswith(("", "bar"))
        assert symbolic_char.startswith("")
        assert symbolic_char.startswith(symbolic_empty, 1)
        assert symbolic_char.startswith(symbolic_empty, 1, 1)
        assert str.startswith(symbolic_char, symbolic_empty)
        assert "foo".startswith(symbolic_empty)
        assert not "".startswith(symbolic_char)

        # Yes, the empty string is findable off the left side but not the right
        assert "x".startswith("", -10, -9)
        assert symbolic_char.startswith(symbolic_empty, -10, -9)
        assert not "x".startswith("", 9, 10)
        assert not symbolic_char.startswith(symbolic_empty, 9, 10)


@pytest.mark.demo
def test_str_index_method() -> None:
    def f(a: str) -> int:
        """
        Can we find "abc" at position 2?

        raises: ValueError
        post: _ != 2
        """
        return a.rindex("abc")

    check_states(f, POST_FAIL)


def test_str_index_err() -> None:
    def f(s1: str, s2: str) -> int:
        """
        pre: s1 == 'aba'
        pre: 'ab' in s2
        post: True
        """
        return s1.index(s2)

    # index() raises ValueError when a match isn't found:
    actual, expected = check_exec_err(f, "ValueError")
    assert actual == expected


def test_str_negative_index_slicing() -> None:
    def f(s: str) -> Tuple[str, str]:
        """post: sum(map(len, _)) == len(s) - 1"""
        idx = s.find(":")
        return (s[:idx], s[idx + 1 :])

    check_states(f, POST_FAIL)  # (fails when idx == -1)


def test_str_starts_and_ends_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "aba")
        assert s.startswith("ab")
        assert s.endswith("ba")


@pytest.mark.demo
def test_str_count_method() -> None:
    def f(s: str) -> int:
        """
        Can this function find two "a" characters?

        post: _ != 2
        """
        return s.count("a")

    check_states(f, POST_FAIL)


def test_str_count_empty_substring_start_bounds(space) -> None:
    s = proxy_for_type(str, "s")
    start = proxy_for_type(int, "start")
    with ResumedTracing():
        space.add(len(s) == 3)
        space.add(start == 4)
        assert s.count("", start) == 0
        assert s.count("", 3) == 1


@pytest.mark.demo
def test_str_split_method() -> None:
    def f(s: str) -> list:
        """
        Does any string comma-split into "a" and "b"?

        post: _ != ['a', 'b']
        """
        return s.split(",")

    check_states(f, POST_FAIL)


def test_str_rsplit_fail() -> None:
    def f(s: str) -> list:
        """post: __return__ != ['a', 'b']"""
        return s.rsplit(":", 1)

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "text,method",
    [("Ab", "swapcase"), ("\u01f2", "swapcase"), ("A\u01f2", "title"), ("aA", "title")],
)
def test_str_case_conversion_matches_native(space, text, method) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == text)
        converted = getattr(s, method)()
        assert not space.is_possible(converted != getattr(text, method)())


def test_str_partition_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 3)
        assert len(s.partition(":")) == 3


@pytest.mark.smoke
@pytest.mark.demo
def test_str_partition_method() -> None:
    def f(s: str) -> tuple:
        """
        Does any input to this partitioning yield ("a", "bc", "d")?

        post: _ != ("a", "bc", "d")
        """
        return s.partition("bc")

    check_states(f, POST_FAIL)


def test_str_rpartition_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 2)
        assert len(s.rpartition(":")) == 3


def test_str_rpartition_fail() -> None:
    def f(s: str) -> tuple:
        """
        pre: len(s) == 4
        post: _ != ("abb", "b", "")
        """
        return s.rpartition("b")

    check_states(f, POST_FAIL)


def test_str___ge___fail() -> None:
    def f(s1: str, s2: str) -> bool:
        """post: _"""
        return s1 >= s2

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str___le___method() -> None:
    def f(a: str, b: str) -> bool:
        """
        Can a be greater than b, even though its first charater is not?

        pre: a[0] <= b[0]
        post: _
        """
        return a <= b

    check_states(f, POST_FAIL)


def test_str_realized_compare() -> None:
    def f(a: str, b: str) -> bool:
        """
        post: implies(_, a == b)
        """
        return realize(a) == b

    check_states(f, CANNOT_CONFIRM)


def test_str_int_comparison(space) -> None:
    a = proxy_for_type(int, "a")
    b = proxy_for_type(str, "b")
    with ResumedTracing():
        assert a != b
        assert b != a
        assert not (a == b)
        assert not (b == a)


def test_str_formatting_wrong_key() -> None:
    def f(o: object) -> str:
        """post: True"""
        return "object of type {typ} with repr {zzzzz}".format(  # type: ignore
            typ=type(o), rep=repr(o)
        )

    check_states(f, EXEC_ERR)


def test_str_format_symbolic_format() -> None:
    def f(fmt: str) -> str:
        """
        pre: '{}' in fmt
        post: True
        """
        return fmt.format(ver=sys.version, platform=sys.platform)

    check_states(f, EXEC_ERR)


def test_str_format_percent_unknown() -> None:
    def f(fmt: str) -> str:
        """
        pre: '%' not in fmt
        post: True
        """
        return fmt % ()

    check_states(f, CANNOT_CONFIRM)


def test_sys_intern_symbolic_str(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        assert sys.intern(s) is s


def test_sys_intern_concrete_str(space):
    s = "".join(["not", "_yet_interned"])
    with ResumedTracing():
        assert sys.intern(s) is sys.intern("not_yet_interned")


@pytest.mark.demo
def test_str_join_method() -> None:
    def f(items: List[str]) -> str:
        """
        Any inputs that produce a 5-character string?

        pre: len(items) == 2
        post: len(_) != 5
        """
        return "and".join(items)

    check_states(f, POST_FAIL)


def test_str_upper_fail() -> None:
    def f(s: str) -> str:
        """
        Does any character uppercase to "F"?

        pre: len(s) == 1
        pre: s != "F"
        post: __return__ != "F"
        """
        return s.upper()

    # TODO: make this use case more efficient.
    options = AnalysisOptionSet(per_path_timeout=20.0)
    check_states(f, POST_FAIL, options)


@pytest.mark.demo
def test_str_zfill_method() -> None:
    def f(s: str) -> str:
        """
        Can zero-filling a two-character string produce "0ab"?

        pre: len(s) == 2
        post: _ != "0ab"
        """
        return s.zfill(3)

    check_states(f, POST_FAIL)


@pytest.mark.demo("yellow")
def test_str_format_method() -> None:
    def f(s: str) -> str:
        """
        Does any substitution produce the string "abcdef"?

        NOTE: CrossHair will not be effective with a symbolic template string;
        e.g. trying to solve s.format("cd") is much more difficult.

        post: _ != "abcdef"
        """
        return "ab{}ef".format(s)

    check_states(f, POST_FAIL)


def test_str_constructor() -> None:
    with standalone_statespace as space:
        with NoTracing():
            x = LazyIntSymbolicStr("x")
        assert str(x) is x


def test_str_constructor_decodes(space) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        space.add(b == b"\xe9")
        assert str(b, "latin-1") == "é"
        assert str(b, encoding="latin-1") == "é"
        assert str(b"a", encoding="utf-8", errors="strict") == "a"
        assert str(object=3) == "3"


def test_str_str() -> None:
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr("x")
        strx = x.__str__()
        with NoTracing():
            assert isinstance(strx, str)


def test_str_center():
    with standalone_statespace as space:
        with NoTracing():
            string = LazyIntSymbolicStr("string")
            fillch = LazyIntSymbolicStr("fillch")
            sz = SymbolicInt("sz")
            sz6 = SymbolicInt("sz6")
        space.add(string.__len__() == 3)
        space.add(fillch.__len__() == 1)
        space.add(sz > 5)
        space.add(sz6 == 6)
        assert "boo".center(sz6) == " boo  "
        symbolic_centered = "boo".center(sz, fillch)
        starts_with_nonfill = ord(symbolic_centered[0]) != ord(fillch)
        assert not space.is_possible(starts_with_nonfill)


def test_str_map_chars() -> None:
    with standalone_statespace:
        with NoTracing():
            string = LazyIntSymbolicStr(list(map(ord, "ab")))
        codepoints = list(map(ord, string))


@pytest.mark.demo
def test_str___add___method() -> None:
    def f(s: str) -> str:
        """
        Can any input make this function return "Hello World"?

        post: _ != "Hello World"
        """
        return s + "World"

    check_states(f, POST_FAIL)


def test_str_bool():
    with standalone_statespace as space, NoTracing():
        a = LazyIntSymbolicStr("a")
        with ResumedTracing():
            space.add(a.__len__() > 0)
            assert bool(a)
            # Can we retain our symbolic state after forcing a positive truthiness?:
            assert space.is_possible(a == "this")
            assert space.is_possible(a == "that")


def test_str_eq():
    with standalone_statespace, NoTracing():
        assert LazyIntSymbolicStr([]) == ""


def test_str_getitem():
    with standalone_statespace, NoTracing():
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[0] == "a"
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[-1] == "c"
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[-5:2] == "ab"


def test_str_filter():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "  ")))
        with ResumedTracing():
            ret = list(filter(str.isspace, [string]))
        assert ret == [string]


def test_str_rstrip_of_a_long_trailing_run(space):
    raw = "x" + " " * (sys.getrecursionlimit() * 2)
    string = LazyIntSymbolicStr([ord(ch) for ch in raw])
    with ResumedTracing():
        stripped = string.rstrip()
    assert realize(stripped) == "x"


def test_str_filter_with_none():
    with standalone_statespace as space, NoTracing():
        string = LazyIntSymbolicStr([ord("a")])
        truthyint = proxy_for_type(int, "truthyint")
        falseyint = proxy_for_type(int, "falseyint")
        with ResumedTracing():
            space.add(truthyint == 10)
            space.add(falseyint == 0)
            ret = deep_realize(list(filter(None, [falseyint, 42, 0, truthyint])))
        assert ret == [42, 10]


def test_str_find() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "aabc")))
        assert string.find("ab") == 1


def test_str_find_symbolic() -> None:
    def f(s: str) -> int:
        """
        pre: len(s) == 3
        post: _ == -1
        """
        return "haystack".find(s)

    check_states(f, POST_FAIL)


def test_str_find_notfound() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr([])
        assert string.find("abc", 1, 3) == -1


def test_str_format_basic():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(s == "z")
        assert space.is_possible(ord("a{0}c".format(s)[1]) == ord("b"))


def test_str_format_map():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(s == "z")
        assert space.is_possible(ord("a{foo}c".format_map({"foo": s})[1]) == ord("b"))


def test_str_format_self_keyword():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(ord("a{self}c".format(self=s)[1]) == ord("b"))


def test_str_rfind() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "ababb")))
        assert string.rfind("ab") == 2


def test_str_rfind_notfound() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "ababb")))
        assert string.rfind("ba", 3) == -1


def test_str_split_limits():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "a:b:c")))
        parts = realize(string.split(":", 1))
        assert parts == ["a", "b:c"]
        parts = realize(string.split(":"))
        assert parts == ["a", "b", "c"]


def test_str_split_no_sep_preserves_symbolics(space):
    string = LazyIntSymbolicStr(list(map(ord, "a b")))
    with ResumedTracing():
        parts = string.split()
        a, b = parts
    assert isinstance(a, LazyIntSymbolicStr)
    assert isinstance(b, LazyIntSymbolicStr)
    assert realize(a) == "a"
    assert realize(b) == "b"


@pytest.mark.parametrize("mx", (-1, 0, 1, 2))
def test_str_split_no_sep_matches_python(mx, space):
    string = "a b c"
    sym = LazyIntSymbolicStr(list(map(ord, string)))
    with ResumedTracing():
        assert realize(sym.split(maxsplit=mx)) == string.split(maxsplit=mx)


@pytest.mark.parametrize("mx", (-1, 0, 1, 2, 3))
def test_str_rsplit_no_sep_matches_python(mx, space):
    s = "a b c d"
    sym = LazyIntSymbolicStr(list(map(ord, s)))
    with ResumedTracing():
        assert sym.rsplit(maxsplit=mx) == s.rsplit(maxsplit=mx)


@pytest.mark.parametrize("string", ("¡\t", "  a  ", "\t¡", "a  ", "a b"))
def test_str_split_no_sep_maxsplit_zero_vs_python(string, space):
    # maxsplit==0: CPython uses lstrip only (split) / rstrip only (rsplit), not full strip.
    expected_split = string.split(maxsplit=0)
    expected_rsplit = string.rsplit(maxsplit=0)
    sym = LazyIntSymbolicStr(list(map(ord, string)))
    with ResumedTracing():
        assert realize(sym.split(maxsplit=0)) == expected_split
        assert realize(sym.rsplit(maxsplit=0)) == expected_rsplit


def test_str_rsplit():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "a:b:c")))
        parts = realize(string.rsplit(":", 1))
        assert parts == ["a:b", "c"]


@pytest.mark.parametrize(
    "unit,method,args",
    [
        ("ab", "replace", ("a", "xy")),
        ("ab", "replace", ("", "-")),
        ("ab", "split", ("a",)),
        ("ab", "rsplit", ("a",)),
        ("a\n", "splitlines", ()),
        (b"ab", "replace", (b"a", b"xy")),
        (b"ab", "split", (b"a",)),
    ],
)
def test_many_matches(unit, method, args, space):
    concrete = unit * 1500
    symbolic = proxy_for_type(type(unit), "symbolic")
    with ResumedTracing():
        space.add(symbolic == unit[-1:])
        result = getattr(concrete[:-1] + symbolic, method)(*args)
    assert deep_realize(result) == getattr(concrete, method)(*args)


def test_bytes_replace_keeps_replacement_length_symbolic():
    def f(new: bytes) -> bytes:
        """post: len(_) == 2 + len(new)"""
        return b"a-b".replace(b"-", new)

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("self_type,new_type", [(bytearray, bytes), (bytes, bytearray)])
def test_bytes_replace_empty_keeps_receiver_type(space, self_type, new_type):
    new = proxy_for_type(new_type, "new")
    with ResumedTracing():
        space.add(new == b"a")
        result = deep_realize(self_type(b"").replace(b"", new))
    assert type(result) is self_type
    assert result == b"a"


def test_str_split_symbolic_separator(space):
    sep = proxy_for_type(str, "sep")
    mx = proxy_for_type(int, "mx")
    with ResumedTracing():
        space.add(sep == "::")
        space.add(mx == 1)
        assert deep_realize("a::b".split(sep)) == ["a", "b"]
        assert deep_realize("a::b::c".split(sep, mx)) == ["a", "b::c"]
        assert deep_realize("a::b::c".rsplit(sep, 1)) == ["a::b", "c"]
        assert deep_realize("a::b::c".rsplit(sep, mx)) == ["a::b", "c"]


def test_str_split_symbolic_separator_finds_counterexample():
    def f(s: str) -> bool:
        """
        pre: len(s) == 2
        post: _
        """
        return "a::b".split(s) != ["a", "b"]

    check_states(f, POST_FAIL)


def test_map_str_split(space):
    xs = [
        LazyIntSymbolicStr(list(map(ord, "a b"))),
        LazyIntSymbolicStr(list(map(ord, "c"))),
    ]
    with ResumedTracing():
        assert deep_realize(list(map(str.split, xs))) == [["a", "b"], ["c"]]


def test_str_endswith_tuple_with_symbolic(space):
    good = proxy_for_type(str, "good")
    bad = proxy_for_type(str, "bad")
    with ResumedTracing():
        space.add(good == "bc")
        space.add(bad == "zz")
        assert "abc".endswith(("x", good)) is True
        assert "abc".endswith(("x", bad)) is False
        assert "abc".endswith(suffix=("x", good)) is True


def test_str_contains():
    with standalone_statespace:
        with NoTracing():
            small = LazyIntSymbolicStr([ord("b"), ord("c")])
            big = LazyIntSymbolicStr([ord("a"), ord("b"), ord("c"), ord("d")])
        assert small in big
        assert big not in small
        assert small in "bc"
        assert small not in "b"
        assert "c" in small
        assert "cd" not in small


def test_str_contains_symbolic_slice_in_concrete(space):
    s = proxy_for_type(str, "s")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(s == "abc")
        space.add(i == 1)
        assert s[i:] in "xbc"
        assert s[i:] not in "xyz"


def test_str_deep_realize():
    with standalone_statespace, NoTracing():
        a = LazyIntSymbolicStr("a")
        tupl = (a, (a,))
        realized = deep_realize(tupl)
    assert list(map(type, realized)) == [str, tuple]
    assert list(map(type, realized[1])) == [str]
    assert realized[0] is realized[1][0]


def test_str_strip():
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr(list(map(ord, "  A b\n")))
        assert x.strip() == "A b"


def test_str_lower():
    chr_Idot = "\u0130"  # Capital I with dot above
    # (it's the only unicde char that lower()s to 2 characters)
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr(list(map(ord, "Ab" + chr_Idot)))
        assert x.lower() == "abi\u0307"


def test_str_title():
    chr_lj = "\u01c9"  # "lj"
    chr_Lj = "\u01c8"  # "Lj" (different from "LJ", "\u01c7")
    with standalone_statespace:
        with NoTracing():
            lj = LazyIntSymbolicStr(list(map(ord, chr_lj)))
            lja_b = LazyIntSymbolicStr(list(map(ord, chr_lj + "a_b")))
        assert lja_b.title() == chr_Lj + "a_B"


@pytest.mark.parametrize("method_name", ["capitalize", "lower", "swapcase", "title"])
@pytest.mark.parametrize(
    "concrete",
    [
        "\u03a3",
        "\u03a3\u03a3",
        "A\u03a3",
        "a\u03a3 b",
        "A\u03a3b",
        "1\u03a3",
        "\ua7c9\u03a3",  # cased letter added in Unicode 14
        "A'\u0301\u03a3",  # case-ignorable punctuation and combining mark
        "A\u03a3.b",
        "A\u03a3.\u0301",
        "\u02b0\u03a3",  # cased, but also case-ignorable
    ],
)
def test_str_final_sigma(method_name, concrete):
    with standalone_statespace:
        with NoTracing():
            symbolic = LazyIntSymbolicStr(list(map(ord, concrete)))
        expected = getattr(concrete, method_name)()
        assert getattr(symbolic, method_name)() == expected


@pytest.mark.parametrize(
    "method_name",
    [
        "capitalize",
        "casefold",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        "lower",
        "splitlines",
        "swapcase",
        "title",
        "upper",
    ],
)
def test_str_unicode_method_does_not_realize(space, method_name):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s) >= ord("a"))
        space.add(ord(s) <= ord("z"))
        getattr(s, method_name)()
        assert space.is_possible(s == "a")
        assert space.is_possible(s == "b")


def test_str_translate_on_concrete_map(space):
    # Simple regression test for a previous crash in smt_fanout
    tmap = {ord("a"): ord("z")}
    thestring = proxy_for_type(str, "thestring")
    with ResumedTracing():
        space.add(len(thestring) > 0)
        thestring.translate(tmap)


@pytest.mark.parametrize("on_symbolic_str", [False, True])
def test_str_maketrans_accepts_symbolic_dict(space, on_symbolic_str):
    table = proxy_for_type(Dict[int, str], "table")
    receiver = proxy_for_type(str, "receiver") if on_symbolic_str else ""
    with ResumedTracing():
        result = receiver.maketrans(table)
    assert type(result) is dict
    assert result == deep_realize(table)


def test_str_maketrans_accepts_symbolic_strs(space):
    src = proxy_for_type(str, "src")
    dst = proxy_for_type(str, "dst")
    drop = proxy_for_type(str, "drop")
    with ResumedTracing():
        space.add(len(src) == len(dst))
        result = str.maketrans(src, dst, drop)
    assert result == str.maketrans(realize(src), realize(dst), realize(drop))


def test_chr(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(10 <= i)
        space.add(i < 256)
        c = chr(i)
        assert space.is_possible(ord(c) == ord("a"))
        assert not space.is_possible(ord(c) == 0)


def test_ord(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        i = ord(s)
        assert space.is_possible(i == 42)
        assert not space.is_possible(i > sys.maxunicode)


def test_unicode_support(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        assert space.is_possible(s == "a")
        assert space.is_possible(s == "\u1234")


def test_str_right_operand_subclass_overrides(space):
    class EqStr(str):
        def __eq__(self, other):
            return True

    class CustomStr(str):
        def __ne__(self, other):
            return "ne_override"

        def __gt__(self, other):
            return "gt_override"

        def __radd__(self, other):
            return CustomStr(str(other) + "+" + str(self))

    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        assert (s == EqStr("a")) is True
        assert space.is_possible(s != EqStr("a"))
        assert (s != CustomStr("a")) == "ne_override"
        assert (s < CustomStr("a")) == "gt_override"
        joined = s + CustomStr("a")
        assert type(joined) is CustomStr
        assert joined.endswith("+a")


def test_str_eq_subclass_override_confirmed():
    class AlwaysEqual(str):
        def __eq__(self, other):
            return True

    def f(s: str) -> bool:
        """post: _"""
        return s == AlwaysEqual("a")

    check_states(f, CONFIRMED)
