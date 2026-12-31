import copy
import random
import re
import sys
from sys import maxunicode
from typing import Optional

import pytest

from crosshair import ResumedTracing
from crosshair.core import deep_realize, proxy_for_type, realize
from crosshair.core_and_libs import NoTracing, standalone_statespace
from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.libimpl.builtinslib.text import split_parts_lazy
from crosshair.libimpl.relib import _match_pattern, parse, single_char_mask
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL, MessageType
from crosshair.test_util import check_states, summarize_match
from crosshair.util import CrossHairInternal


def eval_regex(re_string, flags, test_string, offset, endpos=None):
    py_patt = re.compile(re_string, flags)
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr([ord(c) for c in test_string])
            match = _match_pattern(py_patt, s, offset, endpos)
        return deep_realize(match)


def test_handle_simple():
    assert eval_regex("abc", 0, "abc", 0) is not None
    assert eval_regex("abc", 0, "ab", 0) is None


def test_handle_or():
    assert eval_regex("a|bc", 0, "bc", 0) is not None
    assert eval_regex("a|bc", 0, "bc", 0).span() == (0, 2)

    assert eval_regex("a|bc", 0, "ab", 0) is not None
    assert eval_regex("a|bc", 0, "ab", 0).span() == (0, 1)

    assert eval_regex("a|bc", 0, "c", 0) is None
    assert eval_regex("a|bc", 0, "bd", 0) is None


def test_handle_start_markers():
    assert eval_regex(r"^ab", 0, "abc", 0) is not None
    assert eval_regex(r"\Aab", 0, "abc", 0) is not None
    assert eval_regex(r"^", 0, "", 0) is not None
    # Surprisingly!: re.compile('^bc').match('abc', 1) is None
    # Even more surprisingly, the end markers are happy to match off of endpos.
    assert eval_regex(r"^bc", 0, "abc", 1) is None
    assert eval_regex(r"^bc", re.MULTILINE, "a\nbc", 2) is not None
    assert eval_regex(r"^bc", 0, "a\nbc", 2) is None


def test_handle_end_markers():
    assert eval_regex(r"abc$", 0, "abc", 0) is not None
    assert eval_regex(r"abc$", 0, "abcd", 0, 3) is not None
    assert eval_regex(r"abc\Z", 0, "abc", 0) is not None
    assert eval_regex(r"abc\Z", re.MULTILINE, "abc", 0) is not None
    assert eval_regex(r"abc\Z", 0, "abc\n", 0) is None
    assert eval_regex("abc$", re.MULTILINE, "abc\n", 0) is not None
    assert eval_regex("a$.b", re.MULTILINE | re.DOTALL, "a\nb", 0) is not None
    assert eval_regex("abc$", 0, "abc\n", 0).span() == (0, 3)
    assert eval_regex("abc$", 0, "abc\n\n", 0) is None
    assert eval_regex("abc$", 0, "abc\nd", 0) is None
    assert eval_regex("abc$", re.MULTILINE, "abcd", 0) is None


def test_handle_end_marker_trailing_newline_with_bytes(space):
    newline_terminated = SymbolicBytes(b"abc\n")
    double_newline = SymbolicBytes(b"abc\n\n")
    with ResumedTracing():
        match = re.match(b"abc$", newline_terminated)
        assert match is not None
        assert match.span() == (0, 3)
        assert re.match(b"abc$", double_newline) is None


@pytest.mark.parametrize("pattern", ["abc$", "abc$$", "(abc)$"])
def test_dollar_matches_before_trailing_newline(pattern: str) -> None:
    def f(s: str) -> bool:
        """
        post: _ == (s == "abc")
        """
        return re.match(pattern, s) is not None

    check_states(f, POST_FAIL)


def test_dollar_matches_before_trailing_newline_bytes() -> None:
    def f(s: bytes) -> bool:
        """
        post: _ == (s == b"abc")
        """
        return re.match(b"abc$", s) is not None

    check_states(f, POST_FAIL)


def test_dollar_matches_before_trailing_newline_with_endpos() -> None:
    match = eval_regex("abc$", 0, "abc\nx", 0, 4)
    assert match is not None
    assert match.span() == (0, 3)


def test_handle_range():
    assert eval_regex("[a-z]7", 0, "b7", 0) is not None
    assert eval_regex("[a-z]7", 0, "z7", 0) is not None
    assert eval_regex("[a-z]7", 0, "A7", 0) is None


def test_handle_sets():
    assert eval_regex("[a7]", 0, "7", 0) is not None
    assert eval_regex("[^a7]", 0, "7", 0) is None
    assert eval_regex("[^3-9]", 0, "7", 0) is None
    assert eval_regex("[^a]", 0, "7", 0) is not None
    assert eval_regex("[^a]", 0, "a", 0) is None
    assert eval_regex("[^a]", 0, "", 0) is None


def test_handle_ascii_wildcard():
    assert eval_regex("1.2", re.A, "1x2", 0) is not None
    assert eval_regex("1.2", re.A, "1\x002", 0) is not None
    assert eval_regex("1.2", re.A, "111", 0) is None


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Syntax added in 3.11")
@pytest.mark.parametrize(
    "pattern,text",
    [
        ("(?>ab|a)c", "abc"),
        ("(?>a|ab)c", "abc"),
        ("(?>a*)a", "aaa"),
        ("(?>(a)|b)c\\1", "aca"),
        ("(?>)a", "a"),
        ("a*+", "aab"),
        ("a*+a", "aaa"),
        ("a++b", "aab"),
        ("a++b", "b"),
        ("a?+a", "a"),
        ("a{1,2}+a", "aaa"),
        ("a{1,2}+a", "aa"),
        ("a{2}+", "a"),
        ("(?:a?)*+b", "aab"),
        ("(?:|a){2}+", "aa"),
        ("(a|b)*+", "ab"),
        ("(?:ab|a|b){2}+", "ab"),
        ("(?:a*+)*", ""),
        ("(?:a*+)*", "b"),
        ("(?:a*+)+", "a"),
        ("(?:a*+)*b", "ab"),
        ("(?:a?+)*b", "aab"),
        ("(?:(?>a?))*", ""),
        ("(?:(?>|a))*", "a"),
    ],
)
def test_handle_atomic_groups_and_possessive_repeats(pattern, text):
    expected = re.match(pattern, text)
    actual = eval_regex(pattern, 0, text, 0)
    assert summarize_match(actual) == summarize_match(expected)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Syntax added in 3.11")
@pytest.mark.parametrize("pattern", ["(?>ab|a)cd", "x[0-9]++y"])
def test_atomic_groups_and_possessive_repeats_find_counterexample(pattern):
    def f(s: str) -> bool:
        """post: _"""
        return not re.fullmatch(pattern, s)

    check_states(f, POST_FAIL)


def test_handle_repeats():
    assert eval_regex("a+a", 0, "aa", 0) is not None
    assert eval_regex("s", 0, "ssss", 0).span() == (0, 1)
    assert eval_regex("ss", 0, "ssss", 0).span() == (0, 2)
    assert eval_regex("s{1,2}x", 0, "sx", 0) is not None
    assert eval_regex("s{1,2}x", 0, "ssx", 0) is not None
    assert eval_regex("s{1,2}x", 0, "sssx", 0) is None
    assert eval_regex("s{1,2}x", 0, "x", 0) is None
    assert eval_regex("s{2,3}", 0, "ssss", 0) is not None
    assert eval_regex("s{2,3}", 0, "ssss", 0).span() == (0, 3)
    assert eval_regex("y*", 0, "y", 0) is not None
    assert eval_regex("y*", 0, "y", 0).span() == (0, 1)
    assert eval_regex("y*e+", 0, "ye", 0) is not None
    assert eval_regex("y*e", 0, "yye", 0) is not None
    assert eval_regex("y*e", 0, "yye", 0).span() == (0, 3)
    assert eval_regex("y*e+s{2,3}x", 0, "yessx", 0) is not None
    assert eval_regex("y*e+s{2,3}x", 0, "essx", 0) is not None
    assert eval_regex("y*e+s{2,3}x", 0, "yyessssx", 0) is None
    assert eval_regex("y*e+s{2,3}x", 0, "yssx", 0) is None
    assert eval_regex("y*e+s{2,3}x", 0, "ex", 0) is None


@pytest.mark.parametrize(
    "pattern,text",
    [
        ("(?:ab|a|b){2}", "ab"),
        ("(ab|a|b){2}", "ab"),
        ("(?:a|ab)*c", "abc"),
        ("(?:a|ab)*?c", "abc"),
        ("(?:a|ab){2}c", "abac"),
        ("(?:a|ab){1,2}c", "ababc"),
        ("(?:a+)+a", "aa"),
        ("(?:a+)*a", "aa"),
        ("(?:a*)*a", "aa"),
        ("(?:a?){2}a", "aa"),
        ("(?:(a)|(ab))+c", "aabc"),
        ("(?:(a|ab)(b?))+\\1", "abab"),
        ("(?:a|ab)+c", "abab"),
    ],
)
def test_handle_repeats_that_retry_their_contents(pattern, text):
    expected = re.match(pattern, text)
    actual = eval_regex(pattern, 0, text, 0)
    assert summarize_match(actual) == summarize_match(expected)


def test_repeats_that_retry_their_contents_find_counterexample():
    def f(s: str) -> bool:
        """post: _"""
        return not re.fullmatch("(?:x|xy)+z", s) or "y" not in s

    check_states(f, POST_FAIL)


def test_repeats_that_retry_their_contents_with_symbolic_pos():
    with standalone_statespace as space:
        with NoTracing():
            text = LazyIntSymbolicStr(list(map(ord, "xaabac")))
        pos = proxy_for_type(int, "pos")
        space.add(pos == 1)
        match = re.compile("(?:a|ab)+c").match(text, pos)
        assert match is not None
        assert match.span() == (1, 6)


def test_long_repeat():
    text = "ab" * 300
    assert eval_regex("(?:ab){300}", 0, text, 0).span() == (0, 600)
    assert eval_regex("(?:ab)*", 0, text, 0).span() == (0, 600)


def test_nested_repeats_do_not_retry_the_same_failure():
    assert eval_regex("(?:a+)+b", 0, "a" * 30, 0) is None


@pytest.mark.parametrize(
    "pattern,text",
    [
        ("(?:a*)*", ""),
        ("(?:a*)*", "aab"),
        ("(?:|a)*", "a"),
        ("(?:|a)+", "a"),
        ("(?:a?){2,}b", "ab"),
        ("(?:a*?)*?b", "b"),
        ("(?:(a)|)*", "aa"),
        ("(?:(?=a))*a", "a"),
    ],
)
def test_handle_repeats_of_zero_width_matches(pattern, text):
    expected = re.match(pattern, text)
    actual = eval_regex(pattern, 0, text, 0)
    assert summarize_match(actual) == summarize_match(expected)


def test_handle_nongreedy_repeats():
    assert eval_regex("a+?", 0, "a", 0) is not None
    assert eval_regex("a+?b", 0, "aab", 0) is not None
    assert eval_regex("a*?", 0, "aa", 0).span() == (0, 0)
    assert eval_regex("a*?b", 0, "aabaa", 0).span() == (0, 3)


def test_handle_ascii_numeric():
    assert eval_regex(r"a\d", re.A, "a3", 0) is not None
    assert eval_regex(r"a\d", re.A, "a0", 0) is not None
    assert eval_regex(r"a\d", re.A, "a-", 0) is None


def test_handle_ascii_whitespace():
    assert eval_regex(r"a\s", re.A, "a ", 0) is not None
    assert eval_regex(r"a\s", re.A, "a\r", 0) is not None
    assert eval_regex(r"a\s", re.A, "a.", 0) is None
    assert eval_regex(r"a\s", re.A, "a\x1c", 0) is None
    assert eval_regex(r"a\s", 0, "a\x1c", 0) is not None


def test_handle_ascii_nonascii_chars():
    # "×" U+00D7; "ä" a non-ASCII word char; "٥" a non-ASCII decimal digit.
    assert eval_regex("×", re.A, "×", 0) is not None
    assert eval_regex("[^a]", re.A, "×", 0) is not None
    assert eval_regex(r"[^\w@%+=:,./-]", re.A, "×", 0) is not None
    assert eval_regex(r"\w", re.A, "ä", 0) is None
    assert eval_regex(r"\w", 0, "ä", 0) is not None
    assert eval_regex(r"\W", re.A, "ä", 0) is not None
    assert eval_regex(r"\W", 0, "ä", 0) is None
    assert eval_regex(r"\d", re.A, "٥", 0) is None
    assert eval_regex(r"\d", 0, "٥", 0) is not None
    assert eval_regex(r"\D", re.A, "٥", 0) is not None


def test_word_boundaries():
    assert eval_regex(r".\b", 0, "a", 0) is not None
    assert eval_regex(r".\b", 0, "a ", 0) is not None
    assert eval_regex(r"\b.", 0, "a", 0) is not None
    assert eval_regex(r".\b", 0, "ab", 0) is None
    assert eval_regex(r"\b.", 0, "", 0) is None


def test_word_non_boundaries():
    assert eval_regex(r"\B", 0, "ab", 1) is not None
    assert eval_regex(r"\B", 0, "ab", 0) is None
    assert eval_regex(r"\B", 0, "ab", 2) is None
    assert eval_regex(r"a\B.", 0, "ab", 0) is not None
    assert eval_regex(r"a\B.", 0, "a ", 0) is None


@pytest.mark.parametrize(
    "pattern",
    [
        r"(xyz)\1",
        r"(\d{3})-\1",
        r"(?P<word>xyz)(?P=word)",
        r"(?=(xyz))\1",
        r"xyz(?<=(xyz))\1",
        r"((a)\2)+",
    ],
)
def test_symbolic_backreference_finds_counterexamples(pattern):
    def f(s: str) -> bool:
        """
        post: not _
        """
        return re.fullmatch(pattern, s) is not None and bool(
            re.fullmatch(pattern, realize(s))
        )

    check_states(f, POST_FAIL)


def _span_and_groups(match):
    return None if match is None else (match.span(), match.groups())


@pytest.mark.parametrize(
    "pattern,text",
    [
        (r"(xyz)\1", "xyzxyz"),
        (r"(xyz)\1", "xyzxyw"),
        (r"(xyz)\1", "xyzxy"),
        (r"(ab)\1", "aba"),
        (r"(ab)\1$", "aba"),
        (r"(\d{3})-\1", "123-123"),
        (r"(\d{3})-\1", "123-12"),
        (r"(?P<word>xyz)(?P=word)", "xyzxyz"),
        (r"()\1x", "x"),
        (r"(a)?b\1", "b"),
        (r"(a)?b\1", "aba"),
        (r"(a)|b\1", "b"),
        (r"(?:(a)|b)+\1", "aba"),
        (r"(?:(a)|b)*\1", "aba"),
        (r"((a)\2)+", "aaa"),
        (r"(?=(xyz))", "xyz"),
        (r"(?=(xyz))\1", "xyz"),
        (r"(?=(xy))(x)", "xyz"),
        (r"xyz(?<=(xyz))\1", "xyzxyz"),
        (r"(a)(?!(b))\2", "ac"),
        (r"(a*)+", "aa"),
    ],
)
def test_backreference_matches_re(pattern, text):
    expected = _span_and_groups(re.match(pattern, text))
    assert _span_and_groups(eval_regex(pattern, 0, text, 0)) == expected
    expected = _span_and_groups(re.fullmatch(pattern, text))
    with standalone_statespace:
        symbolic = LazyIntSymbolicStr([ord(c) for c in text])
        actual = deep_realize(re.fullmatch(pattern, symbolic))
    assert _span_and_groups(actual) == expected


def test_backreference_cannot_run_past_end_of_string():
    def f(s: str) -> bool:
        """
        post: not _
        """
        return len(s) == 3 and re.fullmatch(r"(ab)\1", s) is not None

    check_states(f, CONFIRMED)


def test_handle_noncapturing_group():
    assert eval_regex("(?:a|b)c", 0, "ac", 0) is not None
    assert eval_regex("(?:a|b)c", 0, "bc", 0) is not None
    assert eval_regex("(?:a|b)c", 0, "a", 0) is None


def test_handle_capturing_group():
    assert eval_regex("(a|b)c", 0, "ac", 0) is not None
    assert eval_regex("(a|b)c", 0, "a", 0) is None
    assert type(eval_regex("(a|b)c", 0, "bc", 0).groups()[0]) == str
    assert eval_regex("(a|b)c", 0, "bc", 0).groups() == ("b",)


def test_handle_named_groups():
    assert eval_regex("(?P<foo>a|b)c", 0, "bc", 0) is not None
    assert eval_regex("(?P<foo>a|b)c", 0, "bc", 0)["foo"] == "b"


def test_handle_optional_named_groups():
    assert eval_regex("a(?P<foo>b)?", 0, "a", 0)["foo"] is None
    assert eval_regex("a(?P<foo>b)?c", 0, "ac", 0)["foo"] is None


def test_symbolic_match_groupdict_and_groups_use_default():
    pattern = re.compile("a(?P<foo>b)?(?P<bar>c)")
    with standalone_statespace:
        with NoTracing():
            s = LazyIntSymbolicStr([ord(c) for c in "ac"])
            match = _match_pattern(pattern, s, 0, None)
        groupdict = match.groupdict("-")
        groups = match.groups("-")
        with NoTracing():
            assert deep_realize(groupdict) == {"foo": "-", "bar": "c"}
            assert deep_realize(groups) == ("-", "c")


def test_handle_nested_groups():
    assert eval_regex("(a|b(xx))+(c)?", 0, "bxxc", 0) is not None
    assert eval_regex("(bxx)(c)?", 0, "bxxc", 0).groups() == ("bxx", "c")
    assert eval_regex("(a|b(xx))+(c)?", 0, "bxxc", 0).groups() == ("bxx", "xx", "c")
    assert eval_regex("(a|b(xx))+(c)?", 0, "a", 0).groups() == ("a", None, None)


def test_with_fuzzed_inputs() -> None:
    rand = random.Random(253209)

    def check(pattern, literal_string, offset):
        flags = re.ASCII | re.DOTALL
        sym_match = eval_regex(pattern, flags, literal_string, offset)
        py_match = re.compile(pattern, flags).match(literal_string, offset)
        if (sym_match is None) != (py_match is None):
            assert py_match == sym_match
        if py_match is None:
            return
        assert py_match.span() == sym_match.span()
        assert py_match.group(0) == sym_match.group(0)
        assert py_match.groups() == sym_match.groups()
        assert py_match.pos == sym_match.pos
        assert py_match.endpos == sym_match.endpos
        assert py_match.lastgroup == sym_match.lastgroup

    for iter in range(100):
        literal_string = "".join(
            rand.choice(["a", "5", "_"])
            for _ in range(rand.choice([0, 1, 1, 2, 2, 3, 4]))
        )
        pattern = "".join(
            rand.choice(["a", "5", "."]) + rand.choice(["", "", "+", "*"])
            for _ in range(rand.choice([0, 1, 1, 2, 2]))
        )
        offset = rand.choice([0, 0, 0, 0, 1])
        check(pattern, literal_string, offset)


def test_fullmatch_basic_fail() -> None:
    def f(s: str) -> Optional[re.Match]:
        """post: _"""
        return re.compile("a").fullmatch(s)

    check_states(f, POST_FAIL)


def test_star_fail() -> None:
    def f(s: str) -> bool:
        """
        pre: s[1] == 'a'
        post: _
        """
        return not re.fullmatch("a*", s)

    check_states(f, POST_FAIL)


def test_plus_unknown() -> None:
    def f(s: str) -> bool:
        """
        pre: len(s) > 0
        post: _
        """
        return bool(re.fullmatch(".+", s, re.DOTALL))

    check_states(f, CANNOT_CONFIRM)


def test_greedy_backtracking() -> None:
    def f(s: str) -> int:
        """
        pre: len(s) == 3
        post: _ == 3
        """
        return re.match(".+.", s, re.A | re.DOTALL).end()  # type: ignore

    check_states(f, CONFIRMED)


def test_fullmatch_matches_whole_string() -> None:
    def f(s: str) -> Optional[re.Match]:
        """
        pre: len(s) == 3
        post: implies(_, s[-1] == 'b')
        """
        return re.compile("a+b+").fullmatch(s)

    check_states(f, CONFIRMED)


def _re_match(compiled, text, pos, endpos):
    if endpos is None:
        return compiled.match(text, pos)
    return compiled.match(text, pos, endpos)


@pytest.mark.parametrize(
    "pattern,text,pos,endpos,expected_span",
    [
        ("(a*)(a*)", "\x00", 1, 0, None),
        ("(a*)(a*)", "\x00", 2, 1, (1, 1)),
        ("(a*)(a*)", "\x00", 5, 7, (1, 1)),
        ("(a*)(a*)", "\x00", -1, None, (0, 0)),
        ("(a*)(a*)", "\x00", 0, -1, (0, 0)),
        ("a", "a", -1, None, (0, 1)),
        ("a", "xa", 1, 0, None),
        ("a", "xa", 1, 5, (1, 2)),
        ("(?<=c)", "abc", 5, None, (3, 3)),
        ("(?<=c)", "abc", 4, 6, (3, 3)),
    ],
)
def test_match_span_with_offsets(pattern, text, pos, endpos, expected_span):
    compiled = re.compile(pattern)
    expected = _re_match(compiled, text, pos, endpos)
    assert (expected and expected.span()) == expected_span
    with standalone_statespace, NoTracing():
        symbolic = LazyIntSymbolicStr([ord(c) for c in text])
        match = _match_pattern(compiled, symbolic, pos, endpos)
        assert (match and deep_realize(match.span())) == expected_span


@pytest.mark.parametrize(
    "pattern",
    [r"\b", r"\B", r" \b", r" \B", r"a\b", r"\ba", r"(\b|\B) ", "(?<!a)", "(?<=a)"],
)
@pytest.mark.parametrize("text", ["", " ", "a", "a ", " a", "  "])
def test_zero_width_assertions_at_string_edges(pattern, text):
    compiled = re.compile(pattern)
    for pos in range(len(text) + 1):
        for endpos in range(pos, len(text) + 1):
            expected = compiled.match(text, pos, endpos)
            match = eval_regex(pattern, 0, text, pos, endpos)
            assert (match and match.span()) == (expected and expected.span())


@pytest.mark.parametrize("pattern", [r"\bb", r"\Bb", r"(?<=a)b", r"(?<!a)b"])
@pytest.mark.parametrize("method", ["match", "fullmatch", "search"])
def test_symbolic_pos(space, pattern, method):
    compiled = re.compile(pattern)
    expected = getattr(compiled, method)("ab", 1)
    string = proxy_for_type(str, "string")
    pos = proxy_for_type(int, "pos")
    with ResumedTracing():
        space.add(string == "ab")
        space.add(pos == 1)
        match = getattr(compiled, method)(string, pos)
        actual = match and deep_realize(match.span())
    assert actual == (expected and expected.span())


def test_pos_past_the_end_of_symbolic_string(space):
    string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(len(string) == 0)
        assert re.compile(r"\b").match(string, 1) is None


@pytest.mark.parametrize("method", ["match", "fullmatch", "search"])
def test_pos_must_be_an_index(space, method):
    class One:
        def __index__(self):
            return 1

    string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(string == "ab")
        regex_method = getattr(re.compile("b"), method)
        assert deep_realize(regex_method(string, One()).span()) == (1, 2)
        with pytest.raises(TypeError):
            regex_method(string, 1.0)
        with pytest.raises(TypeError):
            regex_method(string, 0, "2")


def test_finditer_with_symbolic_bounds(space):
    string = proxy_for_type(str, "string")
    pos, endpos = proxy_for_type(int, "pos"), proxy_for_type(int, "endpos")
    with ResumedTracing():
        space.add(string == " a b")
        space.add(pos == 1)
        space.add(endpos == 3)
        spans = [m.span() for m in re.compile(r"\b").finditer(string, pos, endpos)]
        assert deep_realize(spans) == [(1, 1), (2, 2)]


@pytest.mark.parametrize(
    "text,pos,endpos,expected_pos,expected_endpos",
    [
        ("\x00", -1, None, 0, 1),
        ("\x00", 0, -1, 0, 0),
        ("\x00", 2, 1, 1, 1),
        ("\x00", 5, 7, 1, 1),
        ("xa", 1, 5, 1, 2),
    ],
)
def test_match_pos_and_endpos_with_offsets(
    text, pos, endpos, expected_pos, expected_endpos
):
    compiled = re.compile("a*")
    expected = _re_match(compiled, text, pos, endpos)
    assert (expected.pos, expected.endpos) == (expected_pos, expected_endpos)
    with standalone_statespace, NoTracing():
        symbolic = LazyIntSymbolicStr([ord(c) for c in text])
        match = _match_pattern(compiled, symbolic, pos, endpos)
        assert match is not None
        actual = deep_realize((match.pos, match.endpos))
        assert actual == (expected_pos, expected_endpos)


def test_match_properties(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "01ab9")
        match = re.compile("(a)b").match(s, 2, 4)
        assert match is not None
        assert match.span() == (2, 4)
        assert match.groups() == ("a",)
        assert match.group(0) == "ab"
        assert match.group(1) == "a"
        assert match[0] == "ab"
        assert match.pos == 2
        assert match.endpos == 4
        assert match.lastgroup is None
        assert match.string == "01ab9"
        assert match.re.pattern == "(a)b"
        assert match.expand(r"z\1z") == "zaz"
        assert match.groupdict() == {}
        assert match.start(1) == 2
        assert match.lastindex == 1


def test_fullmatch_complex_fail() -> None:
    def f(s: str) -> str:
        """
        pre: re.fullmatch('a+Xb', s)
        post: _ != 'X'
        """
        return s[2]

    check_states(f, MessageType.POST_FAIL)


@pytest.mark.demo
def test_match() -> None:
    def f(s: str) -> Optional[re.Match]:
        """
        Can the captured character in this regex be "x"?

        NOTE: Although this use case is solved quickly, many regex problems will
        require a few minutes of processing time or more.

        post: _ is None or _.group(1) != "x"
        """
        return re.compile("a([a-z])").match(s)

    check_states(f, POST_FAIL)


def test_match_basic_fail2() -> None:
    def f(s: str) -> bool:
        """post: implies(_, len(s) <= 3)"""
        return bool(re.compile("ab?c").match(s))

    check_states(f, POST_FAIL)


def test_number_parse() -> None:
    number_re = re.compile(r"(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?")

    def f(s: str):
        """
        pre: len(s) == 4
        post: not _
        """
        return bool(number_re.fullmatch(s))

    check_states(
        f,
        POST_FAIL,
        AnalysisOptionSet(max_iterations=20),
    )


def test_lookbehind() -> None:
    regex = re.compile(r"(?<=a)bc")

    def f(s: str):
        """
        post: not _
        """
        return bool(regex.search(s))

    check_states(f, POST_FAIL)


def test_finditer():
    regex = re.compile("a")
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr(list(map(ord, "abaa")))
        itr = regex.finditer(s)
        assert [next(itr).start() for _ in range(3)] == [0, 2, 3]
        try:
            unexpected_match = next(itr)
            assert False, unexpected_match
        except StopIteration:
            pass


def test_charmatch_literal_does_not_fork():
    letters = re.compile("[a-z]")
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr(list(map(ord, "abaa")))

            def explode(*a, **kw):
                raise CrossHairInternal

            space.smt_fork = explode
        match = letters.match(s)
        assert match
        assert match.group(0) == "a"


def test_symbolic_offset():
    _all_zeros = re.compile("0*$")
    with standalone_statespace as space:
        with NoTracing():
            string = LazyIntSymbolicStr(list(map(ord, "21000")))
            offset = proxy_for_type(int, "offset")
            endpos = proxy_for_type(int, "endpos")
        space.add(offset == 2)
        space.add(endpos == 5)
        assert _all_zeros.match(string, offset)
        assert not _all_zeros.match(string, offset - 1)
        assert not _all_zeros.match(string + "1", offset)
        assert _all_zeros.match(string + "1", offset, endpos)
        assert not _all_zeros.match(string + "1", offset, endpos + 1)


@pytest.mark.parametrize(
    "patt_char,match_char",
    [
        ("ß", "ẞ"),
        ("ẞ", "ß"),
        ("İ", "i"),
        ("i", "İ"),
        ("Ⓐ", "ⓐ"),
        ("ⓐ", "Ⓐ"),
    ],
)
def test_ignorecase_matches(space, patt_char, match_char):
    pattern = re.compile(patt_char, re.IGNORECASE)
    # sanity check that regular python does what we expect:
    assert pattern.fullmatch(match_char)
    symbolic_match_char = LazyIntSymbolicStr(list(map(ord, match_char)))
    with ResumedTracing():
        assert pattern.fullmatch(symbolic_match_char)


@pytest.mark.parametrize(
    "patt_char,match_char",
    [
        ("a", "ⓐ"),
        ("ß".upper(), "ß"),
        ("ß", "ß".upper()),
        ("İ".lower(), "İ"),
        ("İ", "İ".lower()),
    ],
)
def test_ignorecase_nonmatches(space, patt_char, match_char):
    pattern = re.compile(patt_char, re.IGNORECASE)
    # sanity check that regular python does what we expect:
    assert not pattern.fullmatch(match_char)
    symbolic_match_char = LazyIntSymbolicStr(list(map(ord, match_char)))
    with ResumedTracing():
        assert not pattern.fullmatch(symbolic_match_char)


@pytest.mark.parametrize(
    "pattern,flags,char",
    [
        ("é", re.I | re.A, "é"),
        ("é", re.I | re.A, "É"),
        ("[^é]", re.I | re.A, "é"),
        ("k", re.I | re.A, "\u212a"),
        ("あ", re.I, "あ"),
        ("[^あ]", re.I, "あ"),
        ("[Z-a]", re.I, "_"),
        ("[Z-a]", re.I, "z"),
        ("[Z-a]", re.I, "b"),
        ("[a-z]", re.I, "\u212a"),
        ("[a-z]", re.I | re.A, "\u212a"),
        ("[a-ß]", re.I, "ẞ"),
        (rb"\w", 0, b"\xe9"),
        (rb"\W", 0, b"\xe9"),
        (rb"\s", 0, b"\x85"),
        (rb"\s", 0, b"\x1c"),
        (b"\xe9", re.I, b"\xe9"),
        (b"\xe9", re.I, b"\xc9"),
        (b"[\xe0-\xef]", re.I, b"\xc9"),
    ],
)
def test_char_class_agrees_with_re(space, pattern, flags, char):
    compiled = re.compile(pattern, flags)
    if isinstance(char, str):
        symbolic_char = LazyIntSymbolicStr(list(map(ord, char)))
    else:
        symbolic_char = SymbolicBytes(char)
    with ResumedTracing():
        matched = compiled.match(symbolic_char) is not None
    assert matched == (compiled.match(char) is not None)


@pytest.mark.parametrize("flags", [re.I, re.I | re.A])
@pytest.mark.parametrize("pattern", ["k", "[^a-z]", "[W-c]", "[À-ſ]", "[あ-ん]"])
def test_ignorecase_mask_agrees_with_re_on_all_chars(pattern, flags):
    compiled = re.compile(pattern, flags)
    (parsed,) = parse(pattern, flags)
    mask = single_char_mask(parsed, compiled.flags)
    expected = [i for i in range(maxunicode + 1) if compiled.match(chr(i))]
    assert list(mask.codepoints()) == expected


def test_bytes_based_pattern(space):
    string = SymbolicBytes(b"abbc")
    with ResumedTracing():
        assert re.fullmatch(b"ab+c", string)
        assert [m.span() for m in re.finditer(b"b", string)] == [(1, 2), (2, 3)]


def test_sub_on_symbolic_bytes_stays_symbolic(space):
    string = proxy_for_type(bytes, "string")
    with ResumedTracing():
        space.add(len(string) == 2)
        re.sub(b"z", b"c", string)
        assert space.is_possible(string[1] == ord("b"))
        assert space.is_possible(string[1] == ord("c"))


@pytest.mark.parametrize("maxsplit", (-2, -1, 0, 1, 2))
def test_split_parts_lazy_matches_re_split_maxsplit(maxsplit, space):
    """``re.split`` uses ``maxsplit=0`` for unlimited; negatives mean no splits."""
    ws = re.compile(r"\s+")
    s = "\x00\u3000\x00\x00"
    with ResumedTracing():
        assert split_parts_lazy(ws, s, maxsplit) == re.split(
            r"\s+", s, maxsplit=maxsplit
        )


def test_pattern_split_symbolic_whitespace_matches_native(space):
    ws = re.compile(r"\s+")
    s = LazyIntSymbolicStr([ord(c) for c in "  a  bb  "])
    stripped = s.strip()
    with ResumedTracing():
        parts = ws.split(stripped, 0)
    assert [deep_realize(p) for p in parts] == ws.split(deep_realize(stripped), 0)


def test_pattern_split_symbolic_maxsplit(space):
    ws = re.compile(r"\s+")
    s = LazyIntSymbolicStr([ord(c) for c in "  a  bb  cc  "])
    stripped = s.strip()
    with ResumedTracing():
        parts = ws.split(stripped, 1)
    assert [deep_realize(p) for p in parts] == ws.split(deep_realize(stripped), 1)


def test_pattern_split_capturing_group_fallback(space):
    p = re.compile(r"(\s+)")
    s = LazyIntSymbolicStr([ord(c) for c in "a  bb"])
    with ResumedTracing():
        parts = p.split(s, 0)
    concrete = deep_realize(s)
    assert [deep_realize(x) for x in parts] == p.split(concrete, 0)


def test_symbolic_match_group_matches_its_span():
    # Soundness: symbolic matches are real match results, so group(0) is always
    # exactly the substring covered by its span.  CrossHair must never refute
    # this true invariant (which would mean we fabricated an impossible match).
    def f(a: re.Match) -> re.Match:
        """post: _.group() == _.string[_.start() : _.end()]"""
        return a

    check_states(f, CANNOT_CONFIRM)


def test_symbolic_match_can_have_capturing_groups():
    # Soundness: a symbolic re.Match must be able to carry capturing groups.  A
    # factory that only ever produced group-less matches would let CrossHair
    # unsoundly confirm false universals about group content.
    def f(a: re.Match):
        """post: _.groups() == ()"""  # FALSE: matches can have groups
        return a

    check_states(f, POST_FAIL)


def test_symbolic_match_start_can_be_nonzero():
    def f(a: re.Match):
        """post: _.start() == 0"""  # FALSE: matches need not start at position 0
        return a

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("fn", [re.sub, re.subn])
def test_sub_with_symbolic_string(fn):
    def f(string: str):
        """post: True"""
        return fn("a*", "0", string)

    check_states(f, CANNOT_CONFIRM)


def _symbolic_str(text):
    with NoTracing():
        return LazyIntSymbolicStr([ord(c) for c in text])


def _outcome(fn, *args):
    try:
        return ("returned", fn(*args))
    except Exception as exc:
        return ("raised", type(exc))


@pytest.mark.parametrize(
    "pattern,text,bounds",
    [
        ("(a(b))", "ab", ()),
        ("((a)b)", "ab", ()),
        ("(a)()", "a", ()),
        ("(?:(a)|b)+", "ab", ()),
        ("(?:(a)|(b))+", "ab", ()),
        ("(?=(ab))", "ab", ()),
        ("(?P<x>a)?(?P<y>b)", "b", ()),
        ("(a)|(?P<b>b)", "b", ()),
        ("a?", "", ()),
        ("a?", "a", (5,)),
        ("a?", "ab", (2, 1)),
        ("(a)", "ba", (-1,)),
        ("(a)", "ba", (0, -1)),
        ("(b)", "ba", (0, -1)),
        ("(a)", "ba", (1, 10)),
        ("abc$", "abc", ()),
        ("abc$", "abc\n", ()),
        ("abc$", "abc\n\n", ()),
        ("abc$", "abc\nd", ()),
        ("abc$$", "abc\n", ()),
        ("(abc)$", "abc\n", ()),
        ("a$\n", "a\n", ()),
        ("$", "\n", ()),
    ],
)
@pytest.mark.parametrize("method", ["match", "search", "fullmatch"])
def test_match_api_matches_re(pattern, text, bounds, method):
    compiled = re.compile(pattern)
    expected = summarize_match(getattr(compiled, method)(text, *bounds))
    with standalone_statespace:
        match = getattr(compiled, method)(_symbolic_str(text), *bounds)
        summary = summarize_match(match)
        with NoTracing():
            actual = deep_realize(summary)
    assert actual == expected


@pytest.mark.xfail(
    strict=False,
    reason="CPython's Pattern.match finds an empty match at pos for some patterns "
    "when pos > endpos; which patterns depends on how CPython compiles them",
)
@pytest.mark.parametrize("pattern", ["", "()", "(?:)", "(?=)", "a|", "(a)?"])
def test_match_past_endpos_matches_re(pattern):
    compiled = re.compile(pattern)
    expected = summarize_match(compiled.match("ab", 2, 1))
    assert expected is not None
    with standalone_statespace:
        summary = summarize_match(compiled.match(_symbolic_str("ab"), 2, 1))
        with NoTracing():
            actual = deep_realize(summary)
    assert actual == expected


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_copy_of_match_matches_re(copier):
    pattern = re.compile("(?P<x>a)(b)?")
    expected = summarize_match(copier(pattern.match("ac")))
    with standalone_statespace:
        summary = summarize_match(copier(pattern.match(_symbolic_str("ac"))))
        with NoTracing():
            actual = deep_realize(summary)
    assert actual == expected


@pytest.mark.parametrize(
    "access",
    [
        lambda m: m.group(3),
        lambda m: m.group(-1),
        lambda m: m["nope"],
        lambda m: m.start("nope"),
        lambda m: m.span(5),
        lambda m: m.expand(r"\3"),
        lambda m: m.expand(r"\g<nope>"),
        lambda m: m.expand("\\"),
    ],
)
def test_match_errors_match_re(access):
    pattern = re.compile("(?P<x>a)(b)?")
    expected = _outcome(access, pattern.match("a"))
    assert expected[0] == "raised"
    with standalone_statespace:
        actual = _outcome(access, pattern.match(_symbolic_str("a")))
    assert actual == expected


@pytest.mark.parametrize(
    "template", [r"\n\t[\1]\\", r"[\2]", r"\g<0>|\g<x>|\g<2>", r"\1\1", ""]
)
def test_expand_matches_re(template):
    pattern = re.compile("(?P<x>a)(b)?")
    expected = pattern.match("ac").expand(template)
    with standalone_statespace:
        expanded = pattern.match(_symbolic_str("ac")).expand(template)
        with NoTracing():
            actual = deep_realize(expanded)
    assert actual == expected


@pytest.mark.parametrize(
    "pattern,repl,text,count",
    [
        ("a*", "0", "bab", 0),
        ("x*", "-", "abxd", 0),
        ("(a)|b", r"[\1]", "ab", 0),
        ("a", "b", "aaa", 2),
        ("a", "b", "aaa", -1),
    ],
)
def test_subn_matches_re(pattern, repl, text, count):
    expected = re.subn(pattern, repl, text, count=count)
    with standalone_statespace:
        result = re.subn(pattern, repl, _symbolic_str(text), count=count)
        with NoTracing():
            actual = deep_realize(result)
    assert actual == expected


@pytest.mark.parametrize("char", "\\.^$*+?{}[]|()\n")
def test_ignorecase_literal_metacharacter(space, char):
    pattern = re.compile(re.escape(char), re.IGNORECASE)
    other = LazyIntSymbolicStr(list(map(ord, "z")))
    same = LazyIntSymbolicStr(list(map(ord, char)))
    with ResumedTracing():
        assert pattern.fullmatch(same)
        assert not pattern.fullmatch(other)
