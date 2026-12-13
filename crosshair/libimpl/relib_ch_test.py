import re
import sys
from typing import Optional

import pytest  # type: ignore

from crosshair.behavior_compare import ResultComparison, compare_results
from crosshair.test_util import assert_comparisons_hold

_UNMATCHED = "<unmatched>"


def summarize_match(match: Optional[re.Match]) -> Optional[dict]:
    """Return everything observable about a match, by group number and name."""
    if match is None:
        return None
    numbers = range(match.re.groups + 1)
    names = sorted(match.re.groupindex)
    return {
        "by_number": [
            (match.start(i), match.end(i), match.span(i), match.group(i), match[i])
            for i in numbers
        ],
        "by_name": [
            (match.start(n), match.end(n), match.span(n), match.group(n), match[n])
            for n in names
        ],
        "groups": match.groups(_UNMATCHED),
        "groupdict": match.groupdict(_UNMATCHED),
        "lastindex": match.lastindex,
        "lastgroup": match.lastgroup,
        "pos": match.pos,
        "endpos": match.endpos,
        "string": match.string,
    }


def check_inverted_categories(text: str, flags: int) -> ResultComparison:
    """
    pre: len(text) == 3
    post: _
    """
    return compare_results(
        lambda t, f: summarize_match(re.fullmatch(r"\W\S\D", t, f)), text, flags
    )


def check_nongreedy(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, f: summarize_match(re.match("a+?(a*?)a", t, f)), text, flags
    )


def check_match_repr(text: str) -> ResultComparison:
    """
    pre: len(text) < 2
    post: _
    """
    return compare_results(lambda t: repr(re.match(r"[^ab]", t)), text)


def check_match_with_sliced_string(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.match(r"^[ab]{2}\Z", t)), text[1:]
    )


def check_match_with_offsets(text: str, start: int, end: int) -> ResultComparison:
    """post: _"""
    # return compare_results(lambda t: summarize_match(re.compile(r"a").match(t, start, end)), text)
    return compare_results(
        lambda t: summarize_match(re.compile(r"(a*)(a*)").match(t, start, end)), text
    )


def check_findall(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.findall("aa", t, f), text, flags)


def check_findall_with_groups(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.findall("a(a)", t, f), text, flags)


def check_findall_with_empty_matches(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.findall("a?", t, f), text, flags)


def check_finditer(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, f: list(map(summarize_match, re.finditer("(^|a?)", t, f))),
        text,
        flags,
    )


def check_finditer_with_bounds(text: str, pos: int) -> ResultComparison:
    """post: _"""
    regex = re.compile("a?")
    return compare_results(
        lambda *a: list(map(summarize_match, regex.finditer(*a))), text, pos, pos * 2
    )


def check_finditer_with_sliced_string(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: list(map(summarize_match, re.finditer("(a|bb)", t))), text[1:]
    )


def check_re_split_whitespace(text: str, maxsplit: int) -> ResultComparison:
    """
    ``re.split()`` on runs of whitespace (no capturing groups in pattern).

    pre: len(text) <= 4
    pre: -2 <= maxsplit <= 4
    post: _
    """
    return compare_results(lambda t, m: re.split(r"\s+", t, maxsplit=m), text, maxsplit)


def check_re_split_with_capture(text: str, maxsplit: int) -> ResultComparison:
    """
    ``re.split()`` with a capturing group (symbolic path realizes).

    pre: len(text) <= 4
    pre: -2 <= maxsplit <= 4
    post: _
    """
    return compare_results(
        lambda t, m: re.split(r"(\s+)", t, maxsplit=m), text, maxsplit
    )


def check_search(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, f: summarize_match(re.search("aa", t, f)), text, flags
    )


def check_search_with_offset(text: str, pos: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda *a: summarize_match(re.compile("a").search(*a)), text, pos
    )


def check_search_with_bounds(text: str, pos: int, endpos: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda *a: summarize_match(re.compile("a").search(*a)), text, pos, endpos
    )


def check_search_anchored_begin(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, f: summarize_match(re.search("^a", t, f)), text, flags
    )


def check_search_anchored_end(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, f: summarize_match(re.search("a$", t, f)), text, flags
    )


def check_subn(text: str, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.subn("aa", "ba", t, flags=f), text, flags)


def check_lookahead(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.match("a(?=b)", t)), text)


def check_lookbehind(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.search("(?<=a)b", t)), text)


def check_negative_lookahead(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.match("a(?!b)", t)), text)


def check_negative_lookbehind(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.search(".(?<!b)", t)), text)


def check_backreference(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.fullmatch(r"(ab?)\1", t)), text)


def check_backreference_in_repeat(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.match(r"(?:(a)|b)+\1", t)), text
    )


def check_backreference_ignorecase(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.fullmatch(r"(a)\1", t, re.IGNORECASE)), text
    )


def check_lookahead_group(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.match(r"(?=(ab))", t)), text)


def check_optional_named_groups(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.search("(?P<x>a)?(?P<y>b)", t)), text
    )


def check_alternation_groups(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.search("(a)|(?P<b>b)", t)), text
    )


def check_group_in_repeat(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.match("(?:(a)|b)+", t)), text)


def check_nested_groups(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: summarize_match(re.search("(?P<outer>a(b)?)(c)?", t)), text
    )


def check_expand(text: str) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t: (lambda m: m and m.expand(r"[\2|\g<x>|\g<0>]"))(
            re.search("(?P<x>a)?(b)", t)
        ),
        text,
    )


def check_sub_with_empty_matches(text: str, count: int) -> ResultComparison:
    """post: _"""
    return compare_results(
        lambda t, c: re.subn("a*", r"[\g<0>]", t, count=c), text, count
    )


# Bytes-based regexes


def check_subn_bytes(text: bytes, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.subn(b"a", b"b", t, flags=f), text, flags)


def check_findall_bytes(text: bytes, flags: int) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t, f: re.findall(b"aa", t, f), text, flags)


def check_backreference_bytes(text: bytes) -> ResultComparison:
    """post: _"""
    return compare_results(lambda t: summarize_match(re.fullmatch(rb"(ab)\1", t)), text)


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
