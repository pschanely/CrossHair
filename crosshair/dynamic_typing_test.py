import collections
import collections.abc
import dataclasses
import sys
import typing
from inspect import Parameter, Signature, signature
from typing import (
    Annotated,
    Any,
    Callable,
    ClassVar,
    Dict,
    Final,
    Generic,
    Iterable,
    List,
    Mapping,
    NewType,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import pytest
import typing_extensions
from typing_extensions import NotRequired, ReadOnly, TypedDict

from crosshair.dynamic_typing import (
    denoted_type,
    get_bindings_from_type_arguments,
    intersect_signatures,
    realize,
    unify,
    unpacked_type,
)
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import CANNOT_CONFIRM
from crosshair.test_util import check_states

_T = TypeVar("_T")
_U = TypeVar("_U")


def test_raw_tuple():
    bindings = collections.ChainMap()
    assert unify(tuple, Iterable[_T], bindings)


def test_typedicts():
    class A1(TypedDict):
        x: bool

    class A2(A1, total=False):
        y: bool  # can be omitted because total=False

    class B1(TypedDict):
        x: int

    class B2(B1, total=False):
        y: str

    bindings = collections.ChainMap()
    assert unify(A1, B1, bindings)
    assert unify(A2, B1, bindings)
    assert unify(A1, A2, bindings)
    assert unify(B1, B2, bindings)
    assert not unify(A2, B2, bindings)  # (because the types for "y" are incompatible)


@pytest.mark.parametrize(
    "typeddict", [typing.TypedDict, typing_extensions.TypedDict], ids=["typing", "ext"]
)
def test_typedicts_with_string_and_qualified_annotations(typeddict):
    class A(typeddict):
        x: "bool"
        y: NotRequired[bool]
        z: ReadOnly[int]

    class B(typeddict):
        x: int
        y: NotRequired[int]
        z: ReadOnly[int]

    class C(typeddict):
        x: int
        y: NotRequired[str]
        z: ReadOnly[int]

    assert unify(A, B, collections.ChainMap())
    assert not unify(A, C, collections.ChainMap())


def test_typedicts_without_required_keys():
    class A(TypedDict, total=False):
        y: bool

    class B(TypedDict, total=False):
        y: int

    class C(TypedDict, total=False):
        y: str

    assert unify(A, B, collections.ChainMap())
    assert not unify(A, C, collections.ChainMap())


def test_typedicts_against_non_typedicts():
    class A(TypedDict, total=False):
        y: int

    assert not unify(A, int, collections.ChainMap())
    assert not unify(dict, A, collections.ChainMap())


def test_typedict_with_unresolvable_annotation():
    class A(TypedDict):
        x: "UndefinedName"  # type: ignore # noqa: F821

    assert unify(A, A, collections.ChainMap())


def test_typevars():
    bindings = collections.ChainMap()
    assert unify(Tuple[int, str, List[int]], Tuple[int, _T, _U], bindings)

    ret = realize(Mapping[_U, _T], bindings)
    assert ret == collections.abc.Mapping[List[int], str]


def test_bound_vtypears():
    assert unify(Dict[str, int], Dict[_T, _U])
    assert not (unify(Dict[str, int], Dict[_T, _T]))


def test_zero_type_args_ok():
    assert unify(map, Iterable[_T])
    assert not (unify(map, Iterable[int]))


def test_callable():
    bindings = collections.ChainMap()
    assert unify(Callable[[Iterable], bool], Callable[[List], bool], bindings)

    assert not unify(Callable[[List], bool], Callable[[Iterable], bool], bindings)
    assert unify(Callable[[int, _T], List[int]], Callable[[int, str], _U], bindings)
    assert (
        realize(Callable[[_U], _T], bindings)
        == collections.abc.Callable[[List[int]], str]
    )


def test_plain_callable():
    bindings = collections.ChainMap()
    assert unify(Callable[[int, str], List[int]], Callable, bindings)


def test_uniform_tuple():
    bindings = collections.ChainMap()
    assert unify(Tuple[int, int], Tuple[_T, ...], bindings)
    assert bindings[_T] == int
    assert not unify(Tuple[int, str], Tuple[_T, ...], bindings)


def test_tuple():
    bindings = collections.ChainMap()
    assert not unify(tuple, Tuple[int, str], bindings)


def test_union_fail():
    bindings = collections.ChainMap()
    assert not unify(Iterable[int], Union[int, Dict[str, _T]], bindings)


def test_union_ok():
    bindings = collections.ChainMap()
    assert unify(int, Union[str, int], bindings)
    assert unify(Tuple[int, ...], Union[int, Iterable[_T]], bindings)
    assert bindings[_T] == int


def test_union_into_union():
    bindings = collections.ChainMap()
    assert unify(Union[str, int], Union[str, int, float], bindings)
    assert not unify(Union[str, int, float], Union[str, int], bindings)


def test_nested_union():
    bindings = collections.ChainMap()
    assert unify(List[str], Sequence[Union[str, int]], bindings)


class Pair(Generic[_U, _T]):
    def __init__(self, u: _U, t: _T):
        self.u = u
        self.t = t


@pytest.mark.parametrize("literal", [typing.Literal, typing_extensions.Literal])
def test_literals(literal):
    assert unify(literal[1, 2], literal[2, 1, 3])
    assert not unify(literal[1, 4], literal[1, 2])
    assert not unify(literal[True], literal[1])
    assert unify(literal[1, 2], int)
    assert unify(literal[1, "a"], Union[int, str])
    assert not unify(literal[1, "a"], int)
    assert not unify(int, literal[1])
    assert unify(Optional[literal[1]], Optional[int])


def test_bindings_from_type_arguments():
    var_mapping = get_bindings_from_type_arguments(Pair[int, str])
    assert var_mapping == {_U: int, _T: str}
    assert realize(List[_U], var_mapping) == list[int]


def test_realize_annotated():
    assert realize(Annotated[float, "positive"], {}) == Annotated[float, "positive"]
    assert (
        realize(Annotated[List[_T], "a", "b"], {_T: int})
        == Annotated[list[int], "a", "b"]
    )


def test_realize_union():
    assert realize(Union[_T, int], {_T: str}) == Union[str, int]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="TypeAliasType is 3.12+")
def test_realize_subscripted_type_alias():
    Vector = typing.TypeAliasType("Vector", List[_T], type_params=(_T,))
    assert realize(Vector[_U], {_U: int}) == Vector[int]


def test_intersect_signatures_basic():
    def f1(x: int, y: str, **kw) -> List[bool]:
        return []

    def f2(x: bool, *extra: str, **kw) -> List[int]:
        return []

    intersection = intersect_signatures(signature(f1), signature(f2))
    assert intersection is not None
    assert intersection.parameters == {
        "x": Parameter("x", kind=Parameter.KEYWORD_ONLY, annotation=bool),
        "y": Parameter("y", kind=Parameter.KEYWORD_ONLY, annotation=str),
        "kw": Parameter("kw", kind=Parameter.VAR_KEYWORD),
    }
    assert intersection.return_annotation == List[bool]


def test_intersect_signatures_orders_parameters_by_kind():
    def f1(x: int, *args, **kw):
        pass

    def f2(*args, x: int = 1, **kw):
        pass

    intersection = intersect_signatures(signature(f1), signature(f2))
    assert [(p.name, p.kind) for p in intersection.parameters.values()] == [
        ("args", Parameter.VAR_POSITIONAL),
        ("x", Parameter.KEYWORD_ONLY),
        ("kw", Parameter.VAR_KEYWORD),
    ]


def test_intersect_signatures_typevars():
    _T = TypeVar("_T")

    def f1(cc, *args, **kwds):
        pass

    def f2(dd, left: Optional[_T], right: Optional[_T]):
        pass

    intersection = intersect_signatures(signature(f1), signature(f2))
    assert intersection is not None
    expected = {
        "dd": Parameter("dd", kind=Parameter.KEYWORD_ONLY),
        "left": Parameter("left", kind=Parameter.KEYWORD_ONLY, annotation=Optional[_T]),
        "right": Parameter(
            "right", kind=Parameter.KEYWORD_ONLY, annotation=Optional[_T]
        ),
    }
    assert intersection.parameters == expected


@pytest.mark.skip(
    reason="The inspect module doesn't expose runtime type information yet"
)
def test_intersect_signature_with_crosshair():
    def check_intersect_signatures(
        sig1: Signature, sig2: Signature, pos_args: List, kw_args: Mapping[str, object]
    ) -> None:
        """post: True"""

        def _sig_bindable(sig: Signature) -> bool:
            try:
                sig.bind(*pos_args, **kw_args)
                return True
            except TypeError:
                return False

        if _sig_bindable(sig1) or _sig_bindable(sig2):
            intersection = intersect_signatures(sig1, sig2)
            assert _sig_bindable(intersection)

    check_states(check_intersect_signatures, CANNOT_CONFIRM)


_UserId = NewType("_UserId", int)


@pytest.mark.parametrize(
    "annotation,expected",
    [
        (Annotated[int, "meta"], int),
        (Final[int], int),
        (ClassVar[int], int),
        (typing_extensions.Required[int], int),
        (NotRequired[int], int),
        (ReadOnly[int], int),
        (Annotated[NotRequired[int], "meta"], int),
        (dataclasses.InitVar[int], int),
        (_UserId, int),
        (typing_extensions.LiteralString, str),
        (typing_extensions.TypeGuard[int], bool),
        (typing_extensions.TypeIs[int], bool),
        (typing_extensions.Never, NoReturn),
        (Type[Any], type),
        (Type[Union[int, str]], Union[Type[int], Type[str]]),
        (
            Tuple[int, typing_extensions.Unpack[Tuple[str, bool]]],
            Tuple[int, str, bool],
        ),
        (Tuple[typing_extensions.Unpack[Tuple[int, ...]]], Tuple[int, ...]),
        (typing_extensions.TypeAliasType("IntList", List[int]), List[int]),
        (List[Annotated[int, "meta"]], List[Annotated[int, "meta"]]),
        (int, int),
    ],
)
def test_denoted_type(annotation, expected):
    assert denoted_type(annotation) == expected


def test_denoted_type_keeps_variadic_tuple_after_other_elements():
    mixed = Tuple[int, typing_extensions.Unpack[Tuple[str, ...]]]
    assert denoted_type(mixed) == mixed


def test_denoted_type_of_parameterized_type_alias():
    Pair = typing_extensions.TypeAliasType("Pair", Tuple[_T, _T], type_params=(_T,))
    assert denoted_type(Pair[int]) == tuple[int, int]


def test_unpacked_type():
    Ts = typing_extensions.TypeVarTuple("Ts")
    assert unpacked_type(typing_extensions.Unpack[Tuple[int, str]]) == Tuple[int, str]
    assert unpacked_type(typing_extensions.Unpack[Ts]) == Tuple[Any, ...]
    assert unpacked_type(Tuple[int, str]) is None


@pytest.mark.skipif(sys.version_info < (3, 10), reason="X | Y unions are 3.10+")
def test_realize_pep604_union():
    assert realize(List[_T] | None, {_T: int}) == Optional[list[int]]


def test_realize_callable_with_ellipsis():
    assert realize(Callable[..., _T], {_T: int}) == collections.abc.Callable[..., int]


def test_unify_nested_newtype():
    assert unify(List[_UserId], List[int])
    assert not unify(List[_UserId], List[str])


def test_unify_unresolved_forward_ref():
    assert not unify(List["Unknown"], List[int])  # type: ignore # noqa: F821


def test_unify_recursive_type_alias():
    Tree = typing_extensions.TypeAliasType(
        "Tree",
        Union[int, List["Tree"]],  # type: ignore # noqa: F821
    )
    assert unify(Tree, Tree)
