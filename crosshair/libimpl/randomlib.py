import random
import warnings
from functools import partial
from inspect import Parameter, Signature
from sys import version_info
from typing import Any, Callable, Dict, List, Optional, SupportsIndex, Tuple, Union

from crosshair import (
    NoTracing,
    ResumedTracing,
    SymbolicFactory,
    register_patch,
    register_type,
    smt,
)
from crosshair.libimpl.builtinslib import ModelingDirector, SymbolicInt
from crosshair.libimpl.builtinslib.sequences import as_index
from crosshair.register_contract import register_contract
from crosshair.util import CrosshairUnsupported


def _randbelow_post(__return__: int, n: int) -> bool:
    if version_info < (3, 11) and n == 0:
        return __return__ == 0
    return 0 <= __return__ < n


def _bit_count(k: SupportsIndex) -> int:
    count = as_index(k)
    if count < 0:
        raise ValueError("number of bits must be non-negative")
    return count


_ONE = 1


def _is_default_step(step: object) -> bool:
    with NoTracing():
        if not isinstance(step, SymbolicInt):
            return step is _ONE
    return step == 1


def _randrange_index(value: object, argument_name: str) -> int:
    if version_info >= (3, 12):
        return as_index(value)
    try:
        return as_index(value)
    except TypeError:
        integer = int(value)  # type: ignore
        if integer != value:
            warnings.warn(
                "randrange() will raise TypeError in the future",
                DeprecationWarning,
                3,
            )
            raise ValueError(f"non-integer {argument_name} for randrange()")
        warnings.warn(
            "non-integer arguments to randrange() have been deprecated since Python"
            " 3.10 and will be removed in a subsequent version",
            DeprecationWarning,
            3,
        )
        return integer


def _randrange(
    self: random.Random, start: int, stop: Optional[int] = None, step: int = _ONE
) -> int:
    """Implement ``random.Random.randrange`` without realizing its arguments."""
    istart = _randrange_index(start, "arg 1")
    if stop is None:
        if not _is_default_step(step):
            raise TypeError("Missing a non-None stop argument")
        if istart > 0:
            return self._randbelow(istart)  # type: ignore[attr-defined]
        raise ValueError("empty range for randrange()")

    istop = _randrange_index(stop, "stop")
    width = istop - istart
    istep = _randrange_index(step, "step")
    if istep == 1:
        if width > 0:
            return istart + self._randbelow(width)  # type: ignore[attr-defined]
        if version_info < (3, 12):
            raise ValueError(
                "empty range for randrange() (%d, %d, %d)" % (istart, istop, width)
            )
        raise ValueError(f"empty range in randrange({start}, {stop})")

    if istep > 0:
        n = (width + istep - 1) // istep
    elif istep < 0:
        n = (width + istep + 1) // istep
    else:
        raise ValueError("zero step for randrange()")
    if n <= 0:
        if version_info < (3, 12):
            raise ValueError("empty range for randrange()")
        raise ValueError(f"empty range in randrange({start}, {stop}, {step})")
    return istart + istep * self._randbelow(n)  # type: ignore[attr-defined]


def _randint(self: random.Random, a: int, b: int) -> int:
    """Implement ``random.Random.randint`` without realizing its arguments."""
    a = as_index(a)
    b = as_index(b)
    if b < a:
        raise ValueError(f"empty range in randint({a}, {b})")
    return a + self._randbelow(b - a + 1)  # type: ignore[attr-defined]


class ExplicitRandom(random.Random):
    def __new__(cls, *a):
        return super().__new__(ExplicitRandom, 0)

    def __init__(
        self,
        future_values: Optional[List[Union[int, float]]] = None,
        idx: int = 0,
        intgen: Callable[[int], int] = lambda c: 0,
        floatgen: Callable[[], float] = lambda: 0.0,
    ):
        self._future_values = future_values if future_values else []
        self._idx = idx
        self._intgen = intgen
        self._floatgen = floatgen
        self._draws: Dict[int, Tuple[str, int]] = {}
        super().__init__()

    def __copy__(self):
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)
        return result

    def __deepcopy__(self, memo):
        # Copies share the (append-only) list of future values, so that each copy
        # produces the same sequence, even for values generated after copying.
        return self.__copy__()

    def __repr__(self) -> str:
        return f"crosshair.libimpl.randomlib.ExplicitRandom({self._future_values!r})"

    def __reduce__(self):
        return (ExplicitRandom, (self._future_values, self._idx))

    def _next_value(
        self, kind: str, bound: int, generate: Callable[[], Union[int, float]]
    ) -> Union[int, float]:
        idx = self._idx
        if idx >= len(self._future_values):
            self._future_values.append(generate())
            self._draws[idx] = (kind, bound)
        elif idx in self._draws:
            drawn_kind, drawn_bound = self._draws[idx]
            if drawn_kind != kind or drawn_bound != bound:
                raise CrosshairUnsupported("random draw reused in a different way")
        self._idx += 1
        return self._future_values[idx]

    def _next_int(self, kind: str, bound: int) -> int:
        intorfloat = self._next_value(kind, bound, lambda: self._intgen(bound))
        if isinstance(intorfloat, float):
            return abs(hash(intorfloat)) % bound
        return intorfloat

    def random(self) -> float:
        intorfloat = self._next_value("random", 1, self._floatgen)
        if isinstance(intorfloat, int):
            return 1.0 / abs(intorfloat) if intorfloat != 0 else 0.0
        return intorfloat

    def _randbelow(self, n: int) -> int:
        if version_info < (3, 11) and n == 0:
            return 0
        return self._next_int("randbelow", n)

    def getrandbits(self, k: int) -> int:
        return self._next_int("getrandbits", 2 ** _bit_count(k))


def genint(factory: SymbolicFactory, cap: int) -> int:
    # TODO: conditionally use SymbolicBoundedInt here and below
    with NoTracing():
        symbolic_int = SymbolicInt(factory.varname + factory.space.uniq(), int)
        factory.space.add(smt.le(smt.int_val(0), symbolic_int.var))
        factory.space.add(
            smt.lt(symbolic_int.var, SymbolicInt._coerce_to_smt_sort(cap))
        )
        return symbolic_int  # type: ignore[return-value]


def genfloat(factory: SymbolicFactory) -> float:
    with NoTracing():
        symbolic_type = factory.space.extra(ModelingDirector).choose(float)
        symbolic_float: Any = symbolic_type(factory.get_suffixed_varname(""), float)
        with ResumedTracing():
            factory.space.add(0.0 <= symbolic_float)
            factory.space.add(symbolic_float < 1.0)
        return symbolic_float


def make_registrations() -> None:
    register_patch(random.Random.randrange, _randrange)
    if version_info >= (3, 14):
        register_patch(random.Random.randint, _randint)
    register_type(
        random.Random,
        lambda p: ExplicitRandom([], 0, partial(genint, p), partial(genfloat, p)),
    )

    register_contract(
        random.Random.random,
        post=lambda __return__: 0.0 <= __return__ < 1.0,
        sig=Signature(
            parameters=[
                Parameter("self", Parameter.POSITIONAL_OR_KEYWORD),
            ],
            return_annotation=float,
        ),
    )
    register_contract(
        random.Random._randbelow,  # type: ignore[attr-defined]
        post=_randbelow_post,
        sig=Signature(
            parameters=[
                Parameter("self", Parameter.POSITIONAL_OR_KEYWORD),
                Parameter("n", Parameter.POSITIONAL_OR_KEYWORD, annotation=int),
            ],
            return_annotation=int,
        ),
    )
    register_contract(
        random.Random.getrandbits,
        pre=lambda k: _bit_count(k) >= 0,
        post=lambda __return__, k: 0 <= __return__ < 2 ** _bit_count(k),
        sig=Signature(
            parameters=[
                Parameter("self", Parameter.POSITIONAL_OR_KEYWORD),
                Parameter("k", Parameter.POSITIONAL_OR_KEYWORD, annotation=int),
            ],
            return_annotation=int,
        ),
    )
