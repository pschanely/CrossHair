import collections.abc
import dataclasses
import typing
from inspect import Parameter, Signature
from itertools import zip_longest
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import typing_extensions
import typing_inspect  # type: ignore

from crosshair.util import IdKeyedDict, debug  # type: ignore


def _forms(*names: str) -> Tuple[Any, ...]:
    found: List[Any] = []
    for name in names:
        for module in (typing, typing_extensions):
            form = getattr(module, name, None)
            if form is not None and not any(form is f for f in found):
                found.append(form)
    return tuple(found)


def _is_one_of(obj: object, forms: Tuple[object, ...]) -> bool:
    return any(obj is form for form in forms)


_LITERAL_FORMS = _forms("Literal")
_QUALIFIER_FORMS = _forms(
    "Annotated", "Final", "ClassVar", "Required", "NotRequired", "ReadOnly"
)
_BOOL_FORMS = _forms("TypeGuard", "TypeIs")
_LITERAL_STRING_FORMS = _forms("LiteralString")
_NEVER_FORMS = _forms("Never")
_UNPACK_FORMS = _forms("Unpack")
_TYPE_ALIAS_TYPES = tuple(t for t in _forms("TypeAliasType") if isinstance(t, type))
_TYPE_VAR_TUPLE_TYPES = tuple(t for t in _forms("TypeVarTuple") if isinstance(t, type))
SELF_FORMS = _forms("Self")


def unpacked_type(annotation: Any) -> Optional[Any]:
    """
    The tuple type that ``*X`` or ``Unpack[X]`` unpacks, or None for other annotations.

    An unpacked ``TypeVarTuple`` unpacks ``Tuple[Any, ...]``.
    """
    if getattr(annotation, "__unpacked__", False):
        return tuple[typing_extensions.get_args(annotation)]  # type: ignore
    if not _is_one_of(typing_extensions.get_origin(annotation), _UNPACK_FORMS):
        return None
    (inner,) = typing_extensions.get_args(annotation)
    if isinstance(inner, _TYPE_VAR_TUPLE_TYPES):
        return Tuple[Any, ...]
    return inner


def _flatten_tuple_args(args: Tuple[object, ...]) -> Optional[Tuple[object, ...]]:
    flat: List[object] = []
    for arg in args:
        inner = unpacked_type(arg)
        if inner is None:
            flat.append(arg)
            continue
        if origin_of(inner) is not tuple:
            return None
        inner_args = typing_extensions.get_args(inner)
        if len(inner_args) == 2 and inner_args[1] is ...:
            if len(args) != 1:
                return None
            return inner_args
        flat.extend(inner_args)
    return tuple(flat)


def _resolve_outer_layer(annotation: Any) -> object:
    origin = typing_extensions.get_origin(annotation)
    if _is_one_of(origin, _QUALIFIER_FORMS):
        return typing_extensions.get_args(annotation)[0]
    if _is_one_of(annotation, _QUALIFIER_FORMS):
        return Any
    if isinstance(annotation, dataclasses.InitVar):
        return annotation.type
    if isinstance(origin, _TYPE_ALIAS_TYPES):
        type_params = origin.__type_params__  # type: ignore
        args = typing_extensions.get_args(annotation)
        return realize(origin.__value__, dict(zip(type_params, args)))  # type: ignore
    if isinstance(annotation, _TYPE_ALIAS_TYPES):
        return annotation.__value__  # type: ignore
    if typing_inspect.is_new_type(annotation):
        return annotation.__supertype__
    if _is_one_of(origin, _BOOL_FORMS):
        return bool
    if _is_one_of(annotation, _LITERAL_STRING_FORMS):
        return str
    if _is_one_of(annotation, _NEVER_FORMS):
        return typing.NoReturn
    if origin is type:
        args = typing_extensions.get_args(annotation)
        if args in ((), (Any,)):
            return type
        if args and typing_inspect.is_union_type(args[0]):
            members = typing_extensions.get_args(args[0])
            return Union[tuple(Type[m] for m in members)]  # type: ignore
    if origin is tuple:
        args = typing_extensions.get_args(annotation)
        flat_args = _flatten_tuple_args(args)
        if flat_args is not None and flat_args != args:
            return Tuple[flat_args]  # type: ignore
    return annotation


def denoted_type(annotation: Any) -> Any:
    """
    The type that an annotation denotes, with only its outermost layer resolved.

    Removes qualifiers (``Annotated``, ``Final``, ``ClassVar``, ``InitVar``,
    ``Required``, ``NotRequired``, ``ReadOnly``), expands aliases
    (``TypeAliasType``, ``NewType``), and replaces special forms with plain types
    (``LiteralString`` is ``str``, ``TypeGuard[...]`` is ``bool``, ``Never`` is
    ``NoReturn``, ``Type`` is ``type``, ``type[A | B]`` is ``type[A] | type[B]``,
    and unpacked tuples are flattened into their enclosing tuple).
    Type arguments are not resolved.
    """
    seen: List[object] = []
    while not any(annotation is s for s in seen):
        seen.append(annotation)
        annotation = _resolve_outer_layer(annotation)
    return annotation


def literal_values(typ: object) -> Optional[Tuple[object, ...]]:
    """The values of a ``Literal[...]`` annotation, or None for any other type."""
    if typing_inspect.get_origin(typ) in _LITERAL_FORMS:
        return typing_inspect.get_args(typ)
    return None


_TYPE_HINTS: MutableMapping[object, Dict[str, Type]] = IdKeyedDict()


def type_hints_of_class(cls: Type) -> Dict[str, Type]:
    """
    Get the resolved type hints of a class.

    `Annotated`, `Required`, `NotRequired`, and `ReadOnly` wrappers are removed.
    Returns an empty dict when the hints refer to names that cannot be resolved.
    The result is cached; callers must not mutate it.
    """
    hints = _TYPE_HINTS.get(cls, None)
    if hints is None:
        try:
            hints = typing_extensions.get_type_hints(cls)
        except (AttributeError, NameError):
            hints = {}
        _TYPE_HINTS[cls] = hints
    return hints


def origin_of(typ: Type) -> Type:
    if hasattr(typ, "__origin__"):
        return typ.__origin__
    return typ


"""
def _lowest_common_bases(classes):
    # Idea from https://stackoverflow.com/questions/25786566/greatest-common-superclass

    # pull first class, and start with it's bases
    gen = iter(classes)
    cls = next(gen, None)
    if cls is None:
        return set()
    common = set(cls.__mro__)

    # find set of ALL ancestor classes,
    # by intersecting MROs of all specified classes
    for cls in gen:
        common.intersection_update(cls.__mro__)

    # remove any bases which have at least one subclass also in the set,
    # as they aren't part of "minimal" set of common ancestors.
    result = common.copy()
    for cls in common:
        if cls in result:
            result.difference_update(cls.__mro__[1:])

    # return set
    return result

def infer_generic_type(value: object) -> Type:
    if isinstance(value, tuple):
        ...
"""


def unify_callable_args(
    value_types: Sequence[Type],
    recv_types: Sequence[Type],
    bindings: typing.ChainMap[object, Type],
) -> bool:
    if value_types == ... or recv_types == ...:
        return True
    if len(value_types) != len(recv_types):
        return False
    for varg, rarg in zip(value_types, recv_types):
        # note reversal here: Callable is contravariant in argument types
        if not unify(rarg, varg, bindings):
            return False
    return True


def unify_dicts(
    value_types: Optional[Dict[object, Type]],
    recv_types: Optional[Dict[object, Type]],
    bindings: typing.ChainMap[object, Type],
) -> bool:
    if value_types is None or recv_types is None:
        return False
    writes: Dict[object, Type] = {}
    sub_bindings = bindings.new_child(writes)
    for recv_key, recv_item_type in recv_types.items():
        value_item_type = value_types.pop(recv_key, None)
        if value_item_type is None:
            return False
        if not unify(value_item_type, recv_item_type, sub_bindings):
            return False
    if value_types:
        return False
    bindings.maps.insert(0, writes)
    return True


def unify(
    value_type: Type,
    recv_type: Type,
    bindings: Optional[typing.ChainMap[object, Type]] = None,
) -> bool:
    if bindings is None:
        bindings = collections.ChainMap()
    value_type = bindings.get(value_type, value_type)
    recv_type = bindings.get(recv_type, recv_type)
    if value_type is recv_type and isinstance(value_type, _TYPE_ALIAS_TYPES):
        return True
    value_type = denoted_type(value_type)
    recv_type = denoted_type(recv_type)
    if value_type == Any or recv_type == Any:
        return True

    # Unions
    if typing_inspect.is_union_type(value_type):
        for value_subtype in typing_inspect.get_args(value_type):
            writes: Dict[object, Type] = {}
            sub_bindings = bindings.new_child(writes)
            if not unify(value_subtype, recv_type, sub_bindings):
                return False
            # Right now, we just discard the bindings here.
            # In theory, we could save bindings that are unifyable across all iterations.
        return True

    # Literals
    value_literals = literal_values(value_type)
    recv_literals = literal_values(recv_type)
    if value_literals is not None:
        if recv_literals is None:
            return all(unify(type(v), recv_type, bindings) for v in value_literals)
        recv_keys = {(type(v), v) for v in recv_literals}
        return all((type(v), v) in recv_keys for v in value_literals)
    if recv_literals is not None:
        return False

    if typing_inspect.is_union_type(recv_type):
        for recv_subtype in typing_inspect.get_args(recv_type):
            writes = {}
            sub_bindings = bindings.new_child(writes)
            if unify(value_type, recv_subtype, sub_bindings):
                bindings.update(writes)
                return True
        return False

    # TypeVars
    if typing_inspect.is_typevar(recv_type):
        assert recv_type not in bindings
        bindings[recv_type] = value_type
        return True
    if typing_inspect.is_typevar(value_type):
        value_type = object  # TODO consider typevar bounds etc?
    vorigin, rorigin = origin_of(value_type), origin_of(recv_type)

    # TypedDicts
    recv_is_typeddict = typing_extensions.is_typeddict(recv_type)
    value_is_typeddict = typing_extensions.is_typeddict(value_type)
    if recv_is_typeddict or value_is_typeddict:
        if not (recv_is_typeddict and value_is_typeddict):
            return False
        recv_required_keys: frozenset = recv_type.__required_keys__
        value_required_keys: frozenset = value_type.__required_keys__  # type: ignore
        recv_fields = type_hints_of_class(recv_type)
        value_fields = type_hints_of_class(value_type)

        def filtered_dict(d: dict, fields: frozenset):
            return {k: v for (k, v) in d.items() if k in fields}

        if not unify_dicts(
            filtered_dict(value_fields, value_required_keys),
            filtered_dict(recv_fields, recv_required_keys),
            bindings,
        ):
            return False
        value_opt_keys: frozenset = value_type.__optional_keys__  # type: ignore
        common_keys = recv_type.__optional_keys__ & value_opt_keys
        return unify_dicts(
            filtered_dict(value_fields, common_keys),
            filtered_dict(recv_fields, common_keys),
            bindings,
        )

    # Tuples
    if vorigin is tuple:
        args = getattr(value_type, "__args__", (object, ...))
        if (len(args) == 2 and args[-1] == ...) or len(set(args)) <= 1:
            arg_type = args[0] if args else object
            writes = {}
            sub_bindings = bindings.new_child(writes)
            if unify(Sequence[arg_type], recv_type, sub_bindings):  # type: ignore
                bindings.update(writes)
                return True
            if args[-1] == ...:
                value_type = tuple
    if rorigin is tuple:
        args = getattr(recv_type, "__args__", (object, ...))
        if len(args) == 2 and args[-1] == ...:
            arg_type = args[0]
            writes = {}
            sub_bindings = bindings.new_child(writes)
            if unify(value_type, Sequence[arg_type], sub_bindings):  # type: ignore
                bindings.update(writes)
                return True
            value_type = tuple

    if not (isinstance(vorigin, type) and isinstance(rorigin, type)):
        return False
    if issubclass(vorigin, rorigin):

        def arg_getter(typ):
            origin = origin_of(typ)
            if not getattr(typ, "__args__", True):
                args = []
            else:
                args = list(typing_inspect.get_args(typ, evaluate=True))
            # if origin == tuple and len(args) == 2 and args[1] == ...:
            #    args = [args[0]]
            if issubclass(origin, collections.abc.Callable):
                if not args:
                    args = [..., Any]
            return args

        vargs = arg_getter(value_type)
        rargs = arg_getter(recv_type)
        if issubclass(rorigin, collections.abc.Callable):  # type: ignore
            vcallargs, vcallreturn = vargs
            rcallargs, rcallreturn = rargs
            if not unify(vcallreturn, rcallreturn, bindings):
                return False
            return unify_callable_args(vcallargs, rcallargs, bindings)
        # if one type has type arguments and the other doesn't, we unify whatever types we can:
        if len(vargs) != len(rargs):
            if len(vargs) == 0:
                vargs = [object for _ in rargs]
            else:
                return False
        for varg, targ in zip(vargs, rargs):
            if not unify(varg, targ, bindings):
                return False
        return True
    # print('Failed to unify value type ', value_type, '(origin=', vorigin, ') with recv type ', recv_type, '(origin=', rorigin, ')')
    return False


def get_bindings_from_type_arguments(pytype: Type) -> Mapping[object, type]:
    # NOTE: sadly, this won't work for builtin containers, e.g. `List[int]`
    if hasattr(pytype, "__args__"):
        args = pytype.__args__
        params = typing_inspect.get_parameters(typing_inspect.get_origin(pytype))
        if len(params) == len(args):
            return dict(zip(params, args))
    return {}


def realize(pytype: Type, bindings: Mapping[object, type]) -> object:
    """Substitute the keys of ``bindings`` (usually type variables) in ``pytype``."""
    try:
        if pytype in bindings:
            return bindings[pytype]
    except TypeError:  # unhashable
        pass
    if not hasattr(pytype, "__args__"):
        return pytype
    if typing.get_origin(pytype) is typing.Annotated:
        realized = realize(pytype.__origin__, bindings)
        return typing.Annotated[(realized, *pytype.__metadata__)]
    args = pytype.__args__  # type: ignore
    newargs: List = [realize(arg, bindings) for arg in args]
    if all(new is old for new, old in zip(newargs, args)):
        return pytype
    if typing_inspect.is_union_type(pytype):
        return Union[tuple(newargs)]  # type: ignore
    pytype_origin = origin_of(pytype)
    if pytype_origin in (
        collections.abc.Callable,
        typing.Callable,
    ):  # Callable args get flattened
        params = newargs[:-1]
        newargs = [... if params == [...] else params, newargs[-1]]
    return pytype_origin[tuple(newargs)]


def isolate_var_params(
    sig: Signature,
) -> Tuple[
    List[Parameter], Dict[str, Parameter], Optional[Parameter], Optional[Parameter]
]:
    pos_only_params: List[Parameter] = []
    keyword_params: Dict[str, Parameter] = {}
    var_positional: Optional[Parameter] = None
    var_keyword: Optional[Parameter] = None
    for name, param in sig.parameters.items():
        if param.kind == Parameter.VAR_POSITIONAL:
            var_positional = param
        elif param.kind == Parameter.VAR_KEYWORD:
            var_keyword = param
        elif param.kind == Parameter.POSITIONAL_ONLY:
            pos_only_params.append(param)
        else:
            keyword_params[name] = param
    return pos_only_params, keyword_params, var_positional, var_keyword


def intersect_signatures(
    sig1: Signature,
    sig2: Signature,
) -> Signature:
    """
    Approximate the intersection of two signatures.
    The resulting signature may be overly loose
    (matching some inputs that neither of the original signatures would match),
    but it should cover all the inputs for each original signature.

    One minor exception: All arguments that are allowed to be called as
    keyword arguments will be converted to keyword-only arguments.
    We do this to resolve the abiguity when position-or-keyword arguments
    appear in the same position but with different names.
    """
    pos1, key1, var_pos1, var_key1 = isolate_var_params(sig1)
    pos2, key2, var_pos2, var_key2 = isolate_var_params(sig2)
    is_squishy1 = var_pos1 is not None or var_key1 is not None
    is_squishy2 = var_pos2 is not None or var_key2 is not None
    out_params: Dict[str, Parameter] = {}
    for p1, p2 in zip_longest(pos1, pos2):
        if p1 is None:
            if is_squishy1:
                out_params[p2.name] = p2
        elif p2 is None:
            if is_squishy2:
                out_params[p1.name] = p1
        elif unify(p1.annotation, p2.annotation):
            out_params[p1.name] = p1
        else:
            out_params[p2.name] = p2
    for key in [
        k
        for pair in zip_longest(key1.keys(), key2.keys())
        for k in pair
        if k is not None
    ]:
        if key not in key2:
            if is_squishy2:
                out_params[key] = key1[key].replace(kind=Parameter.KEYWORD_ONLY)
            continue
        if key not in key1:
            if is_squishy1:
                out_params[key] = key2[key].replace(kind=Parameter.KEYWORD_ONLY)
            continue
        if unify(key1[key].annotation, key2[key].annotation):
            out_params[key] = key1[key].replace(kind=Parameter.KEYWORD_ONLY)
        else:
            out_params[key] = key2[key].replace(kind=Parameter.KEYWORD_ONLY)
    if var_pos1 and var_pos2:
        out_params[var_pos1.name] = var_pos1
    if var_key1 and var_key2:
        out_params[var_key1.name] = var_key1
    if unify(sig1.return_annotation, sig2.return_annotation):
        out_return_annotation = sig1.return_annotation
    else:
        out_return_annotation = sig2.return_annotation
    result = Signature(
        parameters=sorted(out_params.values(), key=lambda p: p.kind),
        return_annotation=out_return_annotation,
    )
    debug("Combined __init__ and __new__ signatures", sig1, "and", sig2, "into", result)
    return result
