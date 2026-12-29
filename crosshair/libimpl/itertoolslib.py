import itertools as real_itertools

from crosshair import register_patch
from crosshair.core import realize


def _accumulate(iterable, func=None, **kw):
    return real_itertools.accumulate(
        iterable, None if func is None else lambda a, b: func(a, b), **kw
    )


def _dropwhile(predicate, iterable, /):
    return real_itertools.dropwhile(lambda x: predicate(x), iterable)


def _filterfalse(predicate, iterable, /):
    return real_itertools.filterfalse(
        None if predicate is None else lambda x: predicate(x), iterable
    )


def _groupby(iterable, key=None):
    return real_itertools.groupby(iterable, None if key is None else lambda x: key(x))


def _permutations(iterable, r=None):
    return real_itertools.permutations(iterable, realize(r))


def _starmap(function, iterable, /):
    return real_itertools.starmap(lambda *a: function(*a), iterable)


def _takewhile(predicate, iterable, /):
    return real_itertools.takewhile(lambda x: predicate(x), iterable)


def make_registrations():
    register_patch(real_itertools.accumulate, _accumulate)
    register_patch(real_itertools.dropwhile, _dropwhile)
    register_patch(real_itertools.filterfalse, _filterfalse)
    register_patch(real_itertools.groupby, _groupby)
    register_patch(real_itertools.permutations, _permutations)
    register_patch(real_itertools.starmap, _starmap)
    register_patch(real_itertools.takewhile, _takewhile)
