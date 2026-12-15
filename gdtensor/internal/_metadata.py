"""Shallow mutation checks for the mutable payload-index inputs."""

from dataclasses import fields, is_dataclass
from functools import lru_cache
from itertools import chain
from operator import attrgetter, is_

from ..tag import Box
from .dtensor import NaiveDTensor


class _UntrackedMetadata(Exception):
    pass


@lru_cache(maxsize=None)
def _field_values(cls):
    if cls is NaiveDTensor:
        # The planner uses geometry independently of the live tensor binding.
        return attrgetter("global_tensor_meta", "placements", "mesh")
    names = tuple(field.name for field in fields(cls))
    if not names:
        return lambda obj: ()
    getter = attrgetter(*names)
    if len(names) == 1:
        return lambda obj: (getter(obj),)
    return getter


class MetadataSnapshot:
    """Check each shared node once using shallow identity comparisons.

    Containers are compared in iteration order. Their children are checked
    independently, including mutable dictionary keys and the payloads of
    scalar tags. Unknown objects make the input uncacheable.
    """

    def __init__(self, *roots):
        self.roots = roots
        self._seen = set()
        self._lists = []
        self._dicts = []
        self._products = []
        self._tags = []
        todo = list(roots)
        while todo:
            todo.extend(self._remember(todo.pop()))
        self._seen.clear()

    def _remember(self, obj):
        key = id(obj)
        if key in self._seen:
            return ()
        self._seen.add(key)
        cls = type(obj)
        if cls in (str, int, bool, bytes, float, type(None)):
            return ()
        if cls is tuple:
            return obj
        if cls is list:
            self._lists.append((obj, tuple(obj)))
            return obj
        if cls is dict:
            values = tuple(chain.from_iterable(obj.items()))
            self._dicts.append((obj, values))
            return values
        if isinstance(obj, Box) and cls.__module__ == "gdtensor.tag":
            self._tags.append((obj, cls, obj.value))
            return (obj.value,)
        if cls.__module__.startswith("gdtensor.internal.") and is_dataclass(cls):
            getter = _field_values(cls)
            values = getter(obj)
            self._products.append((obj, cls, getter, values))
            return values
        raise _UntrackedMetadata

    @classmethod
    def capture(cls, *roots):
        from ._native import bind_core_types

        cpp = bind_core_types()
        if cpp is not None:
            return cpp.capture_snapshot(*roots)
        try:
            return cls(*roots)
        except (_UntrackedMetadata, AttributeError):
            return None

    def matches(self, *roots):
        try:
            return self._matches(roots)
        except AttributeError:
            return False

    def _matches(self, roots):
        return (
            all(map(is_, self.roots, roots))
            and all(
                len(obj) == len(old) and all(map(is_, obj, old))
                for obj, old in self._lists
            )
            and all(
                2 * len(obj) == len(old)
                and all(map(is_, chain.from_iterable(obj.items()), old))
                for obj, old in self._dicts
            )
            and all(
                type(obj) is cls and all(map(is_, get(obj), old))
                for obj, cls, get, old in self._products
            )
            and all(
                type(obj) is cls and obj.value is old for obj, cls, old in self._tags
            )
        )
