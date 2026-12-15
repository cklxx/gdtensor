"""Row-major boxes and compact byte tiles for rank-local copies."""

from dataclasses import dataclass
from math import prod
from typing import SupportsInt

from .result import invalid

COPY_BATCH_BYTES = 4 << 20


def normalized_shape(shape):
    dims = tuple(map(int, shape))
    if any(dim < 0 for dim in dims):
        raise invalid("global_shape", f"negative dimension in shape {dims}")
    return dims


_CPP_BOX_MOD = None
_CPP_BOX_CHECKED = False


def _cpp_strided():
    global _CPP_BOX_MOD, _CPP_BOX_CHECKED
    if not _CPP_BOX_CHECKED:
        from ._native import bind_core_types

        _CPP_BOX_MOD = bind_core_types()
        _CPP_BOX_CHECKED = True
    return _CPP_BOX_MOD


@dataclass(frozen=True, slots=True)
class Box:
    shape: tuple[int, ...]
    lo: tuple[int, ...]
    hi: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "shape", normalized_shape(self.shape))
        object.__setattr__(self, "lo", tuple(map(int, self.lo)))
        object.__setattr__(self, "hi", tuple(map(int, self.hi)))

    @property
    def extents(self) -> tuple[int, ...]:
        return tuple(hi - lo for lo, hi in zip(self.lo, self.hi))

    @property
    def numel(self) -> int:
        return prod(max(0, extent) for extent in self.extents)

    def intersect(self, other: "Box") -> "Box | None":
        cpp = _cpp_strided()
        res = cpp.box_intersect(self, other) if cpp is not None else NotImplemented
        if res is not NotImplemented:
            return res
        lo = tuple(max(a, b) for a, b in zip(self.lo, other.lo))
        hi = tuple(min(a, b) for a, b in zip(self.hi, other.hi))
        if any(a >= b for a, b in zip(lo, hi)):
            return None
        return Box(self.shape, lo, hi)

    def byte_tiles(self, storage: "Box", itemsize: SupportsInt, offset: SupportsInt):
        """Address the same box globally and in a packed containing slot.

        Both tiles have the same iteration order and row width. The global
        shape determines the shared contiguous suffix. A packed slot can
        coalesce additional axes independently during execution.
        """
        itemsize, offset = int(itemsize), int(offset)
        global_strides = _strides(self.shape, itemsize)
        local_strides = _strides(storage.extents, itemsize)
        global_base = sum(a * step for a, step in zip(self.lo, global_strides))
        local_base = offset + sum(
            (a - b) * step for a, b, step in zip(self.lo, storage.lo, local_strides)
        )
        if not self.shape:
            return Tile(global_base, itemsize), Tile(local_base, itemsize)
        axis = len(self.shape) - 1
        while axis and self.lo[axis] == 0 and self.hi[axis] == self.shape[axis]:
            axis -= 1
        extents = self.extents
        width = extents[axis] * global_strides[axis]
        counts = extents[:axis]
        return (
            Tile(global_base, width, counts, global_strides[:axis]),
            Tile(local_base, width, counts, local_strides[:axis]),
        )


def _strides(shape, itemsize):
    steps = [itemsize] * len(shape)
    for dim in range(len(shape) - 2, -1, -1):
        steps[dim] = steps[dim + 1] * shape[dim + 1]
    return tuple(steps)


@dataclass(frozen=True, slots=True)
class Tile:
    base: int
    width: int
    counts: tuple[int, ...] = ()
    strides: tuple[int, ...] = ()

    @property
    def size(self) -> int:
        return self.width * prod(self.counts)

    @property
    def end(self) -> int:
        return (
            self.base
            + self.width
            + sum(
                (count - 1) * stride for count, stride in zip(self.counts, self.strides)
            )
        )

    def offsets(self):
        yield from _offsets(self.base, self.counts, self.strides)


def _offsets(base, counts, strides):
    if not counts:
        yield base
        return
    step = strides[0]
    offsets = range(base, base + counts[0] * step, step)
    if len(counts) == 1:
        yield from offsets
        return
    for offset in offsets:
        yield from _offsets(offset, counts[1:], strides[1:])


def tile_chunks(src, dst, limit):
    """Split equally shaped tiles into matching bounded, packed batches."""
    if src.width > limit:
        yield from _split_rows(src, dst, limit)
        return
    yield from _chunk_axes(src, dst, limit)


def _split_rows(src, dst, limit):
    for a, b in zip(src.offsets(), dst.offsets()):
        for start in range(0, src.width, limit):
            width = min(limit, src.width - start)
            yield Tile(a + start, width), Tile(b + start, width)


def _chunk_axes(src, dst, limit):
    if src.size <= limit:
        yield src, dst
        return
    n, *tail = src.counts
    tail = tuple(tail)
    s_step, *s_tail = src.strides
    d_step, *d_tail = dst.strides
    s_tail, d_tail = tuple(s_tail), tuple(d_tail)
    batch = limit // (src.width * prod(tail))
    if batch:
        for start in range(0, n, batch):
            counts = (min(batch, n - start), *tail)
            yield (
                Tile(src.base + start * s_step, src.width, counts, src.strides),
                Tile(dst.base + start * d_step, dst.width, counts, dst.strides),
            )
        return
    for start in range(n):
        yield from _chunk_axes(
            Tile(src.base + start * s_step, src.width, tail, s_tail),
            Tile(dst.base + start * d_step, dst.width, tail, d_tail),
            limit,
        )
