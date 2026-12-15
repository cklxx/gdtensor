"""Internal type binder for the C++17 accelerator."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

from .._native import get_cpp

_BOUND_CORE = False


def bind_core_types() -> Optional[Any]:
    """Bind core gdtensor data classes to the C++ extension once loaded."""
    global _BOUND_CORE
    mod = get_cpp()
    if mod is None or _BOUND_CORE:
        return mod

    import numpy as np

    from ..tag import (
        Box,
        ConcurrencyWidth,
        ConstantOne,
        NumNodes,
        NumSteps,
        TensorCount,
        WorldSize,
    )
    from . import constraints as c_mod
    from ._strided import Box as BoxStrided
    from .dtensor import (
        EMPTY,
        DTensorTable,
        GlobalTensorMeta,
        NaiveDTensor,
        NamedDTensor,
        ReshapedDTensor,
        _chunk,
    )

    if _chunk(5, 2, 0) != (0, 3):
        return None
    from .layout import (
        DisjointStorageMeshList,
        PhysicalLayoutTable,
        TensorComponentPos,
    )
    from .mesh import (
        ArrangedMesh,
        LiteralMesh,
        PermutedMesh,
        ReshapedMesh,
        Slice,
        SlicedMesh,
        SlotOuterProductMesh,
        StCacheOuterProductMesh,
    )
    from .products import Err, Ok, Partial, Replicate, Shard
    from .ranges import RangeFromComputeView, RangeFromStorageView
    from .result import (
        ERROR_TYPES,
        ConstraintViolationError,
        Fail,
        InvalidArgumentError,
        NotFoundError,
    )
    from .views import CacheDTensorsView, ComputeDTensorsView, StorageDTensorsView

    dc_classes = [
        GlobalTensorMeta,
        NaiveDTensor,
        ReshapedDTensor,
        NamedDTensor,
        DTensorTable,
        ArrangedMesh,
        LiteralMesh,
        ReshapedMesh,
        PermutedMesh,
        SlicedMesh,
        Slice,
        SlotOuterProductMesh,
        StCacheOuterProductMesh,
        DisjointStorageMeshList,
        TensorComponentPos,
        PhysicalLayoutTable,
        Shard,
        Replicate,
        Partial,
        Ok,
        Err,
        ComputeDTensorsView,
        StorageDTensorsView,
        CacheDTensorsView,
        RangeFromComputeView,
        RangeFromStorageView,
        *ERROR_TYPES,
    ]

    dc_fields: dict[type, tuple[str, ...]] = {}
    default_cc: dict[type, Any] = {}
    for cls in dc_classes:
        default_cc[cls] = cls.__dict__.get("check_constraints")
        if cls is NaiveDTensor:
            # MetadataSnapshot intentionally ignores live torch_d_tensor handle.
            dc_fields[cls] = ("global_tensor_meta", "placements", "mesh")
        else:
            dc_fields[cls] = tuple(f.name for f in dataclasses.fields(cls))

    extra_hooks: dict[type, Any] = {
        PhysicalLayoutTable: c_mod._layout,
        DisjointStorageMeshList: c_mod._list,
        NaiveDTensor: c_mod._naive,
    }
    dt_vmap_cls: Any = None
    try:
        from ..builder import DTensorsViewMapCore

        dt_vmap_cls = DTensorsViewMapCore
        dc_fields[dt_vmap_cls] = tuple(f.name for f in dataclasses.fields(dt_vmap_cls))
        default_cc[dt_vmap_cls] = dt_vmap_cls.__dict__.get("check_constraints")
    except Exception:
        dt_vmap_cls = None

    for extra_name, extra_fn in c_mod._EXTRA.items():
        if extra_name == "CacheDTensorsView":
            extra_hooks[CacheDTensorsView] = extra_fn
        elif extra_name == "DTensorsViewMapCore" and dt_vmap_cls is not None:
            extra_hooks[dt_vmap_cls] = extra_fn

    mod.bind_types(
        {
            "Box": Box,
            "ConstantOne": ConstantOne,
            "TensorCount": TensorCount,
            "WorldSize": WorldSize,
            "NumSteps": NumSteps,
            "NumNodes": NumNodes,
            "ConcurrencyWidth": ConcurrencyWidth,
            "ArrangedMesh": ArrangedMesh,
            "LiteralMesh": LiteralMesh,
            "ReshapedMesh": ReshapedMesh,
            "PermutedMesh": PermutedMesh,
            "SlicedMesh": SlicedMesh,
            "Slice": Slice,
            "SlotOuterProductMesh": SlotOuterProductMesh,
            "DisjointStorageMeshList": DisjointStorageMeshList,
            "TensorComponentPos": TensorComponentPos,
            "PhysicalLayoutTable": PhysicalLayoutTable,
            "GlobalTensorMeta": GlobalTensorMeta,
            "NaiveDTensor": NaiveDTensor,
            "ReshapedDTensor": ReshapedDTensor,
            "NamedDTensor": NamedDTensor,
            "DTensorTable": DTensorTable,
            "Shard": Shard,
            "Replicate": Replicate,
            "Partial": Partial,
            "Ok": Ok,
            "Err": Err,
            "ComputeDTensorsView": ComputeDTensorsView,
            "StorageDTensorsView": StorageDTensorsView,
            "CacheDTensorsView": CacheDTensorsView,
            "RangeFromComputeView": RangeFromComputeView,
            "RangeFromStorageView": RangeFromStorageView,
            "DTensorsViewMapCore": dt_vmap_cls,
            "Fail": Fail,
            "ConstraintViolationError": ConstraintViolationError,
            "InvalidArgumentError": InvalidArgumentError,
            "NotFoundError": NotFoundError,
            "BoxStrided": BoxStrided,
            "np_ndarray": np.ndarray,
            "np_int64": np.int64,
            "empty_iv": EMPTY,
            "ok_none": Ok(None),
            "_dc_fields": dc_fields,
            "_default_cc": default_cc,
            "_tag_types": (
                ConstantOne,
                TensorCount,
                WorldSize,
                NumSteps,
                NumNodes,
                ConcurrencyWidth,
            ),
            "_error_types": ERROR_TYPES,
            "_extra_hooks": extra_hooks,
        }
    )
    _BOUND_CORE = True
    return mod
