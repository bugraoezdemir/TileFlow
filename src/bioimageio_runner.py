from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from itertools import product
from pathlib import Path
import re
import shutil
import sys
import sysconfig
from typing import Any, Callable, Optional

import numpy as np
from ome_zarr_pyramid.core.pyramid import Pyramid
import requests
import yaml
import zarr


StatusCallback = Optional[Callable[[str], None]]
ProgressCallback = Optional[Callable[[int], None]]


_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
_OME_LIBS = _WORKSPACE_ROOT / "libs" / "ome_zarr_pyramid"
_BIOIMAGEIO_SUPPORT_ROOT = _WORKSPACE_ROOT / "src" / "bioimageio_support"
_REGISTRY_PATH = _BIOIMAGEIO_SUPPORT_ROOT / "pytorch_models.json"
_CACHE_ROOT = Path.home() / ".zoo_models"
_PYTORCH_WEIGHT_FORMATS = {"pytorch_state_dict", "torchscript"}
_HYPHA_CATALOG_URL = (
    "https://hypha.aicell.io/bioimage-io/artifacts/bioimage.io/children"
    "?pagination=true&offset=0&limit=500&stage=false"
    "&order_by=manifest.score%3E&filters=%7B%22type%22%3A%22model%22%7D"
)
_HYPHA_RDF_TEMPLATE = "https://hypha.aicell.io/bioimage-io/artifacts/{model_id}/files/rdf.yaml"

for extra_path in (_OME_LIBS,):
    extra_path_str = str(extra_path)
    if extra_path.exists() and extra_path_str not in sys.path:
        sys.path.insert(0, extra_path_str)

from .bioimageio_support.cache_models import cache_model as _cache_model_impl
from .bioimageio_support.zarr_inference_engine import ZarrInferenceEngine


_TASK_KEYWORDS = {
    "Segmentation": {
        "segmentation",
        "instance-segmentation",
        "semantic-segmentation",
        "boundary model",
        "mask",
        "cellpose",
        "stardist",
    },
    "Detection": {
        "detection",
        "object-detection",
        "detectron2",
        "bbox",
        "bounding box",
    },
    "Denoising": {
        "denoising",
        "noise2void",
        "n2v",
    },
    "Restoration": {
        "restoration",
        "deconvolution",
        "super-resolution",
        "upsampling",
    },
    "Image Translation": {
        "image translation",
        "image-to-image",
        "painting",
        "label-free to fluorescence",
        "bright-field to fluorescence",
        "brightfield to fluorescence",
    },
    "Feature Extraction": {
        "feature extraction",
        "encoder",
        "embedding",
    },
    "Classification": {
        "classification",
    },
}

_TARGET_KEYWORDS = {
    "Cell": {"cell", "cells", "live cell", "bacillus-subtilis", "epithelial"},
    "Nucleus": {"nucleus", "nuclei", "nuclear"},
    "Mitochondria": {"mitochondria", "mitochondrial"},
    "Vasculature": {"vasculature", "vascular", "vessel", "vessels", "angiogenesis"},
    "Neuron": {"neuron", "neuron", "neurite", "neurites", "axons", "connectomics"},
    "Membrane": {"membrane", "membranes"},
    "Actin": {"actin"},
    "Tubulin": {"tubulin", "microtubule", "microtubules"},
    "Plant": {"plant", "leaf", "leaves"},
    "Bacteria": {"bacteria", "bacterial", "coli", "bacillus"},
    "Organelle": {"organelle", "organelles"},
}


def _status(callback: StatusCallback, message: str) -> None:
    if callback is not None:
        callback(message)


def _progress(callback: ProgressCallback, value: int) -> None:
    if callback is not None:
        callback(value)


def _version_key(value: str) -> tuple[int, ...]:
    parts = [int(part) for part in re.findall(r"\d+", value)]
    return tuple(parts or [0])


def _normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _metadata_blob(model: dict[str, Any]) -> str:
    tag_text = " ".join(str(tag) for tag in model.get("tags", []))
    return " ".join(
        [
            _normalize_text(model.get("name")),
            _normalize_text(model.get("description")),
            _normalize_text(tag_text),
        ]
    )


def _match_categories(blob: str, mapping: dict[str, set[str]], fallback: str) -> list[str]:
    matches = []
    for label, keywords in mapping.items():
        if any(keyword in blob for keyword in keywords):
            matches.append(label)
    return matches or [fallback]


def _decorate_model_metadata(model: dict[str, Any]) -> dict[str, Any]:
    model_copy = dict(model)
    blob = _metadata_blob(model_copy)
    task_labels = _match_categories(blob, _TASK_KEYWORDS, "Other")
    target_labels = _match_categories(blob, _TARGET_KEYWORDS, "General")
    model_copy["display_name"] = str(model_copy.get("name") or model_copy.get("id") or "")
    model_copy["task_labels"] = task_labels
    model_copy["target_labels"] = target_labels
    model_copy["primary_task"] = task_labels[0]
    model_copy["primary_target"] = target_labels[0]
    return model_copy


def _manifest_identity_key(manifest: dict[str, Any]) -> str:
    weights = manifest.get("weights") or {}
    weight_parts: list[str] = []
    if isinstance(weights, dict):
        for weight_name in sorted(weights):
            weight_info = weights.get(weight_name)
            if not isinstance(weight_info, dict):
                continue

            architecture = weight_info.get("architecture")
            architecture_sha = ""
            architecture_callable = ""
            if isinstance(architecture, dict):
                architecture_sha = str(architecture.get("sha256") or "")
                architecture_callable = str(architecture.get("callable") or "")

            weight_parts.append(
                "|".join(
                    [
                        str(weight_name),
                        str(weight_info.get("sha256") or ""),
                        architecture_sha,
                        architecture_callable,
                    ]
                )
            )

    inputs = manifest.get("inputs") or []
    outputs = manifest.get("outputs") or []
    shape_signature = json.dumps(
        {
            "name": manifest.get("name") or "",
            "description": manifest.get("description") or "",
            "inputs": inputs,
            "outputs": outputs,
            "weights": weight_parts,
        },
        sort_keys=True,
        default=str,
    )
    return shape_signature


def _model_dedupe_key(model: dict[str, Any]) -> str:
    identity_key = str(model.get("identity_key") or "").strip()
    if identity_key:
        return f"identity:{identity_key}"

    return f"display:{_normalize_text(model.get('display_name') or model.get('name') or model.get('id'))}"


def _is_supported_model(model: dict[str, Any]) -> bool:
    weight_formats = {str(fmt) for fmt in model.get("weight_formats", [])}
    return (
        _version_key(str(model.get("format_version") or "0")) >= (0, 5)
        and bool(weight_formats & _PYTORCH_WEIGHT_FORMATS)
        and not bool(model.get("is_3d"))
        and int(model.get("channels_in") or 1) == 1
        and bool(model.get("compatible", True))
    )


def _cached_rdf_path(model_id: str) -> Path:
    return _CACHE_ROOT / model_id / "rdf.yaml"


def _validation_results_candidates() -> list[Path]:
    data_root = Path(sysconfig.get_path("data"))
    return [
        _WORKSPACE_ROOT / "bioimageio_validation_results.json",
        data_root / "share" / "tileflow" / "bioimageio_validation_results.json",
        Path(sys.prefix) / "share" / "tileflow" / "bioimageio_validation_results.json",
    ]


def validation_results_path() -> Path:
    for candidate in _validation_results_candidates():
        if candidate.exists():
            return candidate
    return _validation_results_candidates()[0]


def _load_validation_results() -> dict[str, Any]:
    validation_path = validation_results_path()
    if not validation_path.exists():
        return {}

    try:
        payload = json.loads(validation_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _validated_model_ids() -> set[str]:
    payload = _load_validation_results()
    models = payload.get("models", {})
    if not isinstance(models, dict):
        return set()

    validated = set()
    for model_id, result in models.items():
        if isinstance(result, dict) and result.get("status") == "passed":
            validated.add(str(model_id))
    return validated


def _cached_model_is_complete(model_id: str) -> bool:
    cached_rdf = _cached_rdf_path(model_id)
    if not cached_rdf.exists():
        return False

    try:
        rdf = yaml.safe_load(cached_rdf.read_text(encoding="utf-8")) or {}
    except Exception:
        return False

    weights = rdf.get("weights", {})
    if not isinstance(weights, dict):
        return False

    for weight_spec in weights.values():
        if not isinstance(weight_spec, dict):
            continue

        source = weight_spec.get("source")
        if isinstance(source, str) and source and not source.startswith("http"):
            if not (cached_rdf.parent / source).exists():
                return False

        architecture = weight_spec.get("architecture")
        if isinstance(architecture, dict):
            architecture_source = architecture.get("source")
            if isinstance(architecture_source, str) and architecture_source and not architecture_source.startswith("http"):
                if not (cached_rdf.parent / architecture_source).exists():
                    return False

    return True


def _channels_in_from_manifest(manifest: dict[str, Any]) -> int:
    inputs = manifest.get("inputs", [])
    if not inputs:
        return 1

    axes = inputs[0].get("axes", [])
    if isinstance(axes, str):
        shape = inputs[0].get("shape", [])
        for index, axis in enumerate(axes.lower()):
            if axis == "c" and isinstance(shape, list) and index < len(shape):
                value = shape[index]
                return int(value) if isinstance(value, int) else 1
        return 1

    for axis in axes:
        if not isinstance(axis, dict) or axis.get("type") != "channel":
            continue
        channel_names = axis.get("channel_names", [])
        if isinstance(channel_names, list) and channel_names:
            return len(channel_names)
        size = axis.get("size")
        if isinstance(size, int):
            return size
    return 1


def _is_3d_from_manifest(manifest: dict[str, Any]) -> bool:
    inputs = manifest.get("inputs", [])
    if not inputs:
        return False

    axes = inputs[0].get("axes", [])
    if isinstance(axes, str):
        return "z" in axes.lower()

    return any(
        isinstance(axis, dict) and str(axis.get("id") or "").lower() == "z"
        for axis in axes
    )


def _record_with_cache_flags(model: dict[str, Any]) -> dict[str, Any]:
    model_copy = _decorate_model_metadata(model)
    cached_rdf = _cached_rdf_path(str(model_copy["id"]))
    is_complete = _cached_model_is_complete(str(model_copy["id"]))
    model_copy["cached"] = is_complete
    model_copy["cached_rdf"] = str(cached_rdf) if is_complete else ""
    return model_copy


def _load_hypha_registry() -> list[dict[str, Any]]:
    response = requests.get(_HYPHA_CATALOG_URL, timeout=30)
    response.raise_for_status()
    payload = response.json()

    filtered = []
    for item in payload.get("items", []):
        manifest = item.get("manifest") or {}
        model_id = str(item.get("alias") or manifest.get("id") or "").strip()
        if not model_id:
            continue

        weight_formats = [
            str(weight_name)
            for weight_name, weight_info in (manifest.get("weights") or {}).items()
            if isinstance(weight_info, dict)
        ]

        model = {
            "id": model_id,
            "nickname": model_id,
            "name": manifest.get("name") or model_id,
            "description": manifest.get("description", ""),
            "tags": manifest.get("tags", []),
            "authors": manifest.get("authors", []),
            "license": manifest.get("license", ""),
            "rdf_source": _HYPHA_RDF_TEMPLATE.format(model_id=model_id),
            "format_version": str(manifest.get("format_version") or ""),
            "weight_formats": weight_formats,
            "is_3d": _is_3d_from_manifest(manifest),
            "channels_in": _channels_in_from_manifest(manifest),
            "compatible": str(item.get("staging") or "") in {"", "None"} and item.get("type") == "model",
            "download_count": int(item.get("download_count") or 0),
            "identity_key": _manifest_identity_key(manifest),
            "source": "hypha",
        }
        if _is_supported_model(model):
            filtered.append(_record_with_cache_flags(model))

    deduped: dict[str, dict[str, Any]] = {}
    for model in filtered:
        dedupe_key = _model_dedupe_key(model)
        existing = deduped.get(dedupe_key)
        if existing is None:
            deduped[dedupe_key] = model
            continue

        existing_rank = (
            1 if existing.get("cached") else 0,
            int(existing.get("download_count") or 0),
            _version_key(str(existing.get("format_version") or "0")),
        )
        candidate_rank = (
            1 if model.get("cached") else 0,
            int(model.get("download_count") or 0),
            _version_key(str(model.get("format_version") or "0")),
        )
        if candidate_rank > existing_rank:
            deduped[dedupe_key] = model

    filtered = list(deduped.values())
    filtered.sort(
        key=lambda item: (
            0 if item.get("cached") else 1,
            -int(item.get("download_count") or 0),
            str(item.get("name") or item.get("id") or ""),
        )
    )
    return filtered


def _load_registry() -> list[dict[str, Any]]:
    try:
        return _load_hypha_registry()
    except Exception:
        registry = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        models = registry.get("models", [])
        filtered = []
        for model in models:
            if not _is_supported_model(model):
                continue
            filtered.append(_record_with_cache_flags(model))

        filtered.sort(
            key=lambda item: (
                0 if item.get("cached") else 1,
                -int(item.get("download_count") or 0),
                str(item.get("name") or item.get("id") or ""),
            )
        )
        return filtered


def list_all_bioimageio_models() -> list[dict[str, Any]]:
    return _load_registry()


def list_bioimageio_models() -> list[dict[str, Any]]:
    models = _load_registry()
    validated_ids = _validated_model_ids()
    if not validated_ids:
        return models
    return [model for model in models if str(model.get("id")) in validated_ids]


def cache_bioimageio_model(model_id: str, rdf_source: str) -> dict[str, Any]:
    _cache_model_impl(model_id, rdf_source)
    for model in list_all_bioimageio_models():
        if str(model.get("id")) == model_id:
            return model

    cached_rdf = _cached_rdf_path(model_id)
    if _cached_model_is_complete(model_id):
        return _decorate_model_metadata(
            {
                "id": model_id,
                "nickname": model_id,
                "name": model_id,
                "description": "",
                "tags": [],
                "authors": [],
                "license": "",
                "rdf_source": str(cached_rdf),
                "format_version": "",
                "weight_formats": [],
                "is_3d": False,
                "channels_in": 1,
                "compatible": True,
                "cached": True,
                "cached_rdf": str(cached_rdf),
                "source": "cache",
            }
        )

    raise ValueError(f"Cached model '{model_id}' could not be resolved after download.")


@dataclass(slots=True)
class BioimageioJobConfig:
    model_id: str
    resolution_level: str
    output_path: str
    rdf_source: str = ""
    device: str = "cpu"
    time_index: int = 0
    channel_index: int = 0
    region_memory_mb: int = 512
    tile_core_size: int | None = None
    tile_halo_size: int | None = None
    halo_safety_margin: int | None = None
    threshold: float | None = None
    invert_output: bool = False
    mask_output_path: str = ""


@dataclass(slots=True)
class BioimageioJobResult:
    probability_path: str
    mask_path: str = ""


def _resolve_model_reference(config: BioimageioJobConfig) -> str:
    cached_rdf = _cached_rdf_path(config.model_id)
    if _cached_model_is_complete(config.model_id):
        return str(cached_rdf)
    if config.rdf_source:
        return config.rdf_source
    return config.model_id


def _default_mask_output_path(output_path: Path) -> Path:
    if output_path.suffix.lower() == ".zarr":
        return output_path.with_name(f"{output_path.stem}_mask.zarr")
    return output_path.with_name(f"{output_path.name}_mask")


def _iter_chunk_slices(shape: tuple[int, ...], chunks: tuple[int, ...]) -> list[tuple[slice, ...]]:
    chunk_shape = tuple(max(1, min(int(chunk), int(size))) for size, chunk in zip(shape, chunks))
    return [
        tuple(slice(start, min(start + chunk, size)) for start, chunk, size in zip(starts, chunk_shape, shape))
        for starts in product(*(range(0, int(size), int(chunk)) for size, chunk in zip(shape, chunk_shape)))
    ]


def _copy_zarr_attrs(source: Any, destination: Any) -> None:
    attrs = deepcopy(dict(source.attrs))
    if attrs:
        destination.attrs.update(attrs)


def _write_threshold_mask(
    probability_path: Path,
    mask_path: Path,
    threshold: float,
    invert_output: bool,
) -> Path:
    if mask_path.exists():
        shutil.rmtree(mask_path)

    mask_path.parent.mkdir(parents=True, exist_ok=True)

    probability_group = zarr.open_group(str(probability_path), mode="r")
    probability_array = probability_group["0"]
    mask_group = zarr.open_group(str(mask_path), mode="w")
    mask_array = mask_group.create_dataset(
        "0",
        shape=probability_array.shape,
        chunks=probability_array.chunks,
        dtype=np.uint8,
        overwrite=True,
    )

    _copy_zarr_attrs(probability_group, mask_group)
    multiscales = mask_group.attrs.get("multiscales")
    if isinstance(multiscales, list):
        for entry in multiscales:
            if isinstance(entry, dict):
                entry["name"] = mask_path.stem
        mask_group.attrs["multiscales"] = multiscales
    _copy_zarr_attrs(probability_array, mask_array)

    chunks = probability_array.chunks or probability_array.shape
    for chunk_slice in _iter_chunk_slices(tuple(probability_array.shape), tuple(chunks)):
        probabilities = np.asarray(probability_array[chunk_slice], dtype=np.float32)
        if invert_output:
            probabilities = 1.0 - probabilities
        mask_array[chunk_slice] = (probabilities >= threshold).astype(np.uint8)

    return mask_path


def run_bioimageio_job(
    input_path: str,
    config: BioimageioJobConfig,
    status_callback: StatusCallback = None,
    progress_callback: ProgressCallback = None,
) -> BioimageioJobResult:
    input_path_obj = Path(input_path)
    output_path_obj = Path(config.output_path).expanduser()
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    pyramid = Pyramid().from_zarr(str(input_path_obj))
    if config.resolution_level != pyramid.refpath:
        raise ValueError(
            "The initial BioImage.IO implementation only supports the reference resolution level. "
            f"Requested '{config.resolution_level}', available reference '{pyramid.refpath}'."
        )

    axis_order = pyramid.axis_order
    t_indices = [max(0, int(config.time_index))] if "t" in axis_order else None
    c_indices = [max(0, int(config.channel_index))] if "c" in axis_order else None

    _status(status_callback, "Preparing BioImage.IO inference...")
    _progress(progress_callback, 5)

    engine = ZarrInferenceEngine(
        model=_resolve_model_reference(config),
        device=config.device,
        region_memory_mb=max(1, int(config.region_memory_mb)),
        tile_core_size=config.tile_core_size,
        tile_halo_size=config.tile_halo_size,
        halo_safety_margin=config.halo_safety_margin,
        t_indices=t_indices,
        c_indices=c_indices,
        output_folder=output_path_obj.parent,
        progress_callback=progress_callback,
        status_callback=status_callback,
    )
    result = Path(engine.run(str(input_path_obj), output_path=str(output_path_obj)))

    mask_path = ""
    if config.threshold is not None:
        threshold_value = float(config.threshold)
        mask_output_path = (
            Path(config.mask_output_path).expanduser()
            if config.mask_output_path
            else _default_mask_output_path(result)
        )
        _status(status_callback, f"Writing thresholded mask: {mask_output_path}")
        _progress(progress_callback, 95)
        mask_path = str(
            _write_threshold_mask(
                result,
                mask_output_path,
                threshold=threshold_value,
                invert_output=bool(config.invert_output),
            )
        )

    _progress(progress_callback, 100)
    if mask_path:
        _status(status_callback, f"BioImage.IO complete: {result} (mask: {mask_path})")
    else:
        _status(status_callback, f"BioImage.IO complete: {result}")
    return BioimageioJobResult(probability_path=str(result), mask_path=mask_path)