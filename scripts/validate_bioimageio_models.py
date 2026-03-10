from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ome_zarr_pyramid.core.pyramid import Pyramid
from src.bioimageio_runner import (
    _cached_model_is_complete,
    _cached_rdf_path,
    cache_bioimageio_model,
    list_all_bioimageio_models,
    validation_results_path,
    ZarrInferenceEngine,
)


DATASET_PATH = Path(r"C:\Users\oezdemir\Desktop\output_data1\pffzarr6\nuclei.zarr")
DEVICE = "cuda"
REGION_MEMORY_MB = 512


def _extract_patch(dataset_path: Path) -> tuple[np.ndarray, list[str], dict[str, int]]:
    pyramid = Pyramid().from_zarr(str(dataset_path))
    layer = pyramid.layers[pyramid.refpath]
    axis_order = list(pyramid.axis_order)
    shape = pyramid.array_meta[pyramid.refpath]["shape"]

    slices = []
    for index, axis in enumerate(axis_order):
        if axis in ("y", "x"):
            slices.append(slice(None))
        else:
            max_index = max(0, int(shape[index]) - 1)
            slices.append(0 if max_index >= 0 else slice(None))

    patch = np.asarray(layer[tuple(slices)], dtype=np.float32)
    patch_axes = [axis for axis in axis_order if axis in ("y", "x")]

    if patch.ndim == 2:
        patch = patch[np.newaxis, ...]
        patch_axes = ["c"] + patch_axes
    elif patch.ndim == 3 and "c" not in patch_axes:
        patch = patch[np.newaxis, ...]
        patch_axes = ["c"] + patch_axes

    if patch_axes != ["c", "y", "x"]:
        axis_map = {axis: idx for idx, axis in enumerate(patch_axes)}
        patch = np.transpose(patch, [axis_map["c"], axis_map["y"], axis_map["x"]])
        patch_axes = ["c", "y", "x"]

    patch_info = {
        "channels": int(patch.shape[0]),
        "height": int(patch.shape[1]),
        "width": int(patch.shape[2]),
    }
    return patch, patch_axes, patch_info


def _validate_output_shape(output: np.ndarray, patch: np.ndarray) -> tuple[bool, str]:
    if not isinstance(output, np.ndarray):
        return False, f"unexpected output type: {type(output).__name__}"
    if output.ndim != 3:
        return False, f"unexpected output ndim: {output.ndim}"
    if tuple(output.shape[1:]) != tuple(patch.shape[1:]):
        return False, f"unexpected output spatial shape: {tuple(output.shape)}"
    if int(output.shape[0]) < 1:
        return False, "output has no channels"
    return True, ""


def _write_results(results: dict[str, dict[str, object]], patch_info: dict[str, int]) -> None:
    passed = sum(1 for item in results.values() if item.get("status") == "passed")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DATASET_PATH),
        "device": DEVICE,
        "region_memory_mb": REGION_MEMORY_MB,
        "patch": patch_info,
        "passed": passed,
        "failed": len(results) - passed,
        "models": results,
    }
    validation_results_path().write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    models = list_all_bioimageio_models()
    patch, patch_axes, patch_info = _extract_patch(DATASET_PATH)
    results: dict[str, dict[str, object]] = {}

    print(f"Validating {len(models)} BioImage.IO models against {DATASET_PATH} ...")
    print(f"Patch shape: {tuple(int(v) for v in patch.shape)} axes={patch_axes}")

    for index, model in enumerate(models, start=1):
        model_id = str(model["id"])
        display_name = str(model.get("display_name") or model.get("name") or model_id)
        print(f"[{index:02d}/{len(models):02d}] {model_id} :: {display_name}")

        result: dict[str, object] = {
            "id": model_id,
            "display_name": display_name,
            "status": "failed",
            "cached": False,
        }

        try:
            cached_info = cache_bioimageio_model(model_id, str(model.get("rdf_source") or ""))
            result["cached"] = bool(cached_info.get("cached"))
            if not _cached_model_is_complete(model_id):
                raise RuntimeError("cache incomplete after download")

            engine = ZarrInferenceEngine(
                model=str(_cached_rdf_path(model_id)),
                device=DEVICE,
                region_memory_mb=REGION_MEMORY_MB,
            )
            engine.load_model()
            output = engine._predict_patch(patch, patch_axes, engine._model_info)
            valid_output, reason = _validate_output_shape(output, patch)
            if not valid_output:
                raise RuntimeError(reason)

            result["status"] = "passed"
            result["output_shape"] = [int(v) for v in output.shape]
        except Exception as exc:
            result["error"] = str(exc)
            result["traceback"] = traceback.format_exc(limit=4)

        results[model_id] = result

        _write_results(results, patch_info)

    passed = sum(1 for item in results.values() if item.get("status") == "passed")
    _write_results(results, patch_info)
    print(f"Validation finished: {passed}/{len(results)} passed")
    print(f"Saved results to {validation_results_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())