from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Callable, Optional, cast

import dask.array as da
import numpy as np
import scipy.ndimage
import scipy.sparse
import zarr
from cellpose import models as cellpose_models
from cellpose.contrib import distributed_segmentation as cellpose_distributed_segmentation
from ome_zarr_pyramid.core.pyramid import Pyramid


StatusCallback = Optional[Callable[[str], None]]
ProgressCallback = Optional[Callable[[int], None]]


_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}
_STAGE_SEQUENCE = {"YX": 0, "ZY": 1, "ZX": 2}
_PERCENT_LINE_RE = re.compile(r"(?P<percent>\d+)%\|")
_PASS_LINE_RE = re.compile(r"running\s+(?P<stage>YX|ZY|ZX):", re.IGNORECASE)


class _SelectedZarrView:
    def __init__(self, array: zarr.Array, selection: tuple[object, ...]):
        self._array = array
        self._selection = selection
        self.shape = self._derive_shape()
        self.ndim = len(self.shape)

    def _derive_shape(self) -> tuple[int, ...]:
        shape: list[int] = []
        for size, selector in zip(self._array.shape, self._selection):
            if isinstance(selector, slice):
                start, stop, step = selector.indices(int(size))
                span = max(0, stop - start)
                length = (span + (step - 1)) // step if step > 0 else 0
                shape.append(length)
            elif isinstance(selector, int):
                continue
            else:
                raise TypeError(f"Unsupported selector type: {type(selector)!r}")
        return tuple(shape)

    def __getitem__(self, item: object) -> np.ndarray:
        normalized = self._normalize_item(item)
        source_item = self._merge_selection(normalized)
        return np.asarray(self._array[source_item])

    def _normalize_item(self, item: object) -> tuple[object, ...]:
        if item is Ellipsis:
            item = (slice(None),) * self.ndim
        elif not isinstance(item, tuple):
            item = (item,)

        parts = list(item)
        if Ellipsis in parts:
            ellipsis_index = parts.index(Ellipsis)
            fill = self.ndim - (len(parts) - 1)
            parts = parts[:ellipsis_index] + [slice(None)] * fill + parts[ellipsis_index + 1 :]

        if len(parts) < self.ndim:
            parts.extend([slice(None)] * (self.ndim - len(parts)))
        if len(parts) != self.ndim:
            raise IndexError("Invalid selection rank for selected zarr view")
        return tuple(parts)

    def _merge_selection(self, view_item: tuple[object, ...]) -> tuple[object, ...]:
        merged: list[object] = []
        view_axis = 0
        for source_axis, base_selector in enumerate(self._selection):
            source_size = int(self._array.shape[source_axis])
            if isinstance(base_selector, int):
                merged.append(base_selector)
                continue

            if not isinstance(base_selector, slice):
                raise TypeError(f"Unsupported base selector type: {type(base_selector)!r}")

            child_selector = view_item[view_axis]
            view_axis += 1

            if isinstance(child_selector, int):
                start, stop, step = base_selector.indices(source_size)
                indices = range(start, stop, step)
                merged.append(indices[child_selector])
            elif isinstance(child_selector, slice):
                start, stop, step = base_selector.indices(source_size)
                indices = range(start, stop, step)
                sub_start, sub_stop, sub_step = child_selector.indices(len(indices))
                selected = indices[sub_start:sub_stop:sub_step]
                if len(selected) == 0:
                    merged.append(slice(0, 0, 1))
                else:
                    merged.append(slice(selected[0], selected[-1] + 1, step * sub_step))
            else:
                raise TypeError(f"Unsupported child selector type: {type(child_selector)!r}")
        return tuple(merged)


def _build_cellpose_model_presets() -> list[dict[str, str]]:
    descriptions = {
        "cpsam": "Current Cellpose-SAM default model.",
    }
    presets: list[dict[str, str]] = []
    for model_name in getattr(cellpose_models, "MODEL_NAMES", ["cpsam"]):
        presets.append(
            {
                "id": str(model_name),
                "name": str(model_name),
                "description": descriptions.get(str(model_name), "Built-in Cellpose model."),
            }
        )
    return presets


CELLPOSE_MODEL_PRESETS = _build_cellpose_model_presets()


@dataclass(slots=True)
class CellposeJobConfig:
    model_name: str
    resolution_level: str
    output_path: str
    device: str = "cpu"
    volume_mode: str = "3d"
    time_index: int = 0
    channel_index: int = 0
    n_workers: int = 1
    ncpus: int = 4
    threads_per_worker: int = 1
    memory_limit: str = "16GB"
    use_processes: Optional[bool] = None
    diameter: float = 30.0
    flow_threshold: Optional[float] = None
    cellprob_threshold: Optional[float] = None
    blocksize_z: int = 64
    blocksize_y: int = 256
    blocksize_x: int = 256


def _status(callback: StatusCallback, message: str) -> None:
    if callback is not None:
        callback(message)


def _progress(callback: ProgressCallback, value: int) -> None:
    if callback is not None:
        callback(value)


def _filter_axis_values(axis_order: str, values: list[float], kept_axes: str) -> list[float]:
    axis_map = {axis: values[index] for index, axis in enumerate(axis_order)}
    return [float(axis_map[axis]) for axis in kept_axes]


def _translation_for_axes(pyramid: Pyramid, resolution_level: str, kept_axes: str) -> list[float]:
    try:
        translation = pyramid.get_translation(resolution_level)
    except Exception:
        translation = None
    if translation is None:
        return [0.0 for _ in kept_axes]
    return _filter_axis_values(pyramid.axis_order, list(translation), kept_axes)


def _build_selection(axis_order: str, config: CellposeJobConfig, shape: tuple[int, ...]) -> tuple[tuple[object, ...], str]:
    selection: list[object] = []
    kept_axes: list[str] = []
    for index, axis in enumerate(axis_order):
        if axis == "t":
            time_index = max(0, min(config.time_index, int(shape[index]) - 1))
            selection.append(time_index)
            continue
        if axis == "c":
            channel_index = max(0, min(config.channel_index, int(shape[index]) - 1))
            selection.append(channel_index)
            continue
        selection.append(slice(None))
        kept_axes.append(axis)
    kept_axes_str = "".join(kept_axes)
    if kept_axes_str not in {"yx", "zyx"}:
        raise ValueError(
            f"Selected data must reduce to yx or zyx for Cellpose; got axes '{kept_axes_str}'."
        )
    return tuple(selection), kept_axes_str


def _blocksize_for_axes(kept_axes: str, config: CellposeJobConfig, shape: tuple[int, ...]) -> tuple[int, ...]:
    requested = {
        "z": max(1, int(config.blocksize_z)),
        "y": max(1, int(config.blocksize_y)),
        "x": max(1, int(config.blocksize_x)),
    }
    return tuple(min(requested[axis], int(size)) for axis, size in zip(kept_axes, shape))


def _model_kwargs(config: CellposeJobConfig) -> dict:
    import torch

    kwargs = {
        "gpu": config.device != "cpu",
        "pretrained_model": config.model_name,
    }
    if config.device != "cpu":
        kwargs["device"] = torch.device(config.device)
    return kwargs


def _distributed_diameter(config: CellposeJobConfig) -> int:
    # cellpose.contrib.distributed_segmentation converts diameter into zarr crop
    # overlap, so it must be an integer to avoid float slice bounds.
    return max(1, int(round(float(config.diameter))))


def _patch_cellpose_distributed_stitching() -> None:
    if bool(getattr(cellpose_distributed_segmentation, "_ws_zarr_ai_patched", False)):
        return

    original_shrink_labels = cellpose_distributed_segmentation.shrink_labels
    across_block_grouping = (
        cellpose_distributed_segmentation.dask_image.ndmeasure._utils._label._across_block_label_grouping
    )

    def patched_block_face_adjacency_graph(faces: list[np.ndarray], nlabels: int):
        nlabels_int = int(nlabels)
        if not faces:
            return scipy.sparse.coo_matrix((nlabels_int + 1, nlabels_int + 1)).tocsr()

        all_mappings = []
        for face in faces:
            structure = scipy.ndimage.generate_binary_structure(face.ndim, 1)
            sl0 = tuple(slice(0, 1) if dim == 2 else slice(None) for dim in face.shape)
            sl1 = tuple(slice(1, 2) if dim == 2 else slice(None) for dim in face.shape)
            face_a = original_shrink_labels(face[sl0], 1.0)
            face_b = original_shrink_labels(face[sl1], 1.0)
            stitched_face = np.concatenate((face_a, face_b), axis=int(np.argmin(face_a.shape)))
            mapped = across_block_grouping(stitched_face, structure)
            if mapped.size:
                all_mappings.append(mapped)

        if not all_mappings:
            return scipy.sparse.coo_matrix((nlabels_int + 1, nlabels_int + 1)).tocsr()

        i, j = np.concatenate(all_mappings, axis=1)
        v = np.ones_like(i)
        return scipy.sparse.coo_matrix((v, (i, j)), shape=(nlabels_int + 1, nlabels_int + 1)).tocsr()

    cellpose_distributed_segmentation.block_face_adjacency_graph = patched_block_face_adjacency_graph
    setattr(cellpose_distributed_segmentation, "_ws_zarr_ai_patched", True)


def _eval_kwargs(kept_axes: str, scale: list[float], config: CellposeJobConfig) -> dict:
    kwargs: dict = {
        "diameter": _distributed_diameter(config),
        "channels": [0, 0],
    }
    if config.flow_threshold is not None:
        kwargs["flow_threshold"] = float(config.flow_threshold)
    if config.cellprob_threshold is not None:
        kwargs["cellprob_threshold"] = float(config.cellprob_threshold)
    if kept_axes == "zyx" and config.volume_mode != "slice-by-slice":
        kwargs["do_3D"] = True
        kwargs["z_axis"] = 0
        if len(scale) >= 2 and scale[1] > 0:
            kwargs["anisotropy"] = float(scale[0]) / float(scale[1])
    return kwargs


def _cluster_kwargs(config: CellposeJobConfig) -> dict:
    kwargs = {
        "n_workers": max(1, int(config.n_workers)),
        "ncpus": max(1, int(config.ncpus)),
        "memory_limit": str(config.memory_limit),
        "threads_per_worker": max(1, int(config.threads_per_worker)),
    }
    if config.use_processes is None:
        kwargs["processes"] = False if os.name == "nt" else True
    else:
        kwargs["processes"] = bool(config.use_processes)
    return kwargs


def _cache_key(prefix: str, payload: dict[str, Any]) -> str:
    return f"{prefix}:{json.dumps(payload, sort_keys=True, default=str)}"


def _get_cached_model(model_kwargs: dict[str, Any]) -> Any:
    from cellpose import models

    cache_key = _cache_key("model", model_kwargs)
    with _MODEL_CACHE_LOCK:
        model = _MODEL_CACHE.get(cache_key)
        if model is None:
            model = models.CellposeModel(**model_kwargs)
            _MODEL_CACHE[cache_key] = model
    return model


def _workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _latest_worker_log_dir(start_time: float) -> Optional[Path]:
    candidates = []
    for path in _workspace_root().glob("dask_worker_logs_*"):
        try:
            if path.is_dir() and path.stat().st_mtime >= start_time - 1:
                candidates.append(path)
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.stat().st_mtime)


def _distributed_progress_value(stage: Optional[str], percent: int, kept_axes: str) -> int:
    clamped = max(0, min(100, int(percent)))
    if kept_axes == "zyx":
        stage_index = _STAGE_SEQUENCE.get((stage or "").upper(), 0)
        stage_start = 25 + stage_index * 20
        return min(84, stage_start + int(round(clamped * 0.2)))
    return min(84, 25 + int(round(clamped * 0.55)))


def _monitor_distributed_progress(
    start_time: float,
    kept_axes: str,
    stop_event: threading.Event,
    status_callback: StatusCallback,
    progress_callback: ProgressCallback,
) -> threading.Thread:
    def monitor() -> None:
        worker_log_dir: Optional[Path] = None
        offsets: dict[Path, int] = {}
        current_stage: Optional[str] = None
        last_progress: Optional[int] = None
        last_status: Optional[str] = None

        while not stop_event.is_set():
            if worker_log_dir is None or not worker_log_dir.exists():
                worker_log_dir = _latest_worker_log_dir(start_time)

            if worker_log_dir is not None:
                log_files = sorted(worker_log_dir.glob("dask_worker_*.log"))
                for log_file in log_files:
                    try:
                        with log_file.open("r", encoding="utf-8", errors="ignore") as handle:
                            handle.seek(offsets.get(log_file, 0))
                            lines = handle.readlines()
                            offsets[log_file] = handle.tell()
                    except OSError:
                        continue

                    for raw_line in lines:
                        line = raw_line.strip()
                        stage_match = _PASS_LINE_RE.search(line)
                        if stage_match:
                            current_stage = stage_match.group("stage").upper()
                            if kept_axes == "zyx":
                                stage_message = f"Cellpose 3D pass {current_stage} in progress..."
                            else:
                                stage_message = "Cellpose network evaluation in progress..."
                            if stage_message != last_status:
                                _status(status_callback, stage_message)
                                last_status = stage_message

                        percent_match = _PERCENT_LINE_RE.search(line)
                        if percent_match:
                            percent = int(percent_match.group("percent"))
                            progress_value = _distributed_progress_value(current_stage, percent, kept_axes)
                            if progress_value != last_progress:
                                _progress(progress_callback, progress_value)
                                last_progress = progress_value
                            if kept_axes == "zyx" and current_stage is not None:
                                message = f"Cellpose 3D pass {current_stage}: {percent}%"
                            else:
                                message = f"Cellpose network evaluation: {percent}%"
                            if message != last_status:
                                _status(status_callback, message)
                                last_status = message

            stop_event.wait(1.0)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    return thread


def _patch_cellpose_distributed_model_cache() -> None:
    if bool(getattr(cellpose_distributed_segmentation, "_ws_zarr_ai_model_cache_patched", False)):
        return

    def patched_read_preprocess_and_segment(
        input_zarr,
        crop,
        preprocessing_steps,
        model_kwargs,
        eval_kwargs,
        worker_logs_directory,
    ):
        image = input_zarr[crop]
        for pp_step in preprocessing_steps:
            pp_step[1]["crop"] = crop
            image = pp_step[0](image, **pp_step[1])
        log_file = None
        if worker_logs_directory is not None:
            log_file = f"dask_worker_{cellpose_distributed_segmentation.distributed.get_worker().name}.log"
            log_file = Path(worker_logs_directory).joinpath(log_file)
        cellpose_distributed_segmentation.cellpose.io.logger_setup(stdout_file_replacement=log_file)
        model = _get_cached_model(model_kwargs)
        return model.eval(image, **eval_kwargs)[0].astype(np.uint32)

    cellpose_distributed_segmentation.read_preprocess_and_segment = patched_read_preprocess_and_segment
    setattr(cellpose_distributed_segmentation, "_ws_zarr_ai_model_cache_patched", True)


def _prepare_output_store(
    output_path: Path,
    kept_axes: str,
    scale: list[float],
    translation: list[float],
) -> Path:
    if output_path.exists():
        shutil.rmtree(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(str(output_path), mode="w")
    axes_meta = []
    for axis in kept_axes:
        axis_meta = {
            "name": axis,
            "type": "time" if axis == "t" else ("channel" if axis == "c" else "space"),
        }
        if axis in {"z", "y", "x"}:
            axis_meta["unit"] = "micrometer"
        axes_meta.append(axis_meta)

    coordinate_transformations = [{"type": "scale", "scale": [float(value) for value in scale]}]
    if translation:
        coordinate_transformations.append(
            {"type": "translation", "translation": [float(value) for value in translation]}
        )

    group.attrs["multiscales"] = [
        {
            "axes": axes_meta,
            "datasets": [{"path": "0", "coordinateTransformations": coordinate_transformations}],
            "name": output_path.stem,
            "version": "0.4",
        }
    ]
    return output_path / "0"


def _write_direct_labels(output_dataset_path: Path, labels: np.ndarray, chunks: tuple[int, ...]) -> None:
    output_array = zarr.open(
        str(output_dataset_path),
        mode="w",
        shape=labels.shape,
        chunks=chunks,
        dtype=np.uint32,
    )
    output_array[:] = labels.astype(np.uint32, copy=False)


def _open_output_array(output_dataset_path: Path, shape: tuple[int, ...], chunks: tuple[int, ...]) -> zarr.Array:
    return zarr.open_array(
        str(output_dataset_path),
        mode="w",
        shape=shape,
        chunks=cast(Any, chunks),
        dtype=np.uint32,
    )


def _should_use_single_block_fast_path(
    kept_axes: str,
    selected_shape: tuple[int, ...],
    blocksize: tuple[int, ...],
) -> bool:
    # The direct single-block shortcut matches the current distributed path
    # reliably for 2D runs. Keep 3D on the distributed implementation.
    return kept_axes == "yx" and selected_shape == blocksize


def _run_single_block_job(
    selected_input: _SelectedZarrView,
    output_dataset_path: Path,
    blocksize: tuple[int, ...],
    model_kwargs: dict[str, Any],
    eval_kwargs: dict[str, Any],
    status_callback: StatusCallback,
    progress_callback: ProgressCallback,
) -> None:
    _status(status_callback, "Running Cellpose directly on a single block...")
    _progress(progress_callback, 25)
    image = selected_input[tuple(slice(None) for _ in range(selected_input.ndim))]
    model = _get_cached_model(model_kwargs)
    labels = model.eval(image, **eval_kwargs)[0].astype(np.uint32)
    _write_direct_labels(output_dataset_path, labels, blocksize)
    _status(status_callback, "Cellpose output written directly from the single-block fast path.")
    _progress(progress_callback, 85)


def _run_slice_by_slice_job(
    selected_input: _SelectedZarrView,
    output_dataset_path: Path,
    selected_shape: tuple[int, ...],
    blocksize: tuple[int, ...],
    model_kwargs: dict[str, Any],
    eval_kwargs: dict[str, Any],
    status_callback: StatusCallback,
    progress_callback: ProgressCallback,
) -> None:
    if len(selected_shape) != 3:
        raise ValueError("Slice-by-slice mode requires zyx data.")

    output_chunks = (1, blocksize[1], blocksize[2])
    output_array = _open_output_array(output_dataset_path, selected_shape, output_chunks)
    model = _get_cached_model(model_kwargs)
    slice_eval_kwargs = dict(eval_kwargs)
    slice_eval_kwargs.pop("do_3D", None)
    slice_eval_kwargs.pop("z_axis", None)
    slice_eval_kwargs.pop("anisotropy", None)

    total_slices = selected_shape[0]
    next_label_offset = 0
    _status(status_callback, f"Running Cellpose slice by slice across {total_slices} z-slices...")
    _progress(progress_callback, 25)

    for slice_index in range(total_slices):
        image_2d = selected_input[(slice_index, slice(None), slice(None))]
        labels_2d = model.eval(image_2d, **slice_eval_kwargs)[0].astype(np.uint32)
        if labels_2d.size:
            nonzero_mask = labels_2d > 0
            if np.any(nonzero_mask):
                labels_2d[nonzero_mask] += np.uint32(next_label_offset)
                next_label_offset = int(labels_2d.max())
        output_array[slice_index, :, :] = labels_2d

        completed = slice_index + 1
        pct = 25 + int(round(60 * completed / max(total_slices, 1)))
        _progress(progress_callback, min(85, pct))
        _status(status_callback, f"Cellpose slice-by-slice: {completed}/{total_slices} slices")

    _status(status_callback, "Cellpose output written directly from slice-by-slice mode.")
    _progress(progress_callback, 85)


def run_cellpose_job(
    input_path: str,
    config: CellposeJobConfig,
    status_callback: StatusCallback = None,
    progress_callback: ProgressCallback = None,
) -> str:
    input_path_obj = Path(input_path)
    output_path_obj = Path(config.output_path).expanduser()
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    pyramid = Pyramid().from_zarr(str(input_path_obj))
    if config.resolution_level not in pyramid.resolution_paths:
        raise ValueError(
            f"Resolution level '{config.resolution_level}' is not present in the input pyramid."
        )

    axis_order = pyramid.axis_order
    layer_shape = tuple(int(v) for v in pyramid.array_meta[config.resolution_level]["shape"])
    selection, kept_axes = _build_selection(axis_order, config, layer_shape)
    scale = _filter_axis_values(axis_order, list(pyramid.get_scale(config.resolution_level)), kept_axes)
    translation = _translation_for_axes(pyramid, config.resolution_level, kept_axes)
    _status(status_callback, "Preparing Cellpose input array...")
    _progress(progress_callback, 5)

    layer_path = input_path_obj / config.resolution_level
    input_layer = zarr.open_array(str(layer_path), mode="r")
    selected_input = _SelectedZarrView(input_layer, selection)
    selected_shape = tuple(int(v) for v in selected_input.shape)
    blocksize = _blocksize_for_axes(kept_axes, config, selected_shape)
    output_dataset_path = _prepare_output_store(output_path_obj, kept_axes, scale, translation)
    model_kwargs = _model_kwargs(config)
    eval_kwargs = _eval_kwargs(kept_axes, scale, config)

    if kept_axes == "zyx" and config.volume_mode == "slice-by-slice":
        _run_slice_by_slice_job(
            selected_input=selected_input,
            output_dataset_path=output_dataset_path,
            selected_shape=selected_shape,
            blocksize=blocksize,
            model_kwargs=model_kwargs,
            eval_kwargs=eval_kwargs,
            status_callback=status_callback,
            progress_callback=progress_callback,
        )
        _progress(progress_callback, 100)
        _status(status_callback, f"Cellpose complete: {output_path_obj}")
        return str(output_path_obj)

    if _should_use_single_block_fast_path(kept_axes, selected_shape, blocksize):
        _run_single_block_job(
            selected_input=selected_input,
            output_dataset_path=output_dataset_path,
            blocksize=blocksize,
            model_kwargs=model_kwargs,
            eval_kwargs=eval_kwargs,
            status_callback=status_callback,
            progress_callback=progress_callback,
        )
        _progress(progress_callback, 100)
        _status(status_callback, f"Cellpose complete: {output_path_obj}")
        return str(output_path_obj)

    with TemporaryDirectory(prefix="cellpose_gui_") as temp_dir:
        cluster_kwargs = _cluster_kwargs(config)
        distributed_start_time = time.time()
        monitor_stop_event = threading.Event()
        monitor_thread = None

        _status(
            status_callback,
            f"Running Cellpose distributed on level {config.resolution_level} with blocksize {blocksize}...",
        )
        _progress(progress_callback, 25)

        _patch_cellpose_distributed_stitching()
        _patch_cellpose_distributed_model_cache()

        monitor_thread = _monitor_distributed_progress(
            start_time=distributed_start_time,
            kept_axes=kept_axes,
            stop_event=monitor_stop_event,
            status_callback=status_callback,
            progress_callback=progress_callback,
        )

        try:
            cellpose_distributed_segmentation.distributed_eval(
                input_zarr=selected_input,
                blocksize=blocksize,
                write_path=str(output_dataset_path),
                model_kwargs=model_kwargs,
                eval_kwargs=eval_kwargs,
                cluster_kwargs=cluster_kwargs,
                temporary_directory=temp_dir,
            )
        finally:
            monitor_stop_event.set()
            if monitor_thread is not None:
                monitor_thread.join(timeout=2.0)

        _status(status_callback, "Cellpose output written directly into final OME-Zarr layer.")
        _progress(progress_callback, 85)

    _progress(progress_callback, 100)
    _status(status_callback, f"Cellpose complete: {output_path_obj}")
    return str(output_path_obj)

