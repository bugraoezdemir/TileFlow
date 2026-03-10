"""
ZarrInferenceEngine
===================
A clean, standalone inference backend for running BioImage.IO models on
OME-Zarr pyramids.  Handles all the tricky axis/dimension bookkeeping:

  - 2D model on 3D data  → run per Z-slice (optionally restricted via z_range)
  - 3D model on 2D data  → ValueError (explicit)
  - extra T / C axes     → iterate automatically (or restrict via t_indices /
                           c_indices); channel-count mismatch → ValueError
  - model with channels_in > 1 but data has fewer → ValueError

Usage
-----
    engine = ZarrInferenceEngine(
        model="placid-llama",
        device="cuda",
        output_folder=r"C:/out",
    )
    out_path = engine.run(r"C:/data/nuclei.zarr")
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import zarr

# ── ome_zarr_pyramid is in libs/ — ensure importable ─────────────────────────
_LIBS = Path(__file__).resolve().parents[2] / "libs" / "ome_zarr_pyramid"
if str(_LIBS) not in sys.path:
    sys.path.insert(0, str(_LIBS))

from ome_zarr_pyramid.core.pyramid import Pyramid

from .inference_pipeline import (
    _analyze_model_metadata,
    _pad_to_tile_constraints,
)


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _calc_region_size(region_memory_mb: int, dtype_itemsize: int, is_3d: bool) -> int:
    """Voxels-per-axis region size derived from a memory budget."""
    bytes_budget = region_memory_mb * 1024 * 1024
    total_voxels = bytes_budget / dtype_itemsize
    if is_3d:
        size = int(round(total_voxels ** (1 / 3)))
    else:
        size = int(round(total_voxels ** (1 / 2)))
    return max(32, size)


def _effective_tile_size(
    actual_size: int,
    axis: str,
    model_info: dict,
    target_size: int,
    min_size: int = 1,
) -> int:
    """Choose a valid tile size near the target while honoring a minimum usable size."""
    fixed = model_info.get('fixed_tile_size', {})
    min_t = model_info.get('min_tile_size', {})
    step_t = model_info.get('tile_step', {})

    if axis in fixed:
        return fixed[axis] if actual_size > fixed[axis] else actual_size

    cap = max(1, min(actual_size, target_size))
    if axis in min_t:
        mn = min_t[axis]
        stp = step_t.get(axis, mn) or mn
        if cap <= mn:
            chosen = mn
        else:
            chosen = mn + ((cap - mn) // stp) * stp

        if chosen >= min_size:
            return chosen

        if actual_size <= min_size:
            return actual_size

        if min_size <= mn:
            return mn

        return min(actual_size, mn + math.ceil((min_size - mn) / stp) * stp)

    return min(actual_size, max(cap, min_size))


def _reorder_to(arr: np.ndarray, src_axes: List[str], dst_axes: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Reorder / add / remove axes so that arr matches dst_axes.
    - Extra src axes of size 1 are squeezed away.
    - Missing dst axes are expanded at the position they appear in dst_axes.
    Returns (reordered_arr, actual_axes_after).
    """
    cur = list(src_axes)
    data = arr

    # Remove axes that are in cur but not in dst (only if size == 1)
    for ax in list(cur):
        if ax not in dst_axes:
            idx = cur.index(ax)
            if data.shape[idx] == 1:
                data = np.squeeze(data, axis=idx)
                cur.pop(idx)
            # if size > 1 and axis not in dst: caller must handle (e.g. take first)

    # Add axes that are in dst but not in cur
    for ax in dst_axes:
        if ax not in cur:
            pos = min(dst_axes.index(ax), data.ndim)
            data = np.expand_dims(data, axis=pos)
            cur.insert(pos, ax)

    # Permute to match dst order
    if cur != dst_axes and set(cur) == set(dst_axes):
        perm = [cur.index(a) for a in dst_axes]
        data = np.transpose(data, perm)
        cur = list(dst_axes)

    return data, cur


def _extract_output_array(pred_sample, out_axes_no_batch: List[str]) -> np.ndarray:
    """Pull the first output tensor from a bioimageio predict result."""
    out_key = list(pred_sample.members.keys())[0]
    out_tensor = pred_sample.members[out_key]
    out_arr = np.array(out_tensor.data, dtype=np.float32)
    # Squeeze leading batch dim if present
    if out_arr.ndim == len(out_axes_no_batch) + 1:
        out_arr = out_arr[0]
    return out_arr, list(out_tensor.dims)


def _axis_output_size(input_size: int, axis: str, model_info: dict) -> int:
    """Estimate output size for one axis from model metadata."""
    scale = float(model_info.get('output_scale', {}).get(axis, 1.0))
    offset = float(model_info.get('output_offset', {}).get(axis, 0.0))
    return max(1, int(round(scale * input_size + offset)))


def _input_halo_size(axis: str, model_info: dict) -> int:
    """Convert output-space halo width into the input-space width needed for context."""
    halo_out = max(0, int(model_info.get('halos', {}).get(axis, 0)))
    scale = float(model_info.get('output_scale', {}).get(axis, 1.0))
    if halo_out <= 0:
        return 0
    if scale <= 0:
        return halo_out
    return int(math.ceil(halo_out / scale))


def _effective_input_halo_size(
    axis: str,
    model_info: dict,
    tile_size: int,
    patch_size: int,
    halo_safety_margin: Optional[int],
) -> int:
    """Return a conservative input-space halo for manual v0.4 tiling.

    Some v0.4 models expose halos that are too optimistic for seam-free
    stitching. For axes that are actually tiled, widen the effective halo by a
    small safety margin while keeping the tile size fixed.
    """
    halo_in = _input_halo_size(axis, model_info)
    if patch_size <= tile_size:
        return halo_in

    if halo_safety_margin is None:
        step = int(model_info.get('tile_step', {}).get(axis, 0) or 0)
        halo_out = int(model_info.get('halos', {}).get(axis, 0) or 0)
        safety_out = step // 2 if step > 0 else max(1, halo_out // 2)
    else:
        safety_out = max(0, int(halo_safety_margin))

    if safety_out <= 0:
        return halo_in

    scale = float(model_info.get('output_scale', {}).get(axis, 1.0))
    safety_in = safety_out if scale <= 0 else int(math.ceil(safety_out / scale))
    max_halo = max(0, (tile_size - 1) // 2)
    return min(max_halo, halo_in + safety_in)


def _map_interval(start: int, end: int, input_size: int, output_size: int) -> Tuple[int, int]:
    """Map an input interval onto output coordinates using proportional endpoints."""
    if output_size <= 0 or end <= start:
        return 0, 0
    if input_size <= 0:
        return 0, output_size

    start = max(0, min(start, input_size))
    end = max(start, min(end, input_size))
    out_start = int(round(output_size * (start / input_size)))
    out_end = int(round(output_size * (end / input_size)))
    out_start = max(0, min(out_start, output_size))
    out_end = max(out_start, min(out_end, output_size))
    return out_start, out_end


def _transpose_to_axes(arr: np.ndarray, cur_axes: List[str], dst_axes: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Transpose an array to the destination axis order when both contain the same axes."""
    if cur_axes != dst_axes and set(cur_axes) == set(dst_axes):
        perm = [cur_axes.index(ax) for ax in dst_axes]
        arr = np.transpose(arr, perm)
        cur_axes = list(dst_axes)
    return arr, cur_axes


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class ZarrInferenceEngine:
    """
    Run a BioImage.IO model on any OME-Zarr file.

    Parameters
    ----------
    model : str | Path
        BioImage.IO nickname (e.g. ``"placid-llama"``) or path to a local
        ``rdf.yaml`` file.
    device : str
        Compute device: ``"cuda"``, ``"cpu"``, or ``"mps"``.
    region_memory_mb : int
        Memory budget (MB) per prediction block.  Controls the
        ``blocksize_parameter`` passed to bioimageio.
    z_range : tuple(int, int) | None
        Inclusive (start, end) z-slice range for 2D-model-on-3D-data mode.
        ``None`` → all z slices.
    t_indices : list[int] | None
        Time-frame indices to process.  ``None`` → all frames.
    c_indices : list[int] | None
        Channel indices.
        - If the model expects **1 channel**: iterate in these channels
          separately and concatenate outputs along c.
        - If the model expects **N channels**: use this list to *select* which
          input channels to feed to the model (must have exactly N elements,
          or ``None`` to use channels 0..N-1).
        ``None`` → default behaviour described above.
    output_folder : str | Path
        Directory where output ``.zarr`` files are written.
    progress_callback : callable | None
        Called with an int 0-100 to report progress.
    status_callback : callable | None
        Called with a str status message.
    """

    # Cache loaded pipelines keyed by (model_id, device) so a second
    # ``ZarrInferenceEngine`` for the same model skips re-loading weights.
    _pipeline_cache: Dict[Tuple[str, str], object] = {}
    _pipeline_no_preprocessing_cache: Dict[Tuple[str, str], object] = {}
    _model_cache:    Dict[str, object]              = {}

    def __init__(
        self,
        model: Union[str, Path],
        device: str = "cuda",
        region_memory_mb: int = 512,
        tile_core_size: Optional[int] = None,
        tile_halo_size: Optional[int] = None,
        halo_safety_margin: Optional[int] = None,
        z_range: Optional[Tuple[int, int]] = None,
        t_indices: Optional[List[int]] = None,
        c_indices: Optional[List[int]] = None,
        output_folder: Union[str, Path] = ".",
        num_workers: int = 4,
        progress_callback=None,
        status_callback=None,
    ):
        self.model_ref       = model
        self.device          = self._resolve_device(device)
        self.region_memory_mb = max(1, int(region_memory_mb))
        self.tile_core_size  = None if tile_core_size is None else max(1, int(tile_core_size))
        self.tile_halo_size  = None if tile_halo_size is None else max(0, int(tile_halo_size))
        self.halo_safety_margin = halo_safety_margin
        self.z_range         = z_range
        self.t_indices       = t_indices
        self.c_indices       = c_indices
        self.output_folder   = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self._num_workers    = max(1, int(num_workers))
        self.progress_callback = progress_callback
        self.status_callback   = status_callback

        # Set after load_model()
        self._model_desc  = None
        self._pipeline    = None
        self._pipeline_no_preprocessing = None
        self._model_info  = None
        self._model_id    = None   # string key used for cache
        self._global_preprocessing_plan = None

    # ── device helper ─────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        import torch
        if device == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            print("[ZarrInferenceEngine] CUDA not available, falling back to CPU.")
            return "cpu"
        if device == "mps":
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            print("[ZarrInferenceEngine] MPS not available, falling back to CPU.")
            return "cpu"
        return "cpu"

    # ── model loading ─────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """
        Load the model description and create the prediction pipeline.
        Called lazily by :meth:`run` if not already loaded.

        Loading strategy (v0.5 preferred):
          • If ``model_ref`` is an explicit path to an existing file/directory,
            load it directly — the user's choice is respected.
          • Otherwise (nickname or URL) always try the remote registry first so
            that v0.5 is obtained when available.  The local zoo-cache
            ``~/.zoo_models/<nickname>/rdf.yaml`` is used *only* when the
            remote is unreachable, and a warning is logged when that fallback
            is v0.4.
        """
        from bioimageio.core import load_description, create_prediction_pipeline
        from bioimageio.spec.model import v0_4 as _v04
        from bioimageio.spec.model.v0_4 import ScaleLinearDescr as _ScaleLinearDescr

        model_ref = self.model_ref
        model_key = str(model_ref)

        self._log(f"Loading model '{model_key}' …")

        if model_key not in ZarrInferenceEngine._model_cache:
            direct_path = Path(str(model_ref))
            if direct_path.exists():
                # User pointed at a local file/directory — use it as-is.
                desc = load_description(direct_path, perform_io_checks=False)
                self._log("  Loaded from explicit local path.")
            else:
                # Nickname / URL: try remote first to get v0.5 when available.
                zoo = Path.home() / ".zoo_models" / str(model_ref) / "rdf.yaml"
                try:
                    desc = load_description(model_key)
                    ver = getattr(desc, 'format_version', '?')
                    self._log(f"  Loaded from remote (format_version={ver}).")
                except Exception as remote_err:
                    # Remote unavailable — fall back to local zoo cache if present.
                    if zoo.exists():
                        self._log(
                            f"  Remote unavailable ({remote_err}); "
                            "falling back to local zoo cache."
                        )
                        desc = load_description(zoo, perform_io_checks=False)
                        if isinstance(desc, _v04.ModelDescr):
                            self._log(
                                "  WARNING: local cache is v0.4.  "
                                "Delete ~/.zoo_models and retry when online "
                                "to get the v0.5 version."
                            )
                    else:
                        raise

            ZarrInferenceEngine._model_cache[model_key] = desc
        else:
            desc = ZarrInferenceEngine._model_cache[model_key]

        self._model_desc = desc
        self._model_id   = model_key
        self._model_info = _analyze_model_metadata(desc)
        self._global_preprocessing_plan = self._build_global_preprocessing_plan(desc)
        self._log(
            f"  axes_in={self._model_info['input_axes']}  "
            f"axes_out={self._model_info['output_axes']}  "
            f"3D={self._model_info['is_3d']}  "
            f"c_in={self._model_info['channels_in']}  "
            f"c_out={self._model_info['channels_out']}"
        )

        # Create / reuse prediction pipeline
        cache_key = (model_key, self.device)
        if cache_key not in ZarrInferenceEngine._pipeline_cache:
            self._log(f"  Creating prediction pipeline on {self.device} …")
            self._apply_runtime_compatibility_shims()
            # bioimageio.core ≤0.9 raises NotImplementedError for v0.4
            # scale_linear when axes≠None, even when gain/offset are uniform
            # scalars (semantically identical to axes=None).  Patch in-place.
            if isinstance(desc, _v04.ModelDescr):
                for _inp in desc.inputs:
                    for _step in _inp.preprocessing:
                        if (
                            isinstance(_step, _ScaleLinearDescr)
                            and _step.kwargs.axes is not None
                            and isinstance(_step.kwargs.gain, (int, float))
                            and isinstance(_step.kwargs.offset, (int, float))
                        ):
                            _step.kwargs.axes = None
                            self._log(
                                f"  Patched v0.4 scale_linear: stripped 'axes' "
                                f"(gain={_step.kwargs.gain}, offset={_step.kwargs.offset})"
                            )
            pipeline = create_prediction_pipeline(desc, devices=[self.device])
            ZarrInferenceEngine._pipeline_cache[cache_key] = pipeline
        else:
            self._log("  Reusing cached pipeline.")

        self._pipeline = ZarrInferenceEngine._pipeline_cache[cache_key]

        if isinstance(desc, _v04.ModelDescr) and self._global_preprocessing_plan:
            if cache_key not in ZarrInferenceEngine._pipeline_no_preprocessing_cache:
                self._log("  Creating no-preprocessing prediction pipeline …")
                saved_preprocessing = [list(inp.preprocessing) for inp in desc.inputs]
                try:
                    for inp in desc.inputs:
                        inp.preprocessing = []
                    pipeline_no_pre = create_prediction_pipeline(desc, devices=[self.device])
                finally:
                    for inp, steps in zip(desc.inputs, saved_preprocessing):
                        inp.preprocessing = steps
                ZarrInferenceEngine._pipeline_no_preprocessing_cache[cache_key] = pipeline_no_pre
            else:
                self._log("  Reusing cached no-preprocessing pipeline.")

            self._pipeline_no_preprocessing = ZarrInferenceEngine._pipeline_no_preprocessing_cache[cache_key]
        else:
            self._pipeline_no_preprocessing = None

    def _apply_runtime_compatibility_shims(self) -> None:
        """Patch small third-party API drifts that block otherwise valid models."""
        try:
            import bioimageio.spec.model.v0_5 as _v05_model
            from bioimageio.spec._internal.io import FileDescr as _FileDescr

            if not hasattr(_v05_model, 'EnvironmentFileDescr'):
                _v05_model.EnvironmentFileDescr = _FileDescr
        except Exception:
            pass

    # ── public run ────────────────────────────────────────────────────────────

    def run(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Run inference on *input_path* (OME-Zarr directory) and write the
        result to *output_path* (or auto-derive from output_folder).

        Returns the path of the written output zarr.
        """
        input_path = Path(input_path)
        if output_path is None:
            stem = input_path.stem.replace(".ome", "")
            model_tag = Path(str(self.model_ref)).stem
            output_path = self.output_folder / f"{stem}__{model_tag}__result.zarr"
        output_path = Path(output_path)

        t0 = time.time()
        self._log(f"\n{'='*60}")
        self._log(f"Input : {input_path}")
        self._log(f"Output: {output_path}")

        # ── 1. Load model (lazy) ───────────────────────────────────────────
        if self._pipeline is None:
            self.load_model()

        # ── 2. Open input pyramid ─────────────────────────────────────────
        pyr = Pyramid()
        pyr.from_zarr(str(input_path))
        mi    = self._model_info
        ax    = pyr.axis_order                           # e.g. "tczyx"
        ax_map: Dict[str, int] = {c: i for i, c in enumerate(ax)}
        data_arr = pyr.refarray                          # finest resolution
        shape    = data_arr.shape
        ndim     = len(shape)

        self._log(f"  Data axes={ax}  shape={shape}  device={self.device}")

        # ── 3. Validate compatibility ─────────────────────────────────────
        self._validate(mi, ax_map, shape)

        # ── 4. Build iteration plan ───────────────────────────────────────
        t_indices, c_indices, z_indices = self._build_iteration_plan(mi, ax_map, shape)

        # ── 5. Compute output shape & allocate output zarr ────────────────
        out_shape, out_axes = self._compute_output_shape(
            mi, ax_map, shape, t_indices, c_indices, z_indices, ax
        )
        self._log(f"  Output shape={out_shape}  axes={out_axes}")

        out_store  = zarr.open(str(output_path), mode="w")
        out_arr    = out_store.create_dataset(
            "0",
            shape=tuple(out_shape),
            chunks=self._suggest_chunks(out_shape, len(out_axes)),
            dtype=np.float32,
            overwrite=True,
        )

        # ── 6. Run inference ──────────────────────────────────────────────
        total_slices = (
            max(1, len(t_indices)) *
            max(1, len(c_indices) if mi['channels_in'] == 1 else 1) *
            max(1, len(z_indices))
        )
        done = 0

        # Outer loop: timepoints
        for ti, t_out in self._enum_or_once(t_indices):
            # Middle loop: channels (only iterated when channels_in == 1)
            for ci, c_out in self._enum_or_once(
                c_indices if mi['channels_in'] == 1 else []
            ):
                # Inner loop: z slices (only when 2D model on 3D data)
                for zi, z_out in self._enum_or_once(z_indices):
                    self._log(
                        f"  [{done+1}/{total_slices}] t={ti} c={ci} z={zi}",
                        end="\r",
                    )

                    # Build input slice
                    slc = self._build_read_slice(
                        ax_map, ndim, ti, ci if mi['channels_in'] == 1 else None,
                        zi, mi
                    )
                    if any(isinstance(s, list) for s in slc):
                        patch = np.asarray(data_arr.oindex[tuple(slc)], dtype=np.float32)
                    else:
                        patch = np.array(data_arr[tuple(slc)], dtype=np.float32)

                    # Derive axis labels: dims collapsed by integer index are excluded
                    patch_axes = [
                        ch for ch, di in sorted(ax_map.items(), key=lambda kv: kv[1])
                        if not isinstance(slc[di], int)
                    ][:patch.ndim]

                    # Run prediction
                    pred_patch = self._predict_patch(patch, patch_axes, mi)

                    # Write to output
                    wr_slc = self._build_write_slice(
                        out_axes, t_out, c_out if mi['channels_in'] == 1 else None,
                        z_out, mi['channels_out'], pred_patch.shape, out_shape
                    )
                    out_arr[tuple(wr_slc)] = pred_patch
                    done += 1
                    if self.progress_callback:
                        self.progress_callback(int(100 * done / total_slices))

        # ── 7. Write OME-Zarr metadata ────────────────────────────────────
        self._write_ome_metadata(out_store, out_axes, pyr)

        elapsed = time.time() - t0
        self._log(f"\nDone in {elapsed:.1f}s  →  {output_path}")
        return output_path

    # ── validation ────────────────────────────────────────────────────────────

    def _validate(
        self,
        mi: dict,
        ax_map: Dict[str, int],
        shape: tuple,
    ) -> None:
        """Raise ValueError for incompatible model/data combinations."""
        # 3D model on 2D data
        if mi['is_3d'] and 'z' not in ax_map:
            raise ValueError(
                f"Model '{self.model_ref}' requires 3D input (has z-axis) "
                f"but the data has no Z axis (axes: {''.join(ax_map)})."
            )

        # Channel count check
        c_in = mi['channels_in']
        data_c = shape[ax_map['c']] if 'c' in ax_map else 1

        if c_in > 1:
            # Model consumes multiple channels at once
            wanted = len(self.c_indices) if self.c_indices else data_c
            if wanted < c_in:
                raise ValueError(
                    f"Model '{self.model_ref}' requires {c_in} input channels "
                    f"but only {wanted} channel(s) are available. "
                    f"This model cannot run on data with fewer channels."
                )

    # ── iteration plan ────────────────────────────────────────────────────────

    def _build_iteration_plan(
        self,
        mi: dict,
        ax_map: Dict[str, int],
        shape: tuple,
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Returns (t_indices, c_indices, z_indices).
        An empty list means "no iteration along this axis"
        (i.e. the axis is fully consumed by the model or not present).
        """
        # T indices
        if 't' in ax_map:
            T = shape[ax_map['t']]
            t_indices = list(self.t_indices) if self.t_indices is not None else list(range(T))
        else:
            t_indices = []

        # C indices — only iterate when model takes 1 channel at a time
        if 'c' in ax_map and mi['channels_in'] == 1:
            C = shape[ax_map['c']]
            c_indices = list(self.c_indices) if self.c_indices is not None else list(range(C))
        else:
            c_indices = []

        # Z indices — only iterate when model is 2D but data is 3D
        if 'z' in ax_map and not mi['is_3d']:
            Z = shape[ax_map['z']]
            if self.z_range is not None:
                zs, ze = self.z_range
                z_indices = list(range(max(0, zs), min(Z, ze + 1)))
            else:
                z_indices = list(range(Z))
        else:
            z_indices = []

        return t_indices, c_indices, z_indices

    # ── output shape ─────────────────────────────────────────────────────────

    def _compute_output_shape(
        self,
        mi: dict,
        ax_map: Dict[str, int],
        in_shape: tuple,
        t_indices: List[int],
        c_indices: List[int],
        z_indices: List[int],
        in_ax: str,
    ) -> Tuple[List[int], List[str]]:
        """
        Returns (shape_list, axes_list) for the output zarr dataset.
        Output always has order: [t], [c], [z], y, x
        """
        out_shape: List[int] = []
        out_axes:  List[str] = []

        # T
        if t_indices:
            out_shape.append(len(t_indices))
            out_axes.append('t')

        # C  — always present (may expand when iterating channels)
        if c_indices:
            # channels_in == 1: iterating each channel → c_out per input channel
            out_shape.append(len(c_indices) * mi['channels_out'])
        else:
            out_shape.append(mi['channels_out'])
        out_axes.append('c')

        # Z
        if z_indices:
            out_shape.append(len(z_indices))
            out_axes.append('z')
        elif 'z' in ax_map and mi['is_3d']:
            # 3D model consumes all z
            out_shape.append(in_shape[ax_map['z']])
            out_axes.append('z')

        # Y, X — inherited from input
        for sp in ('y', 'x'):
            if sp in ax_map:
                out_shape.append(in_shape[ax_map[sp]])
                out_axes.append(sp)

        return out_shape, out_axes

    # ── slice builders ────────────────────────────────────────────────────────

    def _build_read_slice(
        self,
        ax_map: Dict[str, int],
        ndim: int,
        t_idx: Optional[int],
        c_idx: Optional[int],
        z_idx: Optional[int],
        mi: dict,
    ) -> List:
        """Build the index tuple to read a single patch from the input array."""
        slc = [slice(None)] * ndim
        if t_idx is not None and 't' in ax_map:
            slc[ax_map['t']] = t_idx
        if c_idx is not None and 'c' in ax_map:
            slc[ax_map['c']] = c_idx
        elif 'c' in ax_map and mi['channels_in'] > 1:
            # Feed the first channels_in channels (or c_indices selection)
            c_in = mi['channels_in']
            if self.c_indices is not None:
                ch_sel = self.c_indices[:c_in]
            else:
                ch_sel = list(range(c_in))
            slc[ax_map['c']] = ch_sel  # fancy indexing handled below
        if z_idx is not None and 'z' in ax_map:
            slc[ax_map['z']] = z_idx
        return slc

    def _build_write_slice(
        self,
        out_axes: List[str],
        t_out: Optional[int],
        c_out: Optional[int],
        z_out: Optional[int],
        c_out_count: int,
        pred_shape: tuple,
        out_shape: List[int],
    ) -> List:
        """Build the index tuple to write a prediction patch into the output array."""
        ndim_out = len(out_axes)
        slc = [slice(None)] * ndim_out

        if t_out is not None and 't' in out_axes:
            slc[out_axes.index('t')] = t_out
        if c_out is not None and 'c' in out_axes:
            # c_out is the *input* channel iteration index; output occupies
            # a block of c_out_count channels at offset c_out * c_out_count
            c_dim = out_axes.index('c')
            slc[c_dim] = slice(c_out * c_out_count, (c_out + 1) * c_out_count)
        if z_out is not None and 'z' in out_axes:
            slc[out_axes.index('z')] = z_out

        return slc

    # ── prediction core ───────────────────────────────────────────────────────

    def _predict_patch(
        self,
        patch: np.ndarray,
        patch_axes: List[str],
        mi: dict,
    ) -> np.ndarray:
        """
        Run inference on a single spatial patch and return ``(c_out, [z,] y, x)``.

        Two code paths, chosen by model format version:

        v0.4 models (axes declared as a plain string, e.g. ``'bcyx'``):
            ``predict_sample_without_blocking`` with manual spatial tiling.
            Each sub-tile is padded to the model's required size, inferred,
            then the output is cropped and assembled.  Pre-processing is
            applied to each sub-tile independently (same as the original
            inference pipeline behaviour).

        v0.5 models (axes declared as structured objects):
            ``predict_sample_with_blocking(ns=…)`` — normalises the entire patch
            *globally* first, then internally tiles with model-specified halos and
            reassembles seamlessly.  This eliminates the per-tile normalisation
            boundary artefacts.  A batch axis (size 1) is required by the v0.5
            preprocessing chain.
        """
        from itertools import product

        from bioimageio.core import Tensor as BioTensor
        from bioimageio.core.sample import Sample
        from bioimageio.spec.model.v0_5 import TensorId as MemberId

        # Detect model format: v0.4 has axes as a plain string ('bcyx'),
        # v0.5 has a list of structured axis objects.
        first_inp = self._model_desc.inputs[0]
        is_v0_4   = isinstance(first_inp.axes, str)

        # Normalised single-char axes WITHOUT batch (used for np array prep)
        model_axes_nb = list(mi['input_axes'].lstrip('b'))
        input_id = self._get_input_id()

        # 1. Rearrange patch to model axis order (no batch yet)
        tile, tile_axes = self._prep_for_model(
            patch.astype(np.float32), list(patch_axes), model_axes_nb
        )

        # ── v0.4 path ────────────────────────────────────────────────────────
        if is_v0_4:
            if self._pipeline_no_preprocessing is not None and self._global_preprocessing_plan:
                self._log("    applying global v0.4 preprocessing before tiling")
                tile = self._apply_global_preprocessing(tile, tile_axes)

            base = _calc_region_size(self.region_memory_mb, 4, mi['is_3d'])
            spatial = [a for a in ('z', 'y', 'x') if a in tile_axes]
            patch_sz = {a: tile.shape[tile_axes.index(a)] for a in spatial}
            patch_out_sz = {a: _axis_output_size(patch_sz[a], a, mi) for a in spatial}
            geometry = {
                a: self._resolve_v04_axis_geometry(a, patch_sz[a], base, mi)
                for a in spatial
            }
            tile_sz = {a: geometry[a][0] for a in spatial}
            halos = {a: geometry[a][1] for a in spatial}
            core_sz = {a: geometry[a][2] for a in spatial}
            declared_halos = {a: geometry[a][3] for a in spatial}
            axis_starts = {
                a: list(range(0, max(1, patch_sz[a]), max(1, core_sz[a])))
                for a in spatial
            }
            n_tiles = 1
            for starts in axis_starts.values():
                n_tiles *= max(1, len(starts))

            # --- helper: run one sub-tile (already in tile_axes order) ---
            def _infer_subtile(sub: np.ndarray) -> Tuple[np.ndarray, List[str]]:
                """Infer one overlapped sub-tile and crop prediction back to valid extents."""
                input_sizes = {
                    a: sub.shape[tile_axes.index(a)]
                    for a in spatial
                    if a in tile_axes
                }

                batch_sub = sub[np.newaxis]   # (1, c, [z,] y, x)
                padded, crop_slices = _pad_to_tile_constraints(
                    batch_sub, mi, ''.join(tile_axes)
                )
                t_in = BioTensor(padded[0], dims=tile_axes)   # drop batch for v0.4
                samp = Sample(members={MemberId(input_id): t_in}, stat={}, id=None)
                pred_pipeline = self._pipeline_no_preprocessing or self._pipeline
                res  = pred_pipeline.predict_sample_without_blocking(samp)

                ok   = list(res.members.keys())[0]
                ot   = res.members[ok]
                oa   = np.array(ot.data, dtype=np.float32)
                od   = [self._norm_axis(str(d)) for d in ot.dims]

                # remove batch dim if present
                if 'b' in od:
                    bi = od.index('b')
                    oa = np.squeeze(oa, axis=bi)
                    od.pop(bi)
                elif oa.ndim == len(od) + 1:
                    oa = oa[0]

                # Remove output generated only from tile-constraint padding.
                for a, sz in input_sizes.items():
                    if a in od:
                        ai = od.index(a)
                        dim = tile_axes.index(a) + 1
                        in_crop = crop_slices[dim]
                        padded_size = padded.shape[dim]
                        crop_start = 0 if in_crop.start is None else int(in_crop.start)
                        crop_stop = sz if in_crop.stop is None else int(in_crop.stop)
                        out_start, out_stop = _map_interval(
                            crop_start,
                            crop_stop,
                            padded_size,
                            oa.shape[ai],
                        )
                        slc_c = [slice(None)] * oa.ndim
                        slc_c[ai] = slice(out_start, out_stop)
                        oa = oa[tuple(slc_c)]

                return oa, od

            # Build output accumulator.  We need to know output shape first,
            # so infer a corner tile and inspect dimensions.
            Hy = patch_sz.get('y', 1)
            Wx = patch_sz.get('x', 1)

            self._log(
                f"    v0.4 predict_without_blocking"
                f"  axes={tile_axes}  shape={tile.shape}"
                f"  base={base}  tile_sz={tile_sz}  core_sz={core_sz}"
                f"  halos_in={halos}  declared_halos_in={declared_halos}"
                f"  configured_core={self._configured_tile_core_size(mi['is_3d'])}"
                f"  configured_halo={self._configured_tile_halo_size(self._configured_tile_core_size(mi['is_3d']))}"
                f"  patch_out={patch_out_sz}  tiles={n_tiles}"
            )

            # Run first tile to discover output channel count and dims
            def _extract_subtile(t_full, starts: Dict[str, int]):
                """Cut an overlapped sub-tile and describe its read bounds."""
                slc = [slice(None)] * t_full.ndim
                tile_plan = {}
                for a in spatial:
                    ai = tile_axes.index(a)
                    halo = halos.get(a, 0)
                    core_start = starts.get(a, 0)
                    core_end = min(core_start + core_sz[a], t_full.shape[ai])
                    read_start = max(0, core_start - halo)
                    read_end = min(core_end + halo, t_full.shape[ai])
                    slc[ai] = slice(read_start, read_end)
                    tile_plan[a] = {
                        'read': (read_start, read_end),
                        'core': (core_start, core_end),
                    }
                return t_full[tuple(slc)], tile_plan

            def _crop_to_core(block: np.ndarray, block_dims: List[str], tile_plan: Dict[str, Dict[str, Tuple[int, int]]]):
                """Crop a predicted tile from read extent down to its valid core."""
                core_block = block
                dims = list(block_dims)
                for a in spatial:
                    if a not in dims or a not in tile_plan:
                        continue
                    ai = dims.index(a)
                    read_start, read_end = tile_plan[a]['read']
                    core_start, core_end = tile_plan[a]['core']
                    local_start = max(0, core_start - read_start)
                    local_end = max(local_start, min(read_end, core_end) - read_start)
                    out_start, out_end = _map_interval(
                        local_start,
                        local_end,
                        max(1, read_end - read_start),
                        core_block.shape[ai],
                    )
                    slc = [slice(None)] * core_block.ndim
                    slc[ai] = slice(out_start, out_end)
                    core_block = core_block[tuple(slc)]
                return core_block, dims

            def _insert(block: np.ndarray, block_dims: List[str], tile_plan: Dict[str, Dict[str, Tuple[int, int]]]):
                block, block_dims = _transpose_to_axes(block, block_dims, out_dims)
                block, block_dims = _crop_to_core(block, block_dims, tile_plan)

                if any((a in block_dims and block.shape[block_dims.index(a)] == 0) for a in spatial):
                    return

                blk_slc = [slice(None)] * block.ndim
                out_slc = [slice(None)] * out_arr.ndim
                for a in spatial:
                    if a not in out_dims or a not in tile_plan:
                        continue
                    ai = out_dims.index(a)
                    core_start, core_end = tile_plan[a]['core']
                    out_start, out_end = _map_interval(
                        core_start,
                        core_end,
                        patch_sz[a],
                        patch_out_sz[a],
                    )
                    span = min(out_end - out_start, block.shape[ai], out_arr.shape[ai] - out_start)
                    if span <= 0:
                        return
                    out_slc[ai] = slice(out_start, out_start + span)
                    blk_slc[ai] = slice(0, span)

                out_arr[tuple(out_slc)] = block[tuple(blk_slc)]

            first_starts = {a: 0 for a in spatial}
            first_sub, first_plan = _extract_subtile(tile, first_starts)
            first_out, out_dims = _infer_subtile(first_sub)

            # Ensure c at axis 0 in out_dims
            if 'c' not in out_dims:
                first_out = first_out[np.newaxis]
                out_dims  = ['c'] + out_dims
            first_out, out_dims = _transpose_to_axes(first_out, out_dims, out_dims)

            # Allocate full output
            out_shape = []
            for a in out_dims:
                if a == 'c':
                    out_shape.append(first_out.shape[out_dims.index('c')])
                elif a in patch_out_sz:
                    out_shape.append(patch_out_sz[a])
                else:
                    out_shape.append(first_out.shape[out_dims.index(a)])
            out_arr = np.zeros(out_shape, dtype=np.float32)

            # Insert first tile
            _insert(first_out, out_dims, first_plan)

            # Remaining tiles
            start_lists = [axis_starts[a] for a in spatial]
            for origin in product(*start_lists):
                starts = dict(zip(spatial, origin))
                if all(starts[a] == 0 for a in spatial):
                    continue
                sub, tile_plan = _extract_subtile(tile, starts)
                blk, blk_dims = _infer_subtile(sub)
                if 'c' not in blk_dims:
                    blk = blk[np.newaxis]
                    blk_dims = ['c'] + blk_dims
                _insert(blk, blk_dims, tile_plan)

            # Final reorder to (c, [z,] y, x)
            is_3d_out = 'z' in out_dims
            desired   = ['c'] + (['z'] if is_3d_out else []) + ['y', 'x']
            avail     = [a for a in desired if a in out_dims]
            if out_dims != avail and set(out_dims) == set(avail):
                perm    = [out_dims.index(a) for a in avail]
                out_arr = np.transpose(out_arr, perm)
            return out_arr

        def _run_v05_manual_fallback(reason: str) -> np.ndarray:
            """Run explicit external tiling for v0.5 models when internal blocking returns only one fixed tile."""
            base = _calc_region_size(self.region_memory_mb, 4, mi['is_3d'])
            spatial = [a for a in ('z', 'y', 'x') if a in tile_axes]
            patch_sz = {a: tile.shape[tile_axes.index(a)] for a in spatial}
            patch_out_sz = {a: _axis_output_size(patch_sz[a], a, mi) for a in spatial}
            geometry = {
                a: self._resolve_v04_axis_geometry(a, patch_sz[a], base, mi)
                for a in spatial
            }
            tile_sz = {a: geometry[a][0] for a in spatial}
            halos = {a: geometry[a][1] for a in spatial}
            core_sz = {a: geometry[a][2] for a in spatial}
            declared_halos = {a: geometry[a][3] for a in spatial}
            axis_starts = {
                a: list(range(0, max(1, patch_sz[a]), max(1, core_sz[a])))
                for a in spatial
            }
            n_tiles = 1
            for starts in axis_starts.values():
                n_tiles *= max(1, len(starts))

            self._log(
                f"    v0.5 manual fallback ({reason})"
                f"  axes={tile_axes}  shape={tile.shape}"
                f"  base={base}  tile_sz={tile_sz}  core_sz={core_sz}"
                f"  halos_in={halos}  declared_halos_in={declared_halos}"
                f"  configured_core={self._configured_tile_core_size(mi['is_3d'])}"
                f"  configured_halo={self._configured_tile_halo_size(self._configured_tile_core_size(mi['is_3d']))}"
                f"  patch_out={patch_out_sz}  tiles={n_tiles}"
            )

            def _infer_v05_subtile(sub: np.ndarray) -> Tuple[np.ndarray, List[str]]:
                input_sizes = {
                    a: sub.shape[tile_axes.index(a)]
                    for a in spatial
                    if a in tile_axes
                }
                has_batch_axis = 'b' in mi['input_axes']
                padded_batch, crop_slices = _pad_to_tile_constraints(
                    sub[np.newaxis], mi, ''.join(tile_axes)
                )
                if has_batch_axis:
                    tensor_data = padded_batch
                    tensor_axes = ['b'] + tile_axes
                else:
                    tensor_data = padded_batch[0]
                    tensor_axes = list(tile_axes)

                input_tensor = BioTensor(tensor_data, dims=tensor_axes)
                sample = Sample(
                    members={MemberId(input_id): input_tensor},
                    stat={},
                    id=None,
                )
                pred = self._pipeline.predict_sample_without_blocking(sample)

                out_key = list(pred.members.keys())[0]
                out_t = pred.members[out_key]
                out_arr = np.array(out_t.data, dtype=np.float32)
                out_dims = [self._norm_axis(str(d)) for d in out_t.dims]

                if 'b' in out_dims:
                    b_idx = out_dims.index('b')
                    out_arr = np.squeeze(out_arr, axis=b_idx)
                    out_dims.pop(b_idx)
                elif out_arr.ndim == len(out_dims) + 1:
                    out_arr = out_arr[0]

                for a, sz in input_sizes.items():
                    if a in out_dims:
                        ai = out_dims.index(a)
                        dim = tile_axes.index(a) + 1
                        in_crop = crop_slices[dim]
                        padded_size = padded_batch.shape[dim]
                        crop_start = 0 if in_crop.start is None else int(in_crop.start)
                        crop_stop = sz if in_crop.stop is None else int(in_crop.stop)
                        out_start, out_stop = _map_interval(
                            crop_start,
                            crop_stop,
                            padded_size,
                            out_arr.shape[ai],
                        )
                        slc_c = [slice(None)] * out_arr.ndim
                        slc_c[ai] = slice(out_start, out_stop)
                        out_arr = out_arr[tuple(slc_c)]

                return out_arr, out_dims

            def _extract_subtile(t_full, starts: Dict[str, int]):
                slc = [slice(None)] * t_full.ndim
                tile_plan = {}
                for a in spatial:
                    ai = tile_axes.index(a)
                    halo = halos.get(a, 0)
                    core_start = starts.get(a, 0)
                    core_end = min(core_start + core_sz[a], t_full.shape[ai])
                    read_start = max(0, core_start - halo)
                    read_end = min(core_end + halo, t_full.shape[ai])
                    slc[ai] = slice(read_start, read_end)
                    tile_plan[a] = {
                        'read': (read_start, read_end),
                        'core': (core_start, core_end),
                    }
                return t_full[tuple(slc)], tile_plan

            def _crop_to_core(block: np.ndarray, block_dims: List[str], tile_plan: Dict[str, Dict[str, Tuple[int, int]]]):
                core_block = block
                dims = list(block_dims)
                for a in spatial:
                    if a not in dims or a not in tile_plan:
                        continue
                    ai = dims.index(a)
                    read_start, read_end = tile_plan[a]['read']
                    core_start, core_end = tile_plan[a]['core']
                    local_start = max(0, core_start - read_start)
                    local_end = max(local_start, min(read_end, core_end) - read_start)
                    out_start, out_end = _map_interval(
                        local_start,
                        local_end,
                        max(1, read_end - read_start),
                        core_block.shape[ai],
                    )
                    slc = [slice(None)] * core_block.ndim
                    slc[ai] = slice(out_start, out_end)
                    core_block = core_block[tuple(slc)]
                return core_block, dims

            def _insert(block: np.ndarray, block_dims: List[str], tile_plan: Dict[str, Dict[str, Tuple[int, int]]]):
                block, block_dims = _transpose_to_axes(block, block_dims, out_dims)
                block, block_dims = _crop_to_core(block, block_dims, tile_plan)

                if any((a in block_dims and block.shape[block_dims.index(a)] == 0) for a in spatial):
                    return

                blk_slc = [slice(None)] * block.ndim
                out_slc = [slice(None)] * out_arr.ndim
                for a in spatial:
                    if a not in out_dims or a not in tile_plan:
                        continue
                    ai = out_dims.index(a)
                    core_start, core_end = tile_plan[a]['core']
                    out_start, out_end = _map_interval(
                        core_start,
                        core_end,
                        patch_sz[a],
                        patch_out_sz[a],
                    )
                    span = min(out_end - out_start, block.shape[ai], out_arr.shape[ai] - out_start)
                    if span <= 0:
                        return
                    out_slc[ai] = slice(out_start, out_start + span)
                    blk_slc[ai] = slice(0, span)

                out_arr[tuple(out_slc)] = block[tuple(blk_slc)]

            first_starts = {a: 0 for a in spatial}
            first_sub, first_plan = _extract_subtile(tile, first_starts)
            first_out, out_dims = _infer_v05_subtile(first_sub)

            if 'c' not in out_dims:
                first_out = first_out[np.newaxis]
                out_dims = ['c'] + out_dims
            first_out, out_dims = _transpose_to_axes(first_out, out_dims, out_dims)

            out_shape = []
            for a in out_dims:
                if a == 'c':
                    out_shape.append(first_out.shape[out_dims.index('c')])
                elif a in patch_out_sz:
                    out_shape.append(patch_out_sz[a])
                else:
                    out_shape.append(first_out.shape[out_dims.index(a)])
            out_arr = np.zeros(out_shape, dtype=np.float32)

            _insert(first_out, out_dims, first_plan)

            start_lists = [axis_starts[a] for a in spatial]
            for origin in product(*start_lists):
                starts = dict(zip(spatial, origin))
                if all(starts[a] == 0 for a in spatial):
                    continue
                sub, tile_plan = _extract_subtile(tile, starts)
                blk, blk_dims = _infer_v05_subtile(sub)
                if 'c' not in blk_dims:
                    blk = blk[np.newaxis]
                    blk_dims = ['c'] + blk_dims
                _insert(blk, blk_dims, tile_plan)

            is_3d_out = 'z' in out_dims
            desired = ['c'] + (['z'] if is_3d_out else []) + ['y', 'x']
            avail = [a for a in desired if a in out_dims]
            if out_dims != avail and set(out_dims) == set(avail):
                perm = [out_dims.index(a) for a in avail]
                out_arr = np.transpose(out_arr, perm)

            return out_arr

        # ── v0.5 path ────────────────────────────────────────────────────────
        spatial = [a for a in ('z', 'y', 'x') if a in tile_axes]
        fixed_tile_sizes = mi.get('fixed_tile_size', {})
        if any(a in fixed_tile_sizes and tile.shape[tile_axes.index(a)] > fixed_tile_sizes[a] for a in spatial):
            self._log(
                "    v0.5 fixed-size model detected; using external tile stitching "
                "because bioimageio.core returns fixed-size outputs in this environment"
            )
            return _run_v05_manual_fallback("fixed-size model")

        def _infer_v05_block(sub: np.ndarray) -> Tuple[np.ndarray, List[str]]:
            """Infer one v0.5 tile and crop away only helper-introduced padding."""
            input_sizes = {
                a: sub.shape[tile_axes.index(a)]
                for a in spatial
                if a in tile_axes
            }
            has_batch_axis = 'b' in mi['input_axes']
            padded_batch, crop_slices = _pad_to_tile_constraints(
                sub[np.newaxis], mi, ''.join(tile_axes)
            )
            if has_batch_axis:
                tensor_data = padded_batch
                tensor_axes = ['b'] + tile_axes
            else:
                tensor_data = padded_batch[0]
                tensor_axes = list(tile_axes)

            input_tensor = BioTensor(tensor_data, dims=tensor_axes)
            sample = Sample(
                members={MemberId(input_id): input_tensor},
                stat={},
                id=None,
            )

            ns = self._resolve_v05_block_multiplier(tensor_axes, tensor_data.shape, model_axes_nb, mi)
            self._log(
                f"    v0.5 predict_with_blocking"
                f"  axes={tensor_axes}  shape={tensor_data.shape}  ns={ns}"
            )
            pred = self._pipeline.predict_sample_with_blocking(sample, ns=ns)

            out_key = list(pred.members.keys())[0]
            out_t = pred.members[out_key]
            out_arr = np.array(out_t.data, dtype=np.float32)
            out_dims = [self._norm_axis(str(d)) for d in out_t.dims]

            if 'b' in out_dims:
                b_idx = out_dims.index('b')
                out_arr = np.squeeze(out_arr, axis=b_idx)
                out_dims.pop(b_idx)
            elif out_arr.ndim == len(out_dims) + 1:
                out_arr = out_arr[0]

            for a, sz in input_sizes.items():
                if a in out_dims:
                    ai = out_dims.index(a)
                    dim = tile_axes.index(a) + 1
                    in_crop = crop_slices[dim]
                    padded_size = padded_batch.shape[dim]
                    crop_start = 0 if in_crop.start is None else int(in_crop.start)
                    crop_stop = sz if in_crop.stop is None else int(in_crop.stop)
                    out_start, out_stop = _map_interval(
                        crop_start,
                        crop_stop,
                        padded_size,
                        out_arr.shape[ai],
                    )
                    slc_c = [slice(None)] * out_arr.ndim
                    slc_c[ai] = slice(out_start, out_stop)
                    out_arr = out_arr[tuple(slc_c)]

            if 'c' not in out_dims:
                out_arr = out_arr[np.newaxis]
                out_dims = ['c'] + out_dims

            return out_arr, out_dims

        out_arr, out_dims = _infer_v05_block(tile)

        is_3d_out = 'z' in out_dims
        desired = ['c'] + (['z'] if is_3d_out else []) + ['y', 'x']
        avail = [a for a in desired if a in out_dims]
        if out_dims != avail and set(out_dims) == set(avail):
            perm = [out_dims.index(a) for a in avail]
            out_arr = np.transpose(out_arr, perm)

        expected_spatial = {
            a: _axis_output_size(tile.shape[tile_axes.index(a)], a, mi)
            for a in spatial
            if a in out_dims
        }
        if any(out_arr.shape[out_dims.index(a)] != expected_spatial[a] for a in expected_spatial):
            self._log(
                "    v0.5 internal blocking returned an unexpected output shape; "
                "falling back to external tile stitching"
            )
            return _run_v05_manual_fallback("unexpected blocking output shape")

        return out_arr

    # ── prediction helpers ─────────────────────────────────────────────────────

    def _tile_z_size(self, mi: dict) -> int:
        """Return tile depth for 3-D models."""
        fixed = mi.get('fixed_tile_size', {})
        if 'z' in fixed:
            return fixed['z']
        min_t  = mi.get('min_tile_size', {})
        step_t = mi.get('tile_step',     {})
        base   = min(_calc_region_size(self.region_memory_mb, 4, True), 32)
        if 'z' not in min_t:
            return base
        mn  = min_t['z']
        stp = step_t.get('z', mn) or mn
        if base <= mn:
            return mn
        return mn + ((base - mn) // stp) * stp

    @staticmethod
    def _prep_for_model(
        data: np.ndarray, cur: List[str], model_axes: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """Reorder / add / remove dims so *data* matches *model_axes*."""
        cur = list(cur)
        for ax in list(cur):
            if ax not in model_axes:
                idx = cur.index(ax)
                if data.shape[idx] == 1:
                    data = np.squeeze(data, axis=idx)
                else:
                    slc = [slice(None)] * data.ndim
                    slc[idx] = 0
                    data = data[tuple(slc)]
                cur.pop(idx)
        for ax in model_axes:
            if ax not in cur:
                pos = min(model_axes.index(ax), data.ndim)
                data = np.expand_dims(data, axis=pos)
                cur.insert(pos, ax)
        if cur != model_axes and set(cur) == set(model_axes):
            perm = [cur.index(a) for a in model_axes]
            data = np.transpose(data, perm)
            cur  = list(model_axes)
        return data, cur

    @staticmethod
    def _pad_tile(
        tile: np.ndarray, tile_axes: List[str], mi: dict
    ) -> Tuple[np.ndarray, list]:
        """
        Pad a border tile to meet the model's minimum / fixed size constraints.
        Returns ``(padded_tile, crop_slices)``.
        Apply *crop_slices* to the model OUTPUT to discard padded regions.
        """
        fixed  = mi.get('fixed_tile_size', {})
        min_t  = mi.get('min_tile_size',   {})
        step_t = mi.get('tile_step',       {})
        pads   = [(0, 0)] * tile.ndim
        crop   = [slice(None)] * tile.ndim
        changed = False
        for ax in ('z', 'y', 'x'):
            if ax not in tile_axes:
                continue
            i    = tile_axes.index(ax)
            have = tile.shape[i]
            if ax in fixed:
                need = fixed[ax]
            elif ax in min_t:
                mn  = min_t[ax]
                stp = step_t.get(ax, mn) or mn
                need = mn if have <= mn else mn + math.ceil((have - mn) / stp) * stp
            else:
                continue
            if have < need:
                pads[i]  = (0, need - have)
                crop[i]  = slice(0, have)
                changed  = True
        if changed:
            tile = np.pad(tile, pads, mode='reflect')
        return tile, crop

    def _get_input_id(self) -> str:
        """Return the bioimageio input-tensor member ID string."""
        try:
            inp0 = self._model_desc.inputs[0]
            return str(
                getattr(inp0, 'id',   None)
                or getattr(inp0, 'name', None)
                or 'input'
            )
        except Exception:
            return 'input'

    def _get_model_input_dims(self) -> List[str]:
        """
        Return the actual bioimageio AxisId strings for the model's first input,
        excluding the batch axis.  These MUST be used as BioTensor.dims so that
        bio_predict can match the tensor against the model spec.

        v0.4 models: axes is a plain string like 'bcyx' — each char is already
                      the canonical ID, so just strip 'b'.
        v0.5 models: axes is a list of Axis objects whose .id may be full words
                      like 'channel', 'time', etc.
        """
        try:
            inp = self._model_desc.inputs[0]
            if isinstance(inp.axes, str):
                return [a for a in inp.axes if a != 'b']
            return [str(ax.id) for ax in inp.axes if str(ax.type) != 'batch']
        except Exception:
            # Fallback: return normalized single-char axes
            return list(self._model_info['input_axes'].lstrip('b'))

    @staticmethod
    def _norm_axis(s: str) -> str:
        """Map bioimageio AxisId strings to single-char keys (c/b/t/z/y/x)."""
        _MAP = {
            'channel': 'c', 'channels': 'c',
            'batch':   'b', 'index': 'b',
            'time':    't',
            'depth':   'z',
            'y': 'y', 'x': 'x', 'z': 'z',
        }
        return _MAP.get(s.lower(), s.lower()[:1] if s else 's')

    def _call_predict_sample(self, input_id: str, tensor):
        """
        Call ``pipeline.predict_sample_without_blocking()`` directly — bypasses
        the high-level ``bio_predict`` wrapper.  We do our own tiling above so
        we never need the builtin blocking machinery.
        Works for every model format (TF SavedModel, PyTorch, TorchScript).
        """
        from bioimageio.core.sample import Sample
        for kw in [
            dict(members={input_id: tensor}, stat={}, id=None),
            dict(members={input_id: tensor}, stat={}),
            dict(members={input_id: tensor}),
        ]:
            try:
                sample = Sample(**kw)
                break
            except TypeError:
                continue
        else:
            raise RuntimeError(
                "Could not construct a bioimageio.core.sample.Sample — "
                "check bioimageio.core version."
            )
        return self._pipeline.predict_sample_without_blocking(sample)

    def _configured_tile_core_size(self, is_3d: bool) -> int:
        """Return the configured core size, with a larger default for 2D models."""
        if self.tile_core_size is not None:
            return self.tile_core_size
        return 16 if is_3d else 96

    def _configured_tile_halo_size(self, core_size: int) -> int:
        """Return the configured halo size, defaulting to four times the core size."""
        if self.tile_halo_size is not None:
            return self.tile_halo_size
        return 4 * core_size

    def _resolve_v05_block_multiplier(
        self,
        tile_axes: List[str],
        tile_shape: Tuple[int, ...],
        model_axes_nb: List[str],
        model_info: dict,
    ) -> int:
        """Clamp v0.5 internal blocking so the requested block fits inside the current patch."""
        base = _calc_region_size(self.region_memory_mb, 4, model_info['is_3d'])
        fixed_tile_size = model_info.get('fixed_tile_size', {})
        min_tile_size = model_info.get('min_tile_size', {})
        spatial_axes = [axis for axis in model_axes_nb if axis in ('x', 'y', 'z')]

        model_min_spatial = min(
            (
                fixed_tile_size.get(axis)
                or min_tile_size.get(axis)
                or 32
                for axis in spatial_axes
            ),
            default=32,
        )
        requested_ns = max(1, base // max(1, model_min_spatial))

        max_ns = None
        for axis in spatial_axes:
            if axis not in tile_axes:
                continue

            axis_extent = max(1, int(tile_shape[tile_axes.index(axis)]))
            fixed_size = int(fixed_tile_size.get(axis) or 0)
            min_size = int(min_tile_size.get(axis) or 0)
            step_size = int(model_info.get('tile_step', {}).get(axis) or 0)

            if fixed_size > 0:
                axis_limit = max(1, axis_extent // max(1, fixed_size))
            elif min_size > 0 and step_size > 0:
                axis_limit = max(0, (axis_extent - min_size) // step_size)
            elif min_size > 0:
                axis_limit = 0 if axis_extent <= min_size else 1
            else:
                axis_base = 32
                axis_limit = max(1, axis_extent // axis_base)

            max_ns = axis_limit if max_ns is None else min(max_ns, axis_limit)

        if max_ns is None:
            return requested_ns

        return max(0, min(requested_ns, max_ns))

    def _resolve_v04_axis_geometry(
        self,
        axis: str,
        patch_size: int,
        base_tile_size: int,
        model_info: dict,
    ) -> Tuple[int, int, int, int]:
        """Resolve tile/core/halo geometry for one v0.4 spatial axis."""
        declared_halo = _input_halo_size(axis, model_info)
        declared_min_tile = max(1, 2 * declared_halo + 1)
        fixed_tile = int(model_info.get('fixed_tile_size', {}).get(axis, 0) or 0)

        configured_core = self._configured_tile_core_size(model_info.get('is_3d', False))
        configured_halo = self._configured_tile_halo_size(configured_core)
        configured_tile = configured_core + 2 * configured_halo

        if fixed_tile > 0:
            tile_size = fixed_tile
            max_halo = max(0, (tile_size - 1) // 2)

            if self.tile_halo_size is not None:
                halo_size = min(max_halo, self.tile_halo_size)
            else:
                target_core = min(tile_size, configured_core)
                derived_halo = max(0, (tile_size - target_core) // 2)
                halo_size = min(max_halo, max(declared_halo, derived_halo))

            core_size = max(1, tile_size - 2 * halo_size)
            return tile_size, halo_size, core_size, declared_halo

        if patch_size <= configured_tile:
            tile_size = _effective_tile_size(
                patch_size,
                axis,
                model_info,
                base_tile_size,
                min_size=declared_min_tile,
            )
            halo_size = _effective_input_halo_size(
                axis,
                model_info,
                tile_size,
                patch_size,
                self.halo_safety_margin,
            )
            core_size = max(1, tile_size - 2 * halo_size)
            return tile_size, halo_size, core_size, declared_halo

        tile_size = _effective_tile_size(
            patch_size,
            axis,
            model_info,
            configured_tile,
            min_size=max(declared_min_tile, configured_tile),
        )
        halo_size = min(max(0, (tile_size - 1) // 2), configured_halo)
        core_size = max(1, tile_size - 2 * halo_size)
        return tile_size, halo_size, core_size, declared_halo

    def _build_global_preprocessing_plan(self, desc) -> Optional[List[dict]]:
        """Build a manual preprocessing plan for v0.4 models when supported."""
        try:
            input_spec = desc.inputs[0]
        except Exception:
            return None

        steps = getattr(input_spec, 'preprocessing', None) or []
        if not steps:
            return []

        plan: List[dict] = []
        for step in steps:
            step_name = getattr(step, 'name', '')
            kwargs = getattr(step, 'kwargs', None)
            if step_name != 'scale_linear' or kwargs is None:
                self._log(f"  Global preprocessing unsupported for step '{step_name}'; using per-tile preprocessing.")
                return None

            plan.append({
                'name': 'scale_linear',
                'axes': list(kwargs.axes) if getattr(kwargs, 'axes', None) is not None else None,
                'gain': kwargs.gain,
                'offset': kwargs.offset,
            })

        return plan

    @staticmethod
    def _reshape_preprocessing_value(value, axes: Optional[List[str]], tile_axes: List[str]):
        """Reshape a preprocessing parameter for broadcasting onto tile_axes."""
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 0:
            return arr
        if axes is None:
            return arr

        axis_names = [ZarrInferenceEngine._norm_axis(str(ax)) for ax in axes]
        if arr.ndim != len(axis_names):
            raise ValueError(
                f"Preprocessing parameter rank {arr.ndim} does not match axes {axis_names}."
            )

        target_shape = [1] * len(tile_axes)
        for size, axis_name in zip(arr.shape, axis_names):
            if axis_name not in tile_axes:
                raise ValueError(f"Preprocessing axis '{axis_name}' not present in tile axes {tile_axes}.")
            target_shape[tile_axes.index(axis_name)] = size

        return arr.reshape(target_shape)

    def _apply_global_preprocessing(self, tile: np.ndarray, tile_axes: List[str]) -> np.ndarray:
        """Apply supported preprocessing steps once to the full tile before manual tiling."""
        if not self._global_preprocessing_plan:
            return tile

        out = tile.astype(np.float32, copy=True)
        for step in self._global_preprocessing_plan:
            if step['name'] != 'scale_linear':
                raise ValueError(f"Unsupported global preprocessing step: {step['name']}")

            gain = self._reshape_preprocessing_value(step['gain'], step['axes'], tile_axes)
            offset = self._reshape_preprocessing_value(step['offset'], step['axes'], tile_axes)
            out = out * gain + offset

        return out

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _enum_or_once(indices: List[int]):
        """
        Yield (original_index, output_index) pairs.
        If indices is empty, yields (None, None) exactly once (no iteration).
        """
        if not indices:
            yield None, None
        else:
            for out_i, orig_i in enumerate(indices):
                yield orig_i, out_i

    @staticmethod
    def _suggest_chunks(shape: List[int], ndim: int) -> tuple:
        spatial = min(256, *[s for s in shape[-2:]])
        chunks = list(shape)
        for i in range(len(chunks)):
            if len(chunks) - i <= 2:        # y, x
                chunks[i] = min(chunks[i], spatial)
            elif len(chunks) - i == 3:      # z
                chunks[i] = min(chunks[i], 32)
            else:                           # t, c
                chunks[i] = 1
        return tuple(chunks)

    def _write_ome_metadata(self, store: zarr.Group, out_axes: List[str], src_pyr: Pyramid) -> None:
        """Write minimal OME-Zarr v0.4 multiscales metadata."""
        ax_type_map = {'t': 'time', 'c': 'channel', 'z': 'space', 'y': 'space', 'x': 'space'}
        ax_unit_map = {'z': 'micrometer', 'y': 'micrometer', 'x': 'micrometer'}

        axes_meta = []
        for a in out_axes:
            entry = {"name": a, "type": ax_type_map.get(a, "space")}
            if a in ax_unit_map:
                entry["unit"] = ax_unit_map[a]
            axes_meta.append(entry)

        store.attrs.update({
            "multiscales": [{
                "version": "0.4",
                "axes": axes_meta,
                "datasets": [{"path": "0", "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0] * len(out_axes)}
                ]}],
                "name": "",
            }]
        })

    def _log(self, msg: str, end: str = "\n") -> None:
        if self.status_callback:
            self.status_callback(msg)
        else:
            print(msg, end=end, flush=True)
