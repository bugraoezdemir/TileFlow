import os
import numpy as np
import dask.array as da
import zarr
from ome_zarr_pyramid.core.pyramid import Pyramid
from typing import Dict, Set, Tuple, List


def _safe_int(value, default=1):
    """
    Convert a value to int safely.
    Handles bioimageio SizeReference objects (which reference another axis and
    cannot be resolved to a concrete integer without data) by returning default.
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _analyze_model_metadata(model):
    """
    Comprehensive analysis of model requirements.
    Handles both v0.4 (string axes) and v0.5 (structured axes) specs.

    Ground-truth field mapping (confirmed by inspection):

    v0.4 string axes (e.g. 'byxc', 'bxyc'):
      ispec.shape:
        - plain list              → fixed size, e.g. [1, 512, 512, 1]
        - ParameterizedInputShape → .min / .step lists
      ospec.shape:
        - ImplicitOutputShape     → .scale / .offset lists (indexed by axes string)
      ospec.halo: list of ints or None

    v0.5 structured axes (list of Axis objects):
      ax.id, ax.type ('batch'|'channel'|'space'), ax.size:
        - int              → fixed
        - ParameterizedSize→ .min / .step
        - SizeReference    → references another axis (not resolvable statically)
      SpaceOutputAxisWithHalo: ax.halo (int)
    """
    input_spec  = model.inputs[0]
    output_spec = model.outputs[0]

    # ── 1. Build normalised single-char axes strings ───────────────────────
    if isinstance(input_spec.axes, str):
        in_axes_str  = input_spec.axes
        out_axes_str = output_spec.axes if isinstance(output_spec.axes, str) else ''
    else:
        # v0.5: use ax.type to map to single chars (ids can be full words)
        in_axes_str = ''.join(
            'b' if str(ax.type) == 'batch'   else
            'c' if str(ax.type) == 'channel' else
            str(ax.id)  # spatial axes have single-char ids: x, y, z
            for ax in input_spec.axes
        )
        out_axes_str = ''.join(
            'b' if str(ax.type) == 'batch'   else
            'c' if str(ax.type) == 'channel' else
            str(ax.id)
            for ax in output_spec.axes
        )

    spatial_axes = {ch for ch in in_axes_str if ch in ('x', 'y', 'z')}
    output_scale = {ax: 1.0 for ax in spatial_axes}
    output_offset = {ax: 0.0 for ax in spatial_axes}

    # ── 2. channels_in ────────────────────────────────────────────────────
    channels_in = 1
    if isinstance(input_spec.axes, str):
        if 'c' in in_axes_str:
            c_idx = in_axes_str.index('c')
            shape = input_spec.shape
            if isinstance(shape, list):
                channels_in = _safe_int(shape[c_idx], 1)
            elif hasattr(shape, 'min'):
                # ParameterizedInputShape
                channels_in = _safe_int(shape.min[c_idx], 1)
    else:
        for ax in input_spec.axes:
            if str(ax.type) == 'channel':
                channels_in = _safe_int(ax.size, 1)
                break

    # ── 3. channels_out ───────────────────────────────────────────────────
    channels_out = channels_in
    if isinstance(output_spec.axes, str):
        if 'c' in out_axes_str and hasattr(output_spec, 'shape'):
            oshape    = output_spec.shape
            c_idx_out = out_axes_str.index('c')
            if hasattr(oshape, 'scale') and hasattr(oshape, 'offset'):
                # ImplicitOutputShape: size = scale*input + offset
                try:
                    scale_c  = float(oshape.scale[c_idx_out])
                    offset_c = float(oshape.offset[c_idx_out])
                    computed = scale_c * channels_in + offset_c
                    if computed > 0:
                        channels_out = max(1, round(computed))
                except (IndexError, TypeError, ValueError):
                    pass
            elif isinstance(oshape, list):
                channels_out = _safe_int(oshape[c_idx_out], channels_in)
    else:
        for ax in output_spec.axes:
            if str(ax.type) == 'channel':
                val = ax.size
                if isinstance(val, int):
                    channels_out = val
                # SizeReference → same as input; leave as channels_in
                break

    # ── 3b. Spatial output shape metadata ────────────────────────────────
    if isinstance(output_spec.axes, str):
        oshape = getattr(output_spec, 'shape', None)
        if hasattr(oshape, 'scale') and hasattr(oshape, 'offset'):
            for i, ch in enumerate(out_axes_str):
                if ch not in spatial_axes:
                    continue
                try:
                    output_scale[ch] = float(oshape.scale[i])
                    output_offset[ch] = float(oshape.offset[i])
                except (IndexError, TypeError, ValueError):
                    output_scale[ch] = 1.0
                    output_offset[ch] = 0.0
    else:
        input_fixed_sizes = {}
        for ax in input_spec.axes:
            ch = str(ax.id)
            if ch in spatial_axes and isinstance(getattr(ax, 'size', None), int):
                input_fixed_sizes[ch] = int(ax.size)

        for ax in output_spec.axes:
            ch = str(ax.id)
            if ch not in spatial_axes:
                continue

            scale_attr = getattr(ax, 'scale', None)
            if isinstance(scale_attr, (int, float)):
                output_scale[ch] = float(scale_attr)

            size_attr = getattr(ax, 'size', None)
            if isinstance(size_attr, int) and ch in input_fixed_sizes and input_fixed_sizes[ch] > 0:
                output_scale[ch] = float(size_attr) / float(input_fixed_sizes[ch])

    # ── 4. Tile size constraints ──────────────────────────────────────────
    # fixed_tile_size: model ONLY accepts this exact spatial size (e.g. 512×512)
    # min_tile_size:   minimum valid size per spatial axis
    # tile_step:       size must be min + N*step
    fixed_tile_size = {}  # {'y': 512, 'x': 512}
    min_tile_size   = {}  # {'y': 144, 'x': 144}
    tile_step       = {}  # {'y': 72,  'x': 72}

    if isinstance(input_spec.axes, str):
        shape = input_spec.shape
        if isinstance(shape, list):
            # All sizes fixed
            for i, ch in enumerate(in_axes_str):
                if ch in ('y', 'x', 'z') and i < len(shape):
                    v = _safe_int(shape[i], 0)
                    if v > 0:
                        fixed_tile_size[ch] = v
        elif hasattr(shape, 'min') and hasattr(shape, 'step'):
            # ParameterizedInputShape
            for i, ch in enumerate(in_axes_str):
                if ch in ('y', 'x', 'z') and i < len(shape.min):
                    mn   = _safe_int(shape.min[i],  0)
                    step = _safe_int(shape.step[i], 0)
                    if mn > 0:
                        min_tile_size[ch] = mn
                    if step > 0:
                        tile_step[ch] = step
    else:
        for ax in input_spec.axes:
            ch = str(ax.id)
            if ch not in ('y', 'x', 'z'):
                continue
            val = ax.size
            if isinstance(val, int) and val > 0:
                fixed_tile_size[ch] = val
            elif hasattr(val, 'min') and hasattr(val, 'step'):
                if val.min > 0:
                    min_tile_size[ch] = val.min
                if val.step > 0:
                    tile_step[ch]     = val.step

    # ── 5. Halos ──────────────────────────────────────────────────────────
    halos = {}
    if isinstance(output_spec.axes, str):
        if hasattr(output_spec, 'halo') and output_spec.halo:
            for i, ch in enumerate(out_axes_str):
                if ch in spatial_axes and i < len(output_spec.halo):
                    h = _safe_int(output_spec.halo[i], 0)
                    if h > 0:
                        halos[ch] = h
    else:
        for ax in output_spec.axes:
            ch = str(ax.id)
            if ch in spatial_axes and hasattr(ax, 'halo'):
                h = _safe_int(ax.halo, 0)
                if h > 0:
                    halos[ch] = h

    return {
        'input_axes':      in_axes_str,
        'output_axes':     out_axes_str,
        'spatial_axes':    spatial_axes,
        'channels_in':     max(1, channels_in),
        'channels_out':    max(1, channels_out),
        'output_scale':    output_scale,
        'output_offset':   output_offset,
        'halos':           halos,
        'is_3d':           'z' in spatial_axes,
        'fixed_tile_size': fixed_tile_size,
        'min_tile_size':   min_tile_size,
        'tile_step':       tile_step,
    }


def _analyze_input_data(pyramid):
    """
    Comprehensive analysis of input data structure.
    Uses Pyramid.axis_order and metadata WITHOUT loading data (lazy).
    """
    # Get shape from pyramid metadata (lazy - no data loading)
    root_path = pyramid.resolution_paths[0]
    root_layer = pyramid.layers[root_path]

    # Get shape without loading data - NEVER load full array
    if not hasattr(root_layer, 'shape'):
        raise RuntimeError(
            f"Cannot determine shape of layer {root_path} - layer must be zarr.Array or dask.Array"
        )

    shape = root_layer.shape

    ndim = len(shape)
    axis_order = pyramid.axis_order

    # Build axes_map from pyramid's axis_order (THE SOURCE OF TRUTH)
    axes_map = {}
    for i, axis_char in enumerate(axis_order):
        if i < ndim:
            axes_map[axis_char] = i

    # Check if 3D: has all three spatial dimensions (z, y, x)
    is_3d = ('z' in axes_map and 'y' in axes_map and 'x' in axes_map)

    # Get spatial dims
    spatial_dims = {}
    for axis in ['z', 'y', 'x']:
        if axis in axes_map:
            idx = axes_map[axis]
            spatial_dims[axis] = shape[idx]

    # Get channel count
    num_channels = 1
    if 'c' in axes_map:
        num_channels = shape[axes_map['c']]

    return {
        'data_shape': shape,
        'num_dims': ndim,
        'axes_map': axes_map,
        'spatial_dims': spatial_dims,
        'is_3d': is_3d,
        'num_channels': num_channels,
    }


def _validate_compatibility(model_info, data_info):
    """
    Validate that model and data are compatible.
    Returns list of errors (empty if compatible).
    """
    errors = []

    # Check 3D compatibility
    model_is_3d = model_info['is_3d']
    data_is_3d = data_info['is_3d']

    if model_is_3d and not data_is_3d:
        errors.append("Model expects 3D but data is 2D")

    # 2D model on 3D data is OK (will apply per-slice)

    # Check channel compatibility
    model_channels_in = model_info['channels_in']
    data_channels = data_info['num_channels']

    if model_channels_in != data_channels:
        if model_channels_in == 1 and data_channels > 1:
            pass  # Can use first channel only — OK
        elif model_channels_in > 1 and data_channels == 1:
            errors.append(
                f"Channel mismatch: model expects {model_channels_in} channels (e.g. RGB) "
                f"but data has only {data_channels} channel. "
                f"This model cannot run on grayscale images. "
                f"Choose a model that accepts 1 input channel."
            )
        else:
            errors.append(
                f"Channel mismatch: model expects {model_channels_in} channels "
                f"but data has {data_channels} channels."
            )

    return errors


def _pad_for_unet(data, spatial_dim_indices, divisor=32):
    """
    Pad only spatial dimensions of data to be divisible by 'divisor'.
    This ensures compatibility with U-Net architectures that downsample
    by powers of 2.

    Args:
        data: Input array with arbitrary shape
        spatial_dim_indices: List of dimension indices that are spatial (e.g., [2, 3] or [2, 3, 4])
        divisor: Target divisibility (default 32 for 5-level U-Net, use 16 for 4-level)

    Returns:
        tuple: (padded_data, pad_slices) where pad_slices contains the slices
               needed to crop the output back to original spatial size
    """
    pad_width = [(0, 0)] * data.ndim
    pad_slices = [slice(None)] * data.ndim

    # Pad only the spatial dimensions
    for dim in spatial_dim_indices:
        size = data.shape[dim]
        if size % divisor != 0:
            new_size = ((size + divisor - 1) // divisor) * divisor
            pad_amount = new_size - size
            pad_before = pad_amount // 2
            pad_after = pad_amount - pad_before
            pad_width[dim] = (pad_before, pad_after)
            pad_slices[dim] = slice(pad_before, pad_before + size)

    padded_data = np.pad(data, pad_width, mode='reflect')
    return padded_data, pad_slices


def _pad_to_tile_constraints(data, model_info, model_axes_no_batch):
    """
    Pad spatial dims of the batched input tensor to satisfy model tile constraints:
      - fixed_tile_size: pad to exactly that size (model only accepts this)
      - min_tile_size + tile_step: pad to min + N*step
      - fallback: pad to next multiple of 32

    data shape: (1, ...) — leading batch dim assumed.
    model_axes_no_batch: string of axes without batch, e.g. 'cyx', 'zcyx'.

    Returns (padded, crop_slices) where crop_slices restore original spatial sizes.
    """
    import math as _math
    fixed = model_info.get('fixed_tile_size', {})
    mn    = model_info.get('min_tile_size',   {})
    step  = model_info.get('tile_step',       {})

    pad_width  = [(0, 0)] * data.ndim
    crop_slices = [slice(None)] * data.ndim

    for i, ax_char in enumerate(model_axes_no_batch):
        if ax_char not in ('y', 'x', 'z'):
            continue
        dim    = i + 1          # +1 for leading batch dim
        actual = data.shape[dim]

        if ax_char in fixed:
            target = fixed[ax_char]
        elif ax_char in mn:
            ax_mn   = mn[ax_char]
            ax_step = step.get(ax_char, ax_mn)
            if actual <= ax_mn:
                target = ax_mn
            else:
                n      = _math.ceil((actual - ax_mn) / ax_step)
                target = ax_mn + n * ax_step
        else:
            target = _math.ceil(actual / 32) * 32

        if target > actual:
            pad_width[dim]   = (0, target - actual)
            crop_slices[dim] = slice(0, actual)
        elif target < actual:
            # Do not crop larger inputs down to a model's nominal fixed tile size.
            # v0.5 predict_sample_with_blocking handles tiling internally, and
            # v0.4 callers tile externally before reaching this helper.
            crop_slices[dim] = slice(0, actual)

    padded = np.pad(data, pad_width, mode='reflect')
    return padded, crop_slices


BUILTIN_MODELS = {
    "demo_gaussian": {
        "id": "demo_gaussian",
        "name": "Demo Gaussian Filter",
        "description": "Simple Gaussian smoothing",
        "type": "filter",
    },
    "cell_segmentation": {
        "id": "cell_segmentation",
        "name": "Cell Segmentation (Otsu + Watershed)",
        "description":
        "Segments cells using adaptive thresholding and watershed algorithm",
        "type": "segmentation",
    },
    "edge_detection": {
        "id": "edge_detection",
        "name": "Edge Detection (Sobel)",
        "description": "Detects edges using Sobel gradient filter",
        "type": "filter",
    },
}


class InferencePipeline:

    def __init__(self, region_memory_mb=512, device=None, num_threads=None):
        """
        Initialize inference pipeline.

        Args:
            region_memory_mb: Memory budget per region in MB (default 512 MB).
            device: Device for inference ('cpu', 'cuda', 'mps', or None for auto-detect)
            num_threads: Number of CPU threads for inference (default: all available)
        """
        self.input_pyramid = None
        self.output_pyramid = None
        self.model_info = None
        self._model_loaded = False
        self.postprocess_threshold = None
        self.region_memory_mb = region_memory_mb
        self.axis_selection = {}  # e.g. {"c": [0,2], "z": [5,...,19], "t": [0,1,2]}
        self.num_threads = num_threads
        # In-session pipeline cache: reuse loaded weights across runs of the same model
        self._cached_pipeline = None
        self._cached_model_id = None

        # Set CPU thread limit if specified
        if num_threads:
            import torch
            torch.set_num_threads(num_threads)

        # Set device
        if device is None:
            import torch
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif hasattr(torch.backends,
                         'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device

    def set_input(self, pyramid):
        self.input_pyramid = pyramid

    def set_model(self, model_info):
        new_id = model_info.get("nickname", model_info.get("id", ""))
        if new_id != self._cached_model_id:
            # Different model — invalidate the in-session pipeline cache
            self._cached_pipeline = None
            self._cached_model_id = None
        self.model_info = model_info

    def set_axis_selection(self, selection):
        """
        Set which indices to process for non-spatial axes.
        selection: dict mapping axis char to list of ints, e.g.
            {"c": [0, 2], "z": [5, 6, ..., 19], "t": [0, 1]}
        An empty dict or None means process all axes fully.
        """
        self.axis_selection = selection or {}

    @staticmethod
    def get_builtin_models():
        return BUILTIN_MODELS

    def run_inference(self,
                      output_path,
                      progress_callback=None,
                      status_callback=None):
        if self.input_pyramid is None:
            raise ValueError("No input dataset loaded.")
        if self.model_info is None:
            raise ValueError("No model selected.")

        if status_callback:
            status_callback.emit("Preparing inference pipeline...")

        model_id = self.model_info.get("id", "")

        if model_id == "cell_segmentation":
            return self._run_chunk_processing(output_path,
                                              self._cell_segmentation,
                                              progress_callback,
                                              status_callback,
                                              output_dtype=np.uint16)
        elif model_id == "edge_detection":
            return self._run_chunk_processing(output_path,
                                              self._edge_detection,
                                              progress_callback,
                                              status_callback)
        elif model_id == "demo_gaussian":
            return self._run_chunk_processing(output_path, self._demo_filter,
                                              progress_callback,
                                              status_callback)
        else:
            try:
                result = self._run_with_bioimageio(output_path,
                                                   progress_callback,
                                                   status_callback)
                return result
            except ImportError as e:
                missing = str(e)
                if "bioimageio" in missing:
                    raise RuntimeError(
                        "bioimageio.core is not installed. "
                        "Please install it to use BioImage Model Zoo models."
                    ) from e
                raise RuntimeError(
                    f"Model requires a missing dependency: {missing}\n\n"
                    f"This model cannot run in the current environment. "
                    f"Try a different model.") from e
            except Exception as e:
                model_name = self.model_info.get(
                    "name", self.model_info.get("id", "unknown"))
                raise RuntimeError(
                    f"Failed to run model '{model_name}':\n{str(e)}") from e

    def _calculate_region_size(self, dtype_itemsize, is_3d):
        """
        Calculate region voxel size from memory budget.

        Args:
            dtype_itemsize: Bytes per element (e.g., 4 for float32)
            is_3d: Whether data is 3D

        Returns:
            Region size in voxels per dimension
        """
        bytes_budget = self.region_memory_mb * 1024 * 1024
        total_voxels = bytes_budget / dtype_itemsize

        if is_3d:
            # For 3D, use cube root to get voxels per dimension
            region_size = int(round(total_voxels**(1 / 3)))
        else:
            # For 2D, use square root
            region_size = int(round(total_voxels**(1 / 2)))

        # Minimum of 32 voxels per dimension; no upper hard cap —
        # let the user's memory budget drive the tile size.
        region_size = max(32, region_size)
        return region_size

    @staticmethod
    def _parse_model_metadata(model):
        """Parse model metadata using comprehensive analysis."""
        analysis = _analyze_model_metadata(model)

        # Return in legacy format for compatibility
        return {
            'is_3d': analysis['is_3d'],
            'halo_map': analysis['halos'],
            'c_in': analysis['channels_in'],
            'c_out': analysis['channels_out'],
            'tile_size': 64,
            'tile_size_map': {},
            'tile_step': 16,
            'model_spatial_ids': analysis['spatial_axes'],
        }

    def _run_with_bioimageio(self,
                             output_path,
                             progress_callback=None,
                             status_callback=None):
        from bioimageio.core import load_description, predict as bio_predict, create_prediction_pipeline
        import itertools
        import math
        import shutil
        import copy

        model_id = self.model_info.get("nickname",
                                       self.model_info.get("id", ""))

        # STEP 1: ANALYZE MODEL
        local_rdf = self.model_info.get("local_rdf_path")
        reusing_pipeline = (
            self._cached_model_id == model_id and self._cached_pipeline is not None
        )

        if reusing_pipeline:
            if status_callback:
                status_callback.emit(
                    f"[Step 1/5] Reusing cached pipeline for '{model_id}' (weights already in memory).")
                status_callback.emit(f"  Device: {self.device}")
        else:
            if status_callback:
                status_callback.emit(f"[Step 1/5] Loading model '{model_id}'...")
                status_callback.emit(f"  Device: {self.device}")
                if local_rdf:
                    status_callback.emit(f"  Loading from local cache: {local_rdf}")
                else:
                    status_callback.emit(f"  Fetching model from bioimage.io (this may take a minute)...")

        # Load description (spec only; fast from local file, slow from CDN)
        try:
            if local_rdf:
                try:
                    model = load_description(local_rdf, perform_io_checks=False)
                except TypeError:
                    model = load_description(local_rdf)
            else:
                model = load_description(model_id)
        except Exception as e:
            if status_callback:
                status_callback.emit(f"  ERROR: Failed to load model: {str(e)}")
            raise RuntimeError(f"Failed to load model '{model_id}': {str(e)}") from e

        if not reusing_pipeline:
            if status_callback:
                status_callback.emit(f"  Model spec loaded successfully!")
            # Create prediction pipeline ONCE per unique model; reuse across tiles AND runs.
            if status_callback:
                status_callback.emit("  Initialising prediction pipeline (loading weights)...")
            prediction_pipeline = create_prediction_pipeline(model, devices=[self.device])
            self._cached_pipeline = prediction_pipeline
            self._cached_model_id = model_id
            if status_callback:
                status_callback.emit("  Prediction pipeline ready.")
        else:
            prediction_pipeline = self._cached_pipeline

        available_runtimes = []
        missing_runtimes = []
        
        if status_callback:
            status_callback.emit(f"  Checking available runtimes...")
            
        try:
            import torch
            available_runtimes.append("pytorch")
        except ImportError:
            missing_runtimes.append("pytorch (pip install torch)")
        try:
            import onnxruntime
            available_runtimes.append("onnx")
        except ImportError:
            missing_runtimes.append("onnx (pip install onnxruntime)")

        if status_callback:
            status_callback.emit(f"  Available runtimes: {', '.join(available_runtimes) if available_runtimes else 'none'}")

        if hasattr(model, 'weights'):
            weight_formats = {}
            for fmt_name, fmt_val in model.weights:
                if fmt_val is not None:
                    weight_formats[fmt_name] = fmt_val

            if not weight_formats:
                raise RuntimeError(
                    f"Model '{model_id}' has no weight files available."
                )

            if status_callback:
                status_callback.emit(f"  Found weight formats: {', '.join(weight_formats.keys())}")

            format_to_runtime = {
                'pytorch_state_dict': 'pytorch',
                'torchscript': 'pytorch',
                'onnx': 'onnx',
            }

            needed_runtimes = set()
            for fmt in weight_formats:
                rt = format_to_runtime.get(fmt, fmt)
                needed_runtimes.add(rt)

            compatible = needed_runtimes & set(available_runtimes)
            if not compatible:
                fmt_list = ", ".join(weight_formats.keys())
                needed_list = ", ".join(sorted(needed_runtimes))
                avail_list = ", ".join(available_runtimes) if available_runtimes else "none"
                raise RuntimeError(
                    f"Model '{model.name if hasattr(model, 'name') else model_id}' "
                    f"requires weight format(s): {fmt_list}\n"
                    f"These need runtime(s): {needed_list}\n"
                    f"Available in this environment: {avail_list}\n\n"
                    f"To fix this, either:\n"
                    f"  - Install the required runtime for one of those formats\n"
                    f"  - Choose a model that has PyTorch or ONNX weights"
                )

            if status_callback:
                status_callback.emit(
                    f"  Compatible runtime: {', '.join(sorted(compatible))}")

        if status_callback:
            status_callback.emit(f"  Analyzing model metadata...")
            
        model_info = _analyze_model_metadata(model)

        if status_callback:
            status_callback.emit(f"  Analysis complete!")
            status_callback.emit(
                f"  Model: {model.name if hasattr(model, 'name') else model_id}\n"
                f"  Input axes: {model_info['input_axes']}\n"
                f"  Spatial axes: {model_info['spatial_axes']}\n"
                f"  Channels: {model_info['channels_in']} → {model_info['channels_out']}\n"
                f"  3D: {model_info['is_3d']}\n"
                f"  Halos: {model_info['halos']}")

        if progress_callback:
            progress_callback.emit(10)

        # STEP 2: ANALYZE INPUT DATA
        if status_callback:
            status_callback.emit(
                f"[Step 2/5] Analyzing input data structure...")

        pyr = self.input_pyramid
        data_info = _analyze_input_data(pyr)

        if status_callback:
            status_callback.emit(
                f"  Data shape: {data_info['data_shape']}\n"
                f"  Spatial dims: {data_info['spatial_dims']}\n"
                f"  Channels: {data_info['num_channels']}\n"
                f"  3D: {data_info['is_3d']}\n"
                f"  Axes inferred: {data_info['axes_map']}")

        if progress_callback:
            progress_callback.emit(15)

        # STEP 3: VALIDATE COMPATIBILITY
        if status_callback:
            status_callback.emit(
                f"[Step 3/5] Validating model-data compatibility...")

        # Adjust channel count for validation if user limited c selection
        validation_data_info = data_info
        if self.axis_selection.get('c') and data_info.get('axes_map', {}).get('c') is not None:
            c_sel_valid = [i for i in self.axis_selection['c'] if 0 <= i < data_info['num_channels']]
            if c_sel_valid:
                validation_data_info = dict(data_info, num_channels=len(c_sel_valid))

        errors = _validate_compatibility(model_info, validation_data_info)
        if errors:
            error_msg = "COMPATIBILITY ERRORS:\n" + "\n".join(f"  - {e}"
                                                              for e in errors)
            if status_callback:
                status_callback.emit(error_msg)
            raise RuntimeError(error_msg)

        if status_callback:
            status_callback.emit("  ✓ Model and data are compatible")

        if progress_callback:
            progress_callback.emit(20)

        # STEP 4: PREPARE INFERENCE STRATEGY
        if status_callback:
            status_callback.emit(f"[Step 4/5] Preparing inference strategy...")

        is_3d           = model_info['is_3d']
        halo_map        = model_info['halos']
        c_in            = model_info['channels_in']
        c_out           = model_info['channels_out']
        fixed_tile_size = model_info.get('fixed_tile_size', {})
        min_tile_size   = model_info.get('min_tile_size',   {})
        tile_step       = model_info.get('tile_step',       {})

        # Calculate base region size from memory budget
        base_region_size = self._calculate_region_size(4, is_3d) if self.region_memory_mb else 128

        def _region_size_for_axis(ax_char):
            """Return the tile size to use for this spatial axis, respecting model constraints."""
            if ax_char in fixed_tile_size:
                return fixed_tile_size[ax_char]
            if ax_char in min_tile_size:
                ax_mn   = min_tile_size[ax_char]
                ax_step = tile_step.get(ax_char, ax_mn)
                if base_region_size <= ax_mn:
                    return ax_mn
                # Round up to nearest valid size: min + N*step
                import math as _m
                n = _m.floor((base_region_size - ax_mn) / ax_step)
                return ax_mn + n * ax_step
            return base_region_size

        if status_callback:
            tile_info = {ax: _region_size_for_axis(ax) for ax in ('z', 'y', 'x') if ax in model_info['spatial_axes']}
            strategy_msg = (
                f"  Base region size: {base_region_size}\n"
                f"  Effective tile sizes: {tile_info}\n"
                f"  Fixed constraints: {fixed_tile_size}\n"
                f"  Min/step constraints: min={min_tile_size} step={tile_step}\n"
                f"  {'Applying 2D model slice-by-slice' if not is_3d and data_info['is_3d'] else 'Direct processing'}"
            )
            status_callback.emit(strategy_msg)

        if progress_callback:
            progress_callback.emit(25)

        # STEP 5: EXECUTE INFERENCE
        if status_callback:
            status_callback.emit(
                f"[Step 5/5] Running inference on finest resolution level only...")

        # Only run ML inference on level 0 (finest); coarser levels are
        # derived by simple 2× downsampling — avoids N× redundant inference.
        inference_paths  = pyr.resolution_paths[:1]
        all_paths        = pyr.resolution_paths
        total_paths      = len(all_paths)
        axis_order = pyr.axis_order

        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        out_grp = zarr.open_group(output_path, mode='w')
        multiscales_datasets = []

        for level_idx, pth in enumerate(all_paths):
            if level_idx > 0:
                # Coarser levels: downsample the level-0 output instead of
                # running inference again (fast, avoids N× redundant work).
                if status_callback:
                    status_callback.emit(
                        f"  Level {level_idx + 1}/{total_paths}: downsampling from level 0 (skipping inference)")
                try:
                    src = np.array(out_grp[all_paths[0]][:], dtype=np.float32)
                    # Downsample each spatial axis by 2^level_idx using striding
                    factor = 2 ** level_idx
                    slc = tuple(
                        slice(None, None, factor) if c in ('z', 'y', 'x') and i < src.ndim else slice(None)
                        for i, c in enumerate(axis_order[:src.ndim])
                    )
                    ds_data = src[slc]
                    out_grp.create_dataset(pth, data=ds_data, overwrite=True)
                except Exception:
                    pass  # non-critical; coarser levels are optional

                scale = pyr.get_scale(pth)
                translation = pyr.get_translation(pth)
                ds_entry = {"path": pth, "coordinateTransformations": [{"type": "scale", "scale": list(scale)}]}
                if translation is not None:
                    ds_entry["coordinateTransformations"].append({"type": "translation", "translation": list(translation)})
                multiscales_datasets.append(ds_entry)
                if progress_callback:
                    progress_callback.emit(int(30 + (60 * (level_idx + 1) / total_paths)))
                continue

            if status_callback:
                status_callback.emit(
                    f"  Processing level {level_idx + 1}/{total_paths}: {pth}")

            print(
                f"\n[DEBUG] Processing level {level_idx + 1}/{total_paths}: {pth}"
            )

            # Get input layer at this resolution level
            layer = pyr.layers[pth]
            if isinstance(layer, zarr.Array):
                input_arr = layer
                input_chunks = layer.chunks
            elif isinstance(layer, da.Array):
                input_arr = np.array(layer)
                input_chunks = layer.chunks
            else:
                input_arr = np.array(layer)
                input_chunks = None

            input_shape = input_arr.shape
            ndim = len(input_shape)

            print(f"[DEBUG] Input shape: {input_shape}, ndim: {ndim}")
            print(f"[DEBUG] axis_order: {axis_order}")

            # Build output shape: same as input but with c_out channels
            output_shape = list(input_shape)
            c_ax_idx = data_info['axes_map'].get(
                'c') if data_info['axes_map'] else None

            if c_ax_idx is not None and c_out != input_shape[c_ax_idx]:
                output_shape[c_ax_idx] = c_out

            # ── Axis selection ──────────────────────────────────────────────
            # Compute z/t/c selection bounds for this pyramid level.
            # Indices the user specified are in root-level coordinates; scale
            # them proportionally for coarser pyramid levels.
            root_shape = pyr.layers[pyr.resolution_paths[0]].shape
            ax_sel = self.axis_selection or {}

            z_sel_start = None   # first z index to read (input coords)
            z_sel_end   = None   # one-past-last z index to read
            z_sel_offset = 0     # subtract this from read index → write index
            t_selected  = None   # list of t indices to read (or None = all)
            c_selected  = None   # list of c indices to read (or None = all)

            def _scale_sel(sel_indices, root_ax_size, level_ax_size):
                """Map root-level selection indices to this pyramid level."""
                if root_ax_size <= 0:
                    return None
                scale = level_ax_size / root_ax_size
                mapped = sorted(
                    set(max(0, min(int(i * scale), level_ax_size - 1))
                        for i in sel_indices if 0 <= i < root_ax_size)
                )
                return mapped if mapped and len(mapped) < level_ax_size else None

            if 'z' in ax_sel and 'z' in data_info['axes_map']:
                z_dim = data_info['axes_map']['z']
                root_z = root_shape[z_dim] if z_dim < len(root_shape) else input_shape[z_dim]
                z_mapped = _scale_sel(ax_sel['z'], root_z, input_shape[z_dim])
                if z_mapped:
                    z_sel_start  = z_mapped[0]
                    z_sel_end    = z_mapped[-1] + 1
                    z_sel_offset = z_sel_start
                    output_shape[z_dim] = z_sel_end - z_sel_start

            if 't' in ax_sel and 't' in data_info['axes_map']:
                t_dim = data_info['axes_map']['t']
                root_t = root_shape[t_dim] if t_dim < len(root_shape) else input_shape[t_dim]
                t_mapped = _scale_sel(ax_sel['t'], root_t, input_shape[t_dim])
                if t_mapped:
                    t_selected = t_mapped
                    output_shape[t_dim] = len(t_selected)

            if 'c' in ax_sel and c_ax_idx is not None:
                c_size = input_shape[c_ax_idx]
                c_sel = sorted(set(i for i in ax_sel['c'] if 0 <= i < c_size))
                if c_sel and len(c_sel) < c_size:
                    c_selected = c_sel
                    # output c is c_out (model determines output channels)
                    output_shape[c_ax_idx] = c_out
            # ─────────────────────────────────────────────────────────────────

            # Use reasonable chunk sizes
            if input_chunks:
                output_chunks = list(input_chunks)
                if c_ax_idx is not None:
                    output_chunks[c_ax_idx] = min(output_chunks[c_ax_idx],
                                                  c_out)
                output_chunks = tuple(output_chunks)
            else:
                output_chunks = tuple(output_shape)

            output_zarr = out_grp.create_dataset(
                pth,
                shape=tuple(output_shape),
                chunks=output_chunks,
                dtype=np.float32,
                overwrite=True,
            )

            # Build map of dimension indices to axes
            dim_to_ax = {
                i: axis_order[i]
                for i in range(min(ndim, len(axis_order)))
            }

            # ── Load full level-0 data with axis selection applied ────────────
            try:
                from bioimageio.core import Tensor as BioTensor

                model_input_axes = model_info['input_axes']
                model_axes_no_batch = model_input_axes[1:] if model_input_axes.startswith('b') else model_input_axes

                # Build read slice (z-range + t/c selection)
                read_slc = [slice(None)] * ndim
                _use_oindex_r = False
                if z_sel_start is not None:
                    z_dim_idx = data_info['axes_map']['z']
                    read_slc[z_dim_idx] = slice(z_sel_start, z_sel_end)
                if t_selected is not None and 't' in data_info['axes_map']:
                    read_slc[data_info['axes_map']['t']] = t_selected
                    _use_oindex_r = True
                if c_selected is not None and c_ax_idx is not None:
                    read_slc[c_ax_idx] = c_selected
                    _use_oindex_r = True

                if _use_oindex_r and isinstance(input_arr, zarr.Array):
                    full_data = np.asarray(input_arr.oindex[tuple(read_slc)]).astype(np.float32)
                else:
                    full_data = np.array(input_arr[tuple(read_slc)]).astype(np.float32)

                print(f"[DEBUG] Full data loaded, shape: {full_data.shape}, axes: {axis_order[:ndim]}")

                # ── Reshape to match model input axes ────────────────────────
                current_axes = list(axis_order[:full_data.ndim])
                target_axes  = list(model_axes_no_batch)

                # 1. Trim channels to model c_in requirement
                if c_ax_idx is not None and c_ax_idx < full_data.ndim:
                    if full_data.shape[c_ax_idx] > c_in:
                        slc = [slice(None)] * full_data.ndim
                        slc[c_ax_idx] = slice(0, c_in)
                        full_data = full_data[tuple(slc)]

                # 2. Remove axes not in target (squeeze size-1 or drop t if not in model)
                for ax in list(current_axes):
                    if ax not in target_axes:
                        idx = current_axes.index(ax)
                        if full_data.shape[idx] == 1:
                            full_data = np.squeeze(full_data, axis=idx)
                            current_axes.pop(idx)
                        elif ax in ('t', 'b'):
                            # Take first frame if time/batch not wanted by model
                            slc = [slice(None)] * full_data.ndim
                            slc[idx] = 0
                            full_data = full_data[tuple(slc)]
                            current_axes.pop(idx)

                # 3. Add axes missing in data but required by model
                for ax in target_axes:
                    if ax not in current_axes:
                        pos = min(target_axes.index(ax), full_data.ndim)
                        full_data = np.expand_dims(full_data, axis=pos)
                        current_axes.insert(pos, ax)

                # 4. Reorder to target axis order
                if current_axes != target_axes and set(current_axes) == set(target_axes):
                    perm = [current_axes.index(a) for a in target_axes]
                    full_data = np.transpose(full_data, perm)
                    current_axes = target_axes[:]

                print(f"[DEBUG] Data reshaped to model axes {target_axes}, shape: {full_data.shape}")

                # ── Construct bioimageio Tensor with named axes ───────────────
                input_tensor = BioTensor(full_data, dims=target_axes)

                # ── Determine block size for internal tiling ─────────────────
                # Use blocksize_parameter (multiplier of model's min tile size)
                base_region = self._calculate_region_size(4, is_3d)
                spatial_in_model = [a for a in target_axes if a in ('x', 'y', 'z')]
                if spatial_in_model:
                    model_min_spatial = min(
                        min_tile_size.get(a, 32) for a in spatial_in_model
                    )
                    blocksize_param = max(1, base_region // max(1, model_min_spatial))
                else:
                    blocksize_param = 1

                if status_callback:
                    status_callback.emit(
                        f"  Running inference (block multiplier={blocksize_param}, effective ~{base_region}px/axis)...")

                # ── Single predict call — bioimageio handles all tiling ───────
                if getattr(self, '_stop_requested', False):
                    raise InterruptedError("Inference cancelled by user")

                if progress_callback:
                    progress_callback.emit(int(30 + 25 * (level_idx / max(total_paths, 1))))

                def _run_predict(pipeline, tensor, bparam, btarget_axes,
                                 bfixed, bmin, bstep, bbase, bfull_data):
                    """Try blocksize_parameter first; fall back to input_block_shape
                    for v0_4 models that only support predict_sample_with_fixed_blocking."""
                    try:
                        return bio_predict(model=pipeline,
                                           inputs=tensor,
                                           blocksize_parameter=bparam)
                    except NotImplementedError:
                        # v0_4 models: build explicit per-axis block shape.
                        # Use the outer-scope `model` (the loaded description) to
                        # get the actual tensor member ID — v0.5 uses .id, v0.4 uses .name.
                        try:
                            inp0 = model.inputs[0]
                            input_id = str(
                                getattr(inp0, 'id', None)
                                or getattr(inp0, 'name', None)
                                or 'input'
                            )
                        except Exception:
                            input_id = 'input'
                        per_ax = {}
                        for ax in btarget_axes:
                            if ax in bfixed:
                                per_ax[ax] = bfixed[ax]
                            elif ax in bmin:
                                mn   = bmin[ax]
                                step = bstep.get(ax, mn)
                                per_ax[ax] = mn + max(0, bparam - 1) * step
                            elif ax in ('x', 'y', 'z'):
                                per_ax[ax] = bbase
                            else:
                                # non-spatial: use full extent
                                per_ax[ax] = bfull_data.shape[btarget_axes.index(ax)]
                        if status_callback:
                            status_callback.emit(
                                f"  (v0.4 model — using fixed block shape: {per_ax})")
                        return bio_predict(model=pipeline,
                                           inputs=tensor,
                                           input_block_shape={input_id: per_ax})

                pred = _run_predict(prediction_pipeline, input_tensor,
                                    blocksize_param, target_axes,
                                    fixed_tile_size, min_tile_size, tile_step,
                                    base_region, full_data)

                if progress_callback:
                    progress_callback.emit(int(55 + 25 * (level_idx / max(total_paths, 1))))

                out_key = list(pred.members.keys())[0]
                out_tensor = pred.members[out_key]
                out_arr = np.array(out_tensor.data, dtype=np.float32)
                print(f"[DEBUG] Model output shape: {out_arr.shape}, dims: {list(out_tensor.dims)}")

                # ── Reorder output back to data axis order ────────────────────
                if hasattr(out_spec, 'axes') if (out_spec := (model.outputs[0] if hasattr(model, 'outputs') and model.outputs else None)) else False:
                    if isinstance(out_spec.axes, str):
                        out_model_ax = list(out_spec.axes.lstrip('b'))
                    else:
                        out_model_ax = [str(ax.id) for ax in out_spec.axes if str(ax.type) != 'batch']
                else:
                    out_model_ax = list(out_tensor.dims)

                # Align out_model_ax → data axis order (axis_order)
                data_out_axes = [a for a in axis_order[:ndim]]
                # Replace c count discrepancies
                out_reordered = out_arr
                out_current = list(out_model_ax)

                # Squeeze extra batch dim if present
                if out_reordered.ndim == len(out_current) + 1:
                    out_reordered = out_reordered[0]

                # Remove axes not in data_out_axes
                for ax in list(out_current):
                    if ax not in data_out_axes:
                        idx2 = out_current.index(ax)
                        if out_reordered.shape[idx2] == 1:
                            out_reordered = np.squeeze(out_reordered, axis=idx2)
                            out_current.pop(idx2)

                # Add missing data axes (size 1)
                for ax in data_out_axes:
                    if ax not in out_current:
                        pos2 = min(data_out_axes.index(ax), out_reordered.ndim)
                        out_reordered = np.expand_dims(out_reordered, axis=pos2)
                        out_current.insert(pos2, ax)

                # Reorder to data_out_axes
                if out_current != data_out_axes and set(out_current) == set(data_out_axes):
                    perm2 = [out_current.index(a) for a in data_out_axes]
                    out_reordered = np.transpose(out_reordered, perm2)

                # Trim/pad c dim to match output_zarr expected shape
                if c_ax_idx is not None and c_ax_idx < out_reordered.ndim:
                    actual_c = out_reordered.shape[c_ax_idx]
                    expected_c = output_shape[c_ax_idx]
                    if actual_c > expected_c:
                        slc = [slice(None)] * out_reordered.ndim
                        slc[c_ax_idx] = slice(0, expected_c)
                        out_reordered = out_reordered[tuple(slc)]
                    elif actual_c < expected_c:
                        pad = [(0, 0)] * out_reordered.ndim
                        pad[c_ax_idx] = (0, expected_c - actual_c)
                        out_reordered = np.pad(out_reordered, pad)

                # Trim spatial dims to output_shape (predict may pad internally)
                trim_slc = tuple(slice(0, s) for s in output_shape)
                out_reordered = out_reordered[trim_slc]

                output_zarr[:] = out_reordered
                print(f"[DEBUG] Level {level_idx} written, shape: {out_reordered.shape}")

            except InterruptedError:
                raise
            except Exception as e:
                if status_callback:
                    status_callback.emit(f"  Error processing level: {str(e)}")
                raise

            # Collect metadata for this level
            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            ds_entry = {
                "path":
                pth,
                "coordinateTransformations": [
                    {
                        "type": "scale",
                        "scale": list(scale)
                    },
                ]
            }
            if translation is not None:
                ds_entry["coordinateTransformations"].append({
                    "type":
                    "translation",
                    "translation":
                    list(translation)
                })
            multiscales_datasets.append(ds_entry)

            if progress_callback:
                progress = int(30 + (60 * (level_idx + 1) / total_paths))
                progress_callback.emit(progress)

        # Apply postprocessing (thresholding) if specified
        if self.postprocess_threshold is not None:
            if status_callback:
                status_callback.emit(
                    f"Applying threshold ({self.postprocess_threshold}) for binary output..."
                )
            for pth in list(out_grp.keys()):
                arr = out_grp[pth]
                data = arr[:]
                binary = (data > self.postprocess_threshold).astype(np.float32)
                arr[:] = binary

        if status_callback:
            status_callback.emit("Writing OME-Zarr metadata...")

        if progress_callback:
            progress_callback.emit(85)

        axis_type_map = {
            't': 'time',
            'c': 'channel',
            'z': 'space',
            'y': 'space',
            'x': 'space',
        }
        axis_unit_map = {
            't': 'second',
            'c': 'channel',
            'z': 'micrometer',
            'y': 'micrometer',
            'x': 'micrometer',
        }
        if hasattr(pyr, 'unit_list') and pyr.unit_list:
            for i, ax_char in enumerate(axis_order):
                if i < len(pyr.unit_list):
                    axis_unit_map[ax_char] = pyr.unit_list[i]

        axes_meta = []
        for ax_char in axis_order:
            axes_meta.append({
                "name": ax_char,
                "type": axis_type_map.get(ax_char, "space"),
                "unit": axis_unit_map.get(ax_char, "pixel"),
            })

        multiscales = [{
            "axes": axes_meta,
            "datasets": multiscales_datasets,
            "name": None,
            "version": "0.4",
        }]

        out_grp.attrs['multiscales'] = multiscales

        if progress_callback:
            progress_callback.emit(95)

        self.output_pyramid = Pyramid()
        self.output_pyramid.from_zarr(output_path)

        if progress_callback:
            progress_callback.emit(100)

        if status_callback:
            status_callback.emit("ML inference complete!")

        return self.output_pyramid

    def _run_chunk_processing(self,
                              output_path,
                              process_fn,
                              progress_callback=None,
                              status_callback=None,
                              output_dtype=None):
        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)

        output_pyr = Pyramid()
        if not output_pyr.has_axes:
            output_pyr.parse_axes(pyr.axis_order, unit_list=pyr.unit_list)

        for i, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(
                    f"Processing resolution level {pth} ({i+1}/{total_paths})..."
                )

            layer = pyr.layers[pth]
            chunks = pyr.array_meta[pth].get('chunks', None)

            if isinstance(layer, zarr.Array):
                dask_layer = da.from_zarr(layer, chunks=chunks)
            elif isinstance(layer, np.ndarray):
                dask_layer = da.from_array(layer,
                                           chunks=chunks if chunks else 'auto')
            elif isinstance(layer, da.Array):
                dask_layer = layer
            else:
                dask_layer = da.from_array(np.array(layer),
                                           chunks=chunks if chunks else 'auto')

            # Apply axis selection (t, c, z) before processing
            if self.axis_selection:
                axes_map_local = {ax: idx for idx, ax in enumerate(pyr.axis_order)
                                  if idx < dask_layer.ndim}
                for ax_char in ('t', 'c', 'z'):
                    if ax_char not in self.axis_selection or ax_char not in axes_map_local:
                        continue
                    ax_dim = axes_map_local[ax_char]
                    ax_size = dask_layer.shape[ax_dim]
                    sel = sorted(set(idx for idx in self.axis_selection[ax_char]
                                     if 0 <= idx < ax_size))
                    if sel and len(sel) < ax_size:
                        slc = tuple(sel if d == ax_dim else slice(None)
                                    for d in range(dask_layer.ndim))
                        dask_layer = dask_layer[slc]

            dtype = output_dtype if output_dtype else dask_layer.dtype
            processed = dask_layer.map_blocks(process_fn,
                                              dtype=dtype,
                                              meta=np.array([], dtype=dtype))

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            if output_dtype:
                zarr_meta['dtype'] = output_dtype
            output_pyr.add_layer(processed,
                                 pth,
                                 scale,
                                 translation,
                                 zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (i + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit(
                "Saving output OME-Zarr with all resolution levels...")

        if progress_callback:
            progress_callback.emit(85)

        try:
            output_pyr.retag(pyr.tag)
        except Exception:
            pass
        output_pyr.to_zarr(output_path, overwrite=True)

        if progress_callback:
            progress_callback.emit(95)

        if status_callback:
            status_callback.emit(f"Output saved to {output_path}")

        self.output_pyramid = Pyramid()
        self.output_pyramid.from_zarr(output_path)

        if progress_callback:
            progress_callback.emit(100)

        if status_callback:
            status_callback.emit("Processing complete!")

        return self.output_pyramid

    def _demo_filter(self, block):
        from scipy.ndimage import gaussian_filter
        if block.size == 0:
            return block
        if block.ndim >= 2:
            filtered = gaussian_filter(block.astype(np.float64), sigma=1.0)
            return filtered.astype(block.dtype)
        return block

    def _cell_segmentation(self, block):
        from skimage.filters import threshold_otsu
        from skimage.morphology import remove_small_objects, binary_opening, disk
        from skimage.measure import label
        from skimage.segmentation import watershed
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        from skimage.feature import peak_local_max

        if block.size == 0:
            return block.astype(np.uint16)

        if block.ndim < 2:
            return block.astype(np.uint16)

        original_shape = block.shape
        if block.ndim > 2:
            spatial_shape = block.shape[-2:]
            block_flat = block.reshape(-1, *spatial_shape)
        else:
            block_flat = block[np.newaxis, ...]

        results = []
        for slice_2d in block_flat:
            smoothed = gaussian_filter(slice_2d.astype(np.float64), sigma=2.0)

            if smoothed.max() == smoothed.min():
                results.append(
                    np.zeros(
                        spatial_shape if block.ndim > 2 else block.shape[-2:],
                        dtype=np.uint16))
                continue

            try:
                thresh = threshold_otsu(smoothed)
            except ValueError:
                results.append(np.zeros(slice_2d.shape, dtype=np.uint16))
                continue

            binary = smoothed > thresh
            binary = binary_opening(binary, disk(2))
            binary = remove_small_objects(binary, min_size=50)

            distance = distance_transform_edt(binary)

            coords = peak_local_max(distance, min_distance=10, labels=binary)
            if len(coords) == 0:
                labels = label(binary).astype(np.uint16)
            else:
                markers = np.zeros(distance.shape, dtype=np.int32)
                for idx, (r, c) in enumerate(coords, start=1):
                    markers[r, c] = idx
                labels = watershed(-distance, markers,
                                   mask=binary).astype(np.uint16)

            results.append(labels)

        result = np.stack(results, axis=0)
        result = result.reshape(original_shape)
        return result.astype(np.uint16)

    def _edge_detection(self, block):
        from skimage.filters import sobel
        from scipy.ndimage import gaussian_filter

        if block.size == 0:
            return block

        if block.ndim < 2:
            return block

        original_shape = block.shape
        if block.ndim > 2:
            spatial_shape = block.shape[-2:]
            block_flat = block.reshape(-1, *spatial_shape)
        else:
            block_flat = block[np.newaxis, ...]

        results = []
        for slice_2d in block_flat:
            smoothed = gaussian_filter(slice_2d.astype(np.float64), sigma=1.0)
            edges = sobel(smoothed)
            if edges.max() > 0:
                edges = (edges / edges.max() *
                         np.iinfo(block.dtype).max).astype(block.dtype)
            else:
                edges = edges.astype(block.dtype)
            results.append(edges)

        result = np.stack(results, axis=0)
        result = result.reshape(original_shape)
        return result
