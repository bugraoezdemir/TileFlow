import os
import numpy as np
import dask.array as da
import zarr
from ome_zarr_pyramid.core.pyramid import Pyramid
from typing import Dict, Set, Tuple, List


def _analyze_model_metadata(model):
    """
    Comprehensive analysis of model requirements.
    Returns detailed spec of what model expects.
    """
    input_spec = model.inputs[0]
    output_spec = model.outputs[0]

    # Parse input axes
    if isinstance(input_spec.axes, str):
        input_axes = input_spec.axes
    else:
        input_axes = ''.join([str(ax.id) for ax in input_spec.axes])

    # Extract spatial dimensions
    spatial_axes = set()
    for ch in input_axes:
        if ch in ('x', 'y', 'z'):
            spatial_axes.add(ch)

    # Extract channel count
    channels_in = 1
    if isinstance(input_spec.axes, str):
        if 'c' in input_axes:
            c_idx = input_axes.index('c')
            if hasattr(input_spec.shape, '__getitem__'):
                channels_in = input_spec.shape[c_idx]
    else:
        for ax in input_spec.axes:
            if str(ax.type) == 'channel' and hasattr(ax, 'size'):
                channels_in = int(ax.size)

    # Extract output channel count
    channels_out = channels_in
    if hasattr(output_spec, 'size') and isinstance(output_spec.size, int):
        channels_out = int(output_spec.size)
    else:
        if isinstance(output_spec.axes, str):
            out_axes = output_spec.axes
        else:
            out_axes = ''.join([str(ax.id) for ax in output_spec.axes])
        if 'c' in out_axes and hasattr(output_spec, 'shape'):
            c_idx = out_axes.index('c')
            if hasattr(output_spec.shape, '__getitem__'):
                channels_out = output_spec.shape[c_idx]

    # Extract halos
    halos = {}
    if hasattr(output_spec, 'halo') and output_spec.halo:
        if isinstance(output_spec.axes, str):
            out_axes = output_spec.axes
        else:
            out_axes = ''.join([str(ax.id) for ax in output_spec.axes])
        for i, ch in enumerate(out_axes):
            if ch in spatial_axes and i < len(output_spec.halo):
                h = output_spec.halo[i]
                if h and h > 0:
                    halos[ch] = int(h)

    return {
        'input_axes': input_axes,
        'spatial_axes': spatial_axes,
        'channels_in': int(channels_in),
        'channels_out': int(channels_out),
        'halos': halos,
        'is_3d': 'z' in spatial_axes,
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
            pass  # Can use first channel
        else:
            errors.append(
                f"Channel mismatch: model expects {model_channels_in} but data has {data_channels}"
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
        self.num_threads = num_threads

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
        self.model_info = model_info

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

        # Clamp to reasonable bounds
        region_size = max(32, min(region_size, 512))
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
        from bioimageio.core import load_description, predict as bio_predict
        import itertools
        import math
        import shutil
        import copy

        model_id = self.model_info.get("nickname",
                                       self.model_info.get("id", ""))

        # STEP 1: ANALYZE MODEL
        if status_callback:
            status_callback.emit(
                f"[Step 1/5] Loading and analyzing model '{model_id}'...")
            status_callback.emit(f"  Device: {self.device}")

        model = load_description(model_id)

        available_runtimes = []
        missing_runtimes = []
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
        try:
            import tensorflow
            available_runtimes.append("tensorflow")
        except ImportError:
            missing_runtimes.append("tensorflow (pip install tensorflow)")

        if hasattr(model, 'weights'):
            weight_formats = {}
            for fmt_name, fmt_val in model.weights:
                if fmt_val is not None:
                    weight_formats[fmt_name] = fmt_val

            if not weight_formats:
                raise RuntimeError(
                    f"Model '{model_id}' has no weight files available."
                )

            format_to_runtime = {
                'pytorch_state_dict': 'pytorch',
                'torchscript': 'pytorch',
                'onnx': 'onnx',
                'tensorflow_saved_model_bundle': 'tensorflow',
                'keras_hdf5': 'tensorflow',
                'tensorflow_js': 'tensorflow',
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
                    f"  - Install the required runtime (e.g. pip install tensorflow)\n"
                    f"  - Choose a model that has PyTorch or ONNX weights"
                )

            if status_callback:
                status_callback.emit(
                    f"  Weight formats: {', '.join(weight_formats.keys())}")
                status_callback.emit(
                    f"  Compatible runtime: {', '.join(sorted(compatible))}")

        model_info = _analyze_model_metadata(model)

        if status_callback:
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

        errors = _validate_compatibility(model_info, data_info)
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

        is_3d = model_info['is_3d']
        halo_map = model_info['halos']
        c_in = model_info['channels_in']
        c_out = model_info['channels_out']

        # Calculate region size from memory budget if provided, otherwise use default
        if self.region_memory_mb:
            # Get dtype from input
            input_shape = self.input_pyramid.shape
            dtype_itemsize = 4  # float32 default
            region_size = self._calculate_region_size(dtype_itemsize, is_3d)
        else:
            # Default region size
            region_size = 128

        if status_callback:
            strategy_msg = (
                f"  Region size: {region_size}\n"
                f"  Will process in regions to keep memory ~{self.region_memory_mb}MB per region\n"
                f"  {'Applying 2D model slice-by-slice' if not is_3d and data_info['is_3d'] else 'Direct processing'}"
            )
            status_callback.emit(strategy_msg)

        if progress_callback:
            progress_callback.emit(25)

        # STEP 5: EXECUTE INFERENCE
        if status_callback:
            status_callback.emit(
                f"[Step 5/5] Running inference on all pyramid levels...")

        # Prepare output
        total_paths = len(pyr.resolution_paths)
        axis_order = pyr.axis_order

        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        out_grp = zarr.open_group(output_path, mode='w')
        multiscales_datasets = []

        for level_idx, pth in enumerate(pyr.resolution_paths):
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

            # Initialize output array with same shape as input (but c_out channels)
            output_shape = list(input_shape)
            c_ax_idx = data_info['axes_map'].get(
                'c') if data_info['axes_map'] else None

            print(
                f"[DEBUG] c_ax_idx: {c_ax_idx}, axes_map: {data_info['axes_map']}"
            )
            print(
                f"[DEBUG] c_out: {c_out}, is_3d: {is_3d}, data_is_3d: {data_info['is_3d']}"
            )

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

            # Process the data using region-based tiling to keep memory bounded
            # Break spatial dimensions into ~1-2GB regions
            try:
                import math

                # Determine region sizes for each spatial dimension
                spatial_axes_list = []
                for axis_char in ['z', 'y', 'x']:
                    if axis_char in data_info['axes_map']:
                        spatial_axes_list.append(
                            (axis_char, data_info['axes_map'][axis_char]))

                print(f"[DEBUG] Spatial axes: {spatial_axes_list}")

                # Simple tiling: break each spatial dimension into regions
                region_sizes = {}
                for axis_char, axis_idx in spatial_axes_list:
                    region_sizes[
                        axis_char] = region_size  # Use calculated region size

                print(f"[DEBUG] Region sizes: {region_sizes}")

                # Generate all region coordinates
                z_ranges = []
                y_ranges = []
                x_ranges = []

                if 'z' in data_info['axes_map']:
                    z_idx = data_info['axes_map']['z']
                    z_size = input_shape[z_idx]
                    for z_start in range(0, z_size,
                                         region_sizes.get('z', z_size)):
                        z_end = min(z_start + region_sizes.get('z', z_size),
                                    z_size)
                        z_ranges.append((z_start, z_end))
                else:
                    z_ranges = [(None, None)]

                if 'y' in data_info['axes_map']:
                    y_idx = data_info['axes_map']['y']
                    y_size = input_shape[y_idx]
                    for y_start in range(0, y_size,
                                         region_sizes.get('y', y_size)):
                        y_end = min(y_start + region_sizes.get('y', y_size),
                                    y_size)
                        y_ranges.append((y_start, y_end))
                else:
                    y_ranges = [(None, None)]

                if 'x' in data_info['axes_map']:
                    x_idx = data_info['axes_map']['x']
                    x_size = input_shape[x_idx]
                    for x_start in range(0, x_size,
                                         region_sizes.get('x', x_size)):
                        x_end = min(x_start + region_sizes.get('x', x_size),
                                    x_size)
                        x_ranges.append((x_start, x_end))
                else:
                    x_ranges = [(None, None)]

                total_regions = len(z_ranges) * len(y_ranges) * len(x_ranges)
                region_count = 0

                print(f"[DEBUG] Total regions to process: {total_regions}")

                # Process each region
                for z_start, z_end in z_ranges:
                    for y_start, y_end in y_ranges:
                        for x_start, x_end in x_ranges:
                            region_count += 1
                            print(
                                f"[DEBUG] Processing region {region_count}/{total_regions}: Z({z_start}:{z_end}) Y({y_start}:{y_end}) X({x_start}:{x_end})"
                            )

                            # Build slices for this region
                            read_slc = [slice(None)] * ndim
                            if z_start is not None:
                                z_idx = data_info['axes_map']['z']
                                read_slc[z_idx] = slice(z_start, z_end)
                            if y_start is not None:
                                y_idx = data_info['axes_map']['y']
                                read_slc[y_idx] = slice(y_start, y_end)
                            if x_start is not None:
                                x_idx = data_info['axes_map']['x']
                                read_slc[x_idx] = slice(x_start, x_end)

                            # Load this region only
                            region_data = np.array(
                                input_arr[tuple(read_slc)]).astype(np.float32)
                            print(
                                f"[DEBUG] Region data shape: {region_data.shape}, min: {region_data.min()}, max: {region_data.max()}"
                            )

                            model_input_axes = model_info['input_axes']
                            if model_input_axes.startswith('b'):
                                model_axes_no_batch = model_input_axes[1:]
                            else:
                                model_axes_no_batch = model_input_axes

                            channels_for_model = region_data
                            if c_ax_idx is not None and channels_for_model.ndim > 2:
                                slc = [slice(None)] * channels_for_model.ndim
                                slc[c_ax_idx] = slice(
                                    0,
                                    min(c_in,
                                        channels_for_model.shape[c_ax_idx]))
                                channels_for_model = channels_for_model[tuple(slc)]
                                print(
                                    f"[DEBUG] Channels extracted for model: {channels_for_model.shape}"
                                )

                            current_axes = []
                            for ax_char in axis_order:
                                if ax_char in ('y', 'x'):
                                    current_axes.append(ax_char)
                                elif ax_char == 'z' and z_start is not None:
                                    current_axes.append('z')
                                elif ax_char == 'c':
                                    current_axes.append('c')

                            tensor = channels_for_model

                            model_needs_channel = 'c' in model_axes_no_batch
                            has_channel = 'c' in current_axes

                            if model_needs_channel and not has_channel:
                                model_c_pos = list(model_axes_no_batch).index('c')
                                tensor = np.expand_dims(tensor, axis=model_c_pos if model_c_pos <= tensor.ndim else -1)
                                current_axes.insert(model_c_pos if model_c_pos <= len(current_axes) else len(current_axes), 'c')
                                print(f"[DEBUG] Added channel dim, shape: {tensor.shape}, axes: {current_axes}")

                            if not model_needs_channel and has_channel:
                                c_idx_local = current_axes.index('c')
                                if tensor.shape[c_idx_local] == 1:
                                    tensor = np.squeeze(tensor, axis=c_idx_local)
                                    current_axes.pop(c_idx_local)

                            target_axes = list(model_axes_no_batch)

                            if set(current_axes) == set(target_axes) and len(current_axes) == len(target_axes):
                                if current_axes != target_axes:
                                    perm = [current_axes.index(a) for a in target_axes]
                                    tensor = np.transpose(tensor, perm)
                                    print(f"[DEBUG] Transposed {current_axes} -> {target_axes}, shape: {tensor.shape}")
                            else:
                                extra = [a for a in current_axes if a not in target_axes]
                                for a in extra:
                                    idx_e = current_axes.index(a)
                                    if tensor.shape[idx_e] == 1:
                                        tensor = np.squeeze(tensor, axis=idx_e)
                                        current_axes.pop(idx_e)

                                missing = [a for a in target_axes if a not in current_axes]
                                for a in missing:
                                    target_pos = target_axes.index(a)
                                    insert_pos = min(target_pos, tensor.ndim)
                                    tensor = np.expand_dims(tensor, axis=insert_pos)
                                    current_axes.insert(insert_pos, a)

                                if set(current_axes) == set(target_axes) and current_axes != target_axes:
                                    perm = [current_axes.index(a) for a in target_axes]
                                    tensor = np.transpose(tensor, perm)

                                print(f"[DEBUG] Axes adjusted to {target_axes}, shape: {tensor.shape}")

                            model_input = tensor[np.newaxis, ...].astype(np.float32)

                            spatial_dims_for_pad = []
                            for i, a in enumerate(model_axes_no_batch):
                                if a in ('x', 'y', 'z'):
                                    spatial_dims_for_pad.append(i + 1)

                            padded_input, pad_slices = _pad_for_unet(
                                model_input, spatial_dims_for_pad, divisor=32)

                            print(
                                f"[DEBUG] data_axes={axis_order}, model_axes={model_input_axes}, padded shape: {padded_input.shape}"
                            )
                            pred = bio_predict(model=model,
                                               inputs=padded_input)
                            out_key = list(pred.members.keys())[0]
                            out_arr = pred.members[out_key].data.data
                            if hasattr(out_arr, 'numpy'):
                                out_arr = out_arr.numpy()
                            out_arr = np.array(out_arr, dtype=np.float32)
                            print(f"[DEBUG] Model output shape: {out_arr.shape}")

                            out_arr = out_arr[0]
                            out_arr = out_arr[tuple(pad_slices[1:])]
                            print(f"[DEBUG] After unpad: {out_arr.shape}")

                            if hasattr(model, 'outputs') and model.outputs:
                                out_spec = model.outputs[0]
                                if isinstance(out_spec.axes, str):
                                    out_model_axes = out_spec.axes
                                else:
                                    out_model_axes = ''.join([str(ax.id) for ax in out_spec.axes])
                                if out_model_axes.startswith('b'):
                                    out_axes_nb = list(out_model_axes[1:])
                                else:
                                    out_axes_nb = list(out_model_axes)

                                data_target = []
                                for ax_char in axis_order:
                                    if ax_char in ('y', 'x'):
                                        data_target.append(ax_char)
                                    elif ax_char == 'z' and z_start is not None:
                                        data_target.append('z')
                                    elif ax_char == 'c':
                                        data_target.append('c')

                                if 'c' in out_axes_nb and 'c' not in data_target:
                                    c_idx_out = out_axes_nb.index('c')
                                    if out_arr.shape[c_idx_out] == 1:
                                        out_arr = np.squeeze(out_arr, axis=c_idx_out)
                                        out_axes_nb.pop(c_idx_out)

                                if 'c' not in out_axes_nb and 'c' in data_target:
                                    data_target = [a for a in data_target if a != 'c']

                                if set(out_axes_nb) == set(data_target) and out_axes_nb != data_target and len(out_axes_nb) == len(data_target):
                                    perm = [out_axes_nb.index(a) for a in data_target]
                                    out_arr = np.transpose(out_arr, perm)
                                    print(f"[DEBUG] Output transposed {out_axes_nb} -> {data_target}, shape: {out_arr.shape}")

                            write_slc = [slice(None)] * ndim
                            if z_start is not None:
                                write_slc[z_idx] = slice(z_start, z_end)
                            if y_start is not None:
                                write_slc[y_idx] = slice(y_start, y_end)
                            if x_start is not None:
                                write_slc[x_idx] = slice(x_start, x_end)

                            output_zarr[tuple(write_slc)] = out_arr
                            print(
                                f"[DEBUG] Region {region_count} written successfully"
                            )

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
            for pth in pyr.resolution_paths:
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
