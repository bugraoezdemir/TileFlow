import os
import numpy as np
import dask.array as da
import zarr
from ome_zarr_pyramid.core.pyramid import Pyramid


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
        "description": "Segments cells using adaptive thresholding and watershed algorithm",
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
    def __init__(self):
        self.input_pyramid = None
        self.output_pyramid = None
        self.model_info = None
        self._model_loaded = False
        self.postprocess_threshold = None

    def set_input(self, pyramid):
        self.input_pyramid = pyramid

    def set_model(self, model_info):
        self.model_info = model_info

    @staticmethod
    def get_builtin_models():
        return BUILTIN_MODELS

    def run_inference(self, output_path, progress_callback=None, status_callback=None):
        if self.input_pyramid is None:
            raise ValueError("No input dataset loaded.")
        if self.model_info is None:
            raise ValueError("No model selected.")

        if status_callback:
            status_callback.emit("Preparing inference pipeline...")

        model_id = self.model_info.get("id", "")

        if model_id == "cell_segmentation":
            return self._run_chunk_processing(
                output_path, self._cell_segmentation,
                progress_callback, status_callback,
                output_dtype=np.uint16
            )
        elif model_id == "edge_detection":
            return self._run_chunk_processing(
                output_path, self._edge_detection,
                progress_callback, status_callback
            )
        elif model_id == "demo_gaussian":
            return self._run_chunk_processing(
                output_path, self._demo_filter,
                progress_callback, status_callback
            )
        else:
            try:
                result = self._run_with_bioimageio(output_path, progress_callback, status_callback)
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
                    f"Try a different model."
                ) from e
            except Exception as e:
                model_name = self.model_info.get("name", self.model_info.get("id", "unknown"))
                raise RuntimeError(
                    f"Failed to run model '{model_name}':\n{str(e)}"
                ) from e

    @staticmethod
    def _parse_model_metadata(model):
        input_spec = model.inputs[0]
        output_spec = model.outputs[0]

        in_axes_str = input_spec.axes if isinstance(input_spec.axes, str) else None
        out_axes_str = output_spec.axes if isinstance(output_spec.axes, str) else None
        in_shape = list(input_spec.shape) if hasattr(input_spec, 'shape') and input_spec.shape else []

        out_shape_raw = output_spec.shape if hasattr(output_spec, 'shape') and output_spec.shape else None
        out_shape = []
        out_shape_implicit = False
        if out_shape_raw is not None:
            if hasattr(out_shape_raw, 'reference_tensor'):
                out_shape_implicit = True
                out_shape_scale = list(out_shape_raw.scale) if hasattr(out_shape_raw, 'scale') else []
                out_shape_offset = list(out_shape_raw.offset) if hasattr(out_shape_raw, 'offset') else []
            else:
                out_shape = list(out_shape_raw)

        tile_size_map = {}

        if in_axes_str:
            spatial_chars = set()
            for ch in in_axes_str:
                if ch in ('x', 'y', 'z'):
                    spatial_chars.add(ch)
            model_spatial_ids = spatial_chars
            is_3d = 'z' in spatial_chars

            halo_map = {}
            if hasattr(output_spec, 'halo') and output_spec.halo:
                for i, ch in enumerate(out_axes_str or in_axes_str):
                    if ch in spatial_chars and i < len(output_spec.halo):
                        h = output_spec.halo[i]
                        if h and h > 0:
                            halo_map[ch] = int(h)

            def _safe_int(val):
                if isinstance(val, (int, float)):
                    return int(val)
                return None

            c_in = 1
            c_out = 1
            if 'c' in in_axes_str and in_shape:
                c_idx = in_axes_str.index('c')
                if c_idx < len(in_shape):
                    v = _safe_int(in_shape[c_idx])
                    if v is not None:
                        c_in = v
            if out_axes_str and 'c' in out_axes_str:
                c_idx = out_axes_str.index('c')
                if out_shape_implicit:
                    if c_idx < len(out_shape_scale):
                        s = out_shape_scale[c_idx]
                        o = out_shape_offset[c_idx] if c_idx < len(out_shape_offset) else 0
                        c_out = max(1, int(c_in * s + 2 * o))
                elif out_shape and c_idx < len(out_shape):
                    v = _safe_int(out_shape[c_idx])
                    if v is not None:
                        c_out = v
            if c_out == 1 and c_in > 1:
                c_out = c_in

            min_tile = 64
            tile_step = 16
            fixed_shape = True
            for i, ch in enumerate(in_axes_str):
                if ch in spatial_chars and i < len(in_shape):
                    sz = in_shape[i]
                    if isinstance(sz, int):
                        tile_size_map[ch] = sz
                        min_tile = max(min_tile, sz)
                    elif hasattr(sz, 'min'):
                        fixed_shape = False
                        min_tile = max(min_tile, sz.min)
                        if hasattr(sz, 'step') and sz.step:
                            tile_step = max(tile_step, sz.step)
            if fixed_shape:
                tile_step = 0

        else:
            model_spatial_ids = set()
            for ax in input_spec.axes:
                if str(ax.type) == 'space':
                    model_spatial_ids.add(str(ax.id))
            is_3d = 'z' in model_spatial_ids

            halo_map = {}
            for ax in output_spec.axes:
                if str(ax.type) == 'space' and hasattr(ax, 'halo') and ax.halo:
                    halo_map[str(ax.id)] = int(ax.halo)

            c_in = 1
            c_out = 1
            for ax in input_spec.axes:
                if str(ax.type) == 'channel':
                    if hasattr(ax, 'size') and isinstance(ax.size, int):
                        c_in = ax.size
            for ax in output_spec.axes:
                if str(ax.type) == 'channel':
                    if hasattr(ax, 'size') and isinstance(ax.size, int):
                        c_out = ax.size

            min_tile = 64
            tile_step = 16
            fixed_shape = True
            for ax in input_spec.axes:
                if str(ax.type) == 'space':
                    ax_id = str(ax.id)
                    sz = ax.size
                    if isinstance(sz, int):
                        tile_size_map[ax_id] = sz
                        min_tile = max(min_tile, sz)
                    elif hasattr(sz, 'min'):
                        fixed_shape = False
                        min_tile = max(min_tile, sz.min)
                        if hasattr(sz, 'step') and sz.step:
                            tile_step = max(tile_step, sz.step)
            if fixed_shape:
                tile_step = 0

        if tile_step > 0:
            target_tile = 256
            if target_tile < min_tile:
                target_tile = min_tile
            n_steps = max(0, (target_tile - min_tile) // tile_step)
            tile_size = min_tile + n_steps * tile_step
        else:
            tile_size = min_tile

        return {
            'is_3d': is_3d,
            'halo_map': halo_map,
            'c_in': c_in,
            'c_out': c_out,
            'tile_size': tile_size,
            'tile_size_map': tile_size_map,
            'tile_step': tile_step,
            'model_spatial_ids': model_spatial_ids,
        }

    def _run_with_bioimageio(self, output_path, progress_callback=None, status_callback=None):
        from bioimageio.core import load_description, predict as bio_predict
        import itertools
        import math
        import shutil
        import copy

        model_id = self.model_info.get("nickname", self.model_info.get("id", ""))
        if status_callback:
            status_callback.emit(f"Loading model '{model_id}' from BioImage Model Zoo...")

        model = load_description(model_id)

        if progress_callback:
            progress_callback.emit(5)

        model_name = getattr(model, 'name', model_id)
        if status_callback:
            status_callback.emit(f"Model loaded: {model_name}")

        meta = self._parse_model_metadata(model)
        is_3d = meta['is_3d']
        halo_map = meta['halo_map']
        c_in = meta['c_in']
        c_out = meta['c_out']
        tile_size = meta['tile_size']
        tile_step = meta['tile_step']
        tile_size_map = meta.get('tile_size_map', {})

        region_size_map = {}
        if tile_step > 0:
            region_size = max(512, tile_size * 2)
            n_steps = max(0, (region_size - tile_size) // tile_step)
            region_size = tile_size + n_steps * tile_step
        else:
            region_size = tile_size
            for ax_name, ax_tile in tile_size_map.items():
                region_size_map[ax_name] = ax_tile

        if status_callback:
            status_callback.emit(
                f"Inference config: {'3D' if is_3d else '2D'} model, "
                f"region={region_size_map or region_size}, halo={halo_map}, channels {c_in}->{c_out}"
            )

        if progress_callback:
            progress_callback.emit(10)

        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)
        axis_order = pyr.axis_order

        if os.path.exists(output_path):
            shutil.rmtree(output_path)
        out_grp = zarr.open_group(output_path, mode='w')

        multiscales_datasets = []

        for level_idx, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(
                    f"Region-based inference on level {pth} "
                    f"({level_idx+1}/{total_paths})..."
                )

            layer = pyr.layers[pth]
            if isinstance(layer, zarr.Array):
                input_arr = layer
            elif isinstance(layer, da.Array):
                input_arr = np.array(layer)
            else:
                input_arr = np.array(layer)

            ndim = len(input_arr.shape)
            input_shape = input_arr.shape

            dim_to_ax = {}
            for di in range(ndim):
                dim_to_ax[di] = axis_order[di] if di < len(axis_order) else '?'

            c_ax_idx = None
            spatial_ax = {}
            non_spatial_non_c = []

            for di in range(ndim):
                ax = dim_to_ax[di]
                if ax == 'c':
                    c_ax_idx = di
                elif ax in ('y', 'x') or (ax == 'z' and is_3d):
                    spatial_ax[di] = ax
                else:
                    non_spatial_non_c.append(di)

            out_shape = list(input_shape)
            if c_ax_idx is not None:
                out_shape[c_ax_idx] = c_out

            def get_region_size_for_ax(ax_name):
                if region_size_map and ax_name in region_size_map:
                    return region_size_map[ax_name]
                return region_size

            out_chunks = []
            for di in range(ndim):
                if di in spatial_ax:
                    ax_name = spatial_ax[di]
                    rs = get_region_size_for_ax(ax_name)
                    out_chunks.append(min(rs, out_shape[di]))
                else:
                    out_chunks.append(out_shape[di])
            out_chunks = tuple(out_chunks)

            output_zarr = out_grp.create_dataset(
                pth,
                shape=tuple(out_shape),
                chunks=out_chunks,
                dtype=np.float32,
                overwrite=True,
            )

            spatial_dims_sorted = sorted(spatial_ax.keys())
            spatial_sizes = [input_shape[di] for di in spatial_dims_sorted]
            spatial_labels = [spatial_ax[di] for di in spatial_dims_sorted]
            halos = [halo_map.get(spatial_labels[i], 0) for i in range(len(spatial_dims_sorted))]

            region_counts = []
            for i, sz in enumerate(spatial_sizes):
                rs = min(get_region_size_for_ax(spatial_labels[i]), sz)
                n_regions = max(1, math.ceil(sz / rs))
                region_counts.append(n_regions)

            total_regions = 1
            for rc in region_counts:
                total_regions *= rc

            non_sc_sizes = [input_shape[di] for di in non_spatial_non_c]

            iter_combos = list(itertools.product(*[range(s) for s in non_sc_sizes])) if non_sc_sizes else [()]
            total_frames = len(iter_combos)

            region_combos = list(itertools.product(*[range(rc) for rc in region_counts]))
            total_work = total_frames * total_regions
            work_done = 0

            for frame_tuple in iter_combos:
                for region_tuple in region_combos:
                    read_slc = [slice(None)] * ndim
                    write_slc = [slice(None)] * ndim
                    trim_slices = []

                    for d_val, d_idx in zip(frame_tuple, non_spatial_non_c):
                        read_slc[d_idx] = d_val
                        write_slc[d_idx] = d_val

                    for si, sp_dim in enumerate(spatial_dims_sorted):
                        sz = spatial_sizes[si]
                        rs = min(get_region_size_for_ax(spatial_labels[si]), sz)
                        h = min(halos[si], sz // 2)
                        ri = region_tuple[si]

                        start = ri * rs
                        end = min(start + rs, sz)

                        read_start = max(0, start - h)
                        read_end = min(sz, end + h)

                        trim_left = start - read_start
                        trim_right = read_end - end

                        read_slc[sp_dim] = slice(read_start, read_end)
                        write_slc[sp_dim] = slice(start, end)
                        trim_slices.append((trim_left, trim_right, read_end - read_start))

                    region_data = np.array(input_arr[tuple(read_slc)]).astype(np.float32)

                    if c_ax_idx is not None:
                        c_pos_in_region = c_ax_idx - sum(1 for d in non_spatial_non_c if d < c_ax_idx)
                        actual_c = region_data.shape[c_pos_in_region]
                        if actual_c >= c_in:
                            in_slc = [slice(None)] * region_data.ndim
                            in_slc[c_pos_in_region] = slice(0, c_in)
                            model_region = region_data[tuple(in_slc)]
                        elif actual_c < c_in:
                            reps = [1] * region_data.ndim
                            reps[c_pos_in_region] = c_in
                            tiled = np.tile(region_data, reps)
                            in_slc = [slice(None)] * region_data.ndim
                            in_slc[c_pos_in_region] = slice(0, c_in)
                            model_region = tiled[tuple(in_slc)]
                        model_input = model_region[np.newaxis, ...].astype(np.float32)
                    else:
                        model_input = region_data[np.newaxis, np.newaxis, ...].astype(np.float32)

                    pred = bio_predict(model=model, inputs=model_input)
                    out_key = list(pred.members.keys())[0]
                    out_arr = pred.members[out_key].data.data
                    if hasattr(out_arr, 'numpy'):
                        out_arr = out_arr.numpy()
                    out_arr = np.array(out_arr, dtype=np.float32)
                    out_arr = out_arr[0]

                    result_slc = [slice(None)] * out_arr.ndim
                    for si, (tl, tr, full_len) in enumerate(trim_slices):
                        sp_pos_in_out = spatial_dims_sorted[si] - sum(
                            1 for d in non_spatial_non_c if d < spatial_dims_sorted[si]
                        )
                        end_trim = full_len - tr if tr > 0 else full_len
                        result_slc[sp_pos_in_out] = slice(tl, end_trim)

                    trimmed = out_arr[tuple(result_slc)]

                    output_zarr[tuple(write_slc)] = trimmed

                    work_done += 1
                    if progress_callback:
                        progress = int(10 + (70 * (level_idx + work_done / total_work) / total_paths))
                        progress_callback.emit(progress)

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)

            ds_entry = {"path": pth, "coordinateTransformations": [
                {"type": "scale", "scale": list(scale)},
            ]}
            if translation is not None:
                ds_entry["coordinateTransformations"].append(
                    {"type": "translation", "translation": list(translation)}
                )
            multiscales_datasets.append(ds_entry)

            if progress_callback:
                progress = int(10 + (70 * (level_idx + 1) / total_paths))
                progress_callback.emit(progress)

        if self.postprocess_threshold is not None:
            if status_callback:
                status_callback.emit(f"Applying threshold ({self.postprocess_threshold}) for binary output...")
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
            't': 'time', 'c': 'channel',
            'z': 'space', 'y': 'space', 'x': 'space',
        }
        axis_unit_map = {
            't': 'second', 'c': 'channel',
            'z': 'micrometer', 'y': 'micrometer', 'x': 'micrometer',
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

    def _run_chunk_processing(self, output_path, process_fn, progress_callback=None,
                              status_callback=None, output_dtype=None):
        pyr = self.input_pyramid
        total_paths = len(pyr.resolution_paths)

        output_pyr = Pyramid()
        if not output_pyr.has_axes:
            output_pyr.parse_axes(pyr.axis_order, unit_list=pyr.unit_list)

        for i, pth in enumerate(pyr.resolution_paths):
            if status_callback:
                status_callback.emit(f"Processing resolution level {pth} ({i+1}/{total_paths})...")

            layer = pyr.layers[pth]
            chunks = pyr.array_meta[pth].get('chunks', None)

            if isinstance(layer, zarr.Array):
                dask_layer = da.from_zarr(layer, chunks=chunks)
            elif isinstance(layer, np.ndarray):
                dask_layer = da.from_array(layer, chunks=chunks if chunks else 'auto')
            elif isinstance(layer, da.Array):
                dask_layer = layer
            else:
                dask_layer = da.from_array(np.array(layer), chunks=chunks if chunks else 'auto')

            dtype = output_dtype if output_dtype else dask_layer.dtype
            processed = dask_layer.map_blocks(
                process_fn,
                dtype=dtype,
                meta=np.array([], dtype=dtype)
            )

            scale = pyr.get_scale(pth)
            translation = pyr.get_translation(pth)
            zarr_meta = pyr.array_meta[pth].copy()
            if output_dtype:
                zarr_meta['dtype'] = output_dtype
            output_pyr.add_layer(processed, pth, scale, translation, zarr_meta=zarr_meta)

            if progress_callback:
                progress = int(10 + (70 * (i + 1) / total_paths))
                progress_callback.emit(progress)

        if status_callback:
            status_callback.emit("Saving output OME-Zarr with all resolution levels...")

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
                results.append(np.zeros(spatial_shape if block.ndim > 2 else block.shape[-2:], dtype=np.uint16))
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
                labels = watershed(-distance, markers, mask=binary).astype(np.uint16)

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
                edges = (edges / edges.max() * np.iinfo(block.dtype).max).astype(block.dtype)
            else:
                edges = edges.astype(block.dtype)
            results.append(edges)

        result = np.stack(results, axis=0)
        result = result.reshape(original_shape)
        return result
